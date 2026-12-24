# ADR 0004 — The scheduler decides as data, and evicts by exiting

- **Status:** Accepted
- **Date:** 2026-07-26
- **Context:** `IInferenceRuntime` was complete — hardware probing, model inspection and memory
  estimation all landed — and `ModelFitPlanner` could already say what would fit. What was missing
  was the layer that decides *which* model is loaded *where*, *when* it is unloaded, and *who* an
  incoming request displaces. Until now every `rin run` started a worker and destroyed it on exit,
  so two models could not coexist and residency did not exist as a concept.

---

## D0 — The decision is a pure function; only its execution is stateful

**Decision.** Split the scheduler in two. `SchedulerPolicy` is static, synchronous and pure: given a
`SchedulerSnapshot` (probed hardware plus the resident models) and a request, it returns an
`AdmissionPlan` — reuse, load, evict these in this order, or wait. `ModelScheduler` only carries the
plan out.

**Rationale.** Every scheduling defect worth catching is a decision defect: the wrong victim, an
interrupted request, a reload that should have been a reuse, an eviction that freed nothing. None of
them need a process, a device or a clock to reproduce, and `verification.instructions.md` already
requires the scheduler to be tested against a fake runtime with scripted hardware.

Upstream is the evidence that this is the right seam rather than a preference. ollama's decision
functions — `findRunnerToUnload`, `needsReload`, `availableMemoryForLoad` — are called directly in
`sched_test.go` and are deterministic; its channel-loop tests contain six `time.Sleep` calls and are
acknowledged to be flaky. The split it arrived at by necessity is adopted here on purpose.

**Trade-offs.** Two types where one would compile. The policy also cannot short-circuit on state the
executor knows about (worker health, for instance), so the executor filters before asking.

---

## D1 — Request-driven, not a background loop

**Decision.** No scheduler goroutine-equivalent. A request drives the whole sequence: a lock-free
fast path for reuse, one `SemaphoreSlim(1,1)` serializing admissions, and one timer per resident
worker for keep-alive.

**Rationale.** ollama runs a goroutine selecting on `pendingReqCh` / `finishedReqCh` / `expiredCh` /
`unloadedCh` because that is how Go expresses "wait for a condition"; the same shape in C# is a loop
reimplementing `SemaphoreSlim` and `TaskCompletionSource`. The cost is visible in ollama's own code:
because a channel cannot express "wait until this reference count reaches zero", an expiry that
arrives while a runner is busy is re-queued after a `10ms` sleep and retried, forever
(`sched.go:418-426`). Here that is one `TaskCompletionSource`.

A loop would also need a host to own its lifetime. `Rodel.Inference.Core` has no hosted-service
dependency, and acquiring one in order to keep a model resident would be paid by every consumer of
the NuGet package, including the embedded single-application case that has exactly one model.

**Trade-offs.** Nothing sweeps in the background, so a decision is only as fresh as the request that
asked for it. Keep-alive is the one thing that must happen without a request, and it has a timer.

---

## D2 — Admission uses the prediction; residency is accounted by the measurement

**Decision.** A load that has not happened is priced by `EstimateMemory`. A worker that exists is
accounted by `WorkerMetrics.DeviceMemoryBytes`, what it reported allocating. The switch happens once,
at the moment the worker becomes ready, and the two numbers are never blended.

**Rationale.** ADR 0003 D3 established that the two disagree and that the disagreement is printed
rather than tuned away — at full offload llama.cpp keeps the token embedding in host memory, so the
prediction over-states device usage by roughly 83 MB on Qwen3-0.6B. It did not say which number the
scheduler should act on. The answer follows from what is available: before a worker exists there is
no measurement, and after it exists the prediction is a worse description of the same thing.

**The part that removes the ambiguity entirely:** resident models are never summed into a budget. A
freshly probed `HardwareProfile` reports free memory net of everything already loaded, including
consumers this host did not start. Adding residents back would double-count them. Their measured
footprint answers one question only — how much would unloading this one give back — and it is
credited to the specific device that held it, never pooled.

That formulation also makes re-probing on every decision correct rather than merely careful: it is
what notices the memory another process took, which is ollama
[#3765](https://github.com/ollama/ollama/issues/3765).

**Trade-offs.** A measurement can be stale if a worker grows after load. Credits are therefore
clamped to the device's total memory, so a stale or duplicated reading cannot invent capacity.

---

## D3 — No hidden threshold, and eviction only when it changes the answer

**Decision.** A model predicted to need exactly the memory that is free is admitted. Do not adopt
ollama's `predictedForLoad > freeMemory*80/100` (`sched.go:551`). And when unloading *everything*
would still not be enough, unload *nothing*.

**Rationale.** The first half is ADR 0003 D1 applied one layer up: over-estimation is not the safe
direction, and ollama [#17099](https://github.com/ollama/ollama/issues/17099) measures a 1.2 GiB
inflation costing 33.8 -> 4.7 tokens per second. A threshold is that inflation with a different name.

The second half has no upstream precedent because upstream does not have the problem in this shape:
ollama evicts one runner at a time and re-evaluates, so it discovers "still does not fit" only after
it has already unloaded something. Computing the minimal sufficient prefix up front means the answer
"no prefix is sufficient" is available *before* anything is destroyed. Losing every resident model to
make room that was never going to be enough is the worst outcome the scheduler can produce.

Consistently with ADR 0003 D0, "does not fit" is reported and never enforced: the load proceeds and
`llama-server` places what it can.

**Trade-offs.** Pricing each prefix is one `EstimateMemory` call per candidate. It is a pure function
over a handful of integers, and the alternative is destroying state to find out.

---

## D4 — A busy worker is not an eviction candidate

**Decision.** Exclude workers with an outstanding lease from the eviction order entirely, rather than
ranking them last. When the only sufficient memory is held by a busy worker, wait for it.

**Rationale.** Ranking them last still selects one when nothing else is available. That is exactly
what llama.cpp's router does, and its users filed it twice —
[#21678](https://github.com/ggml-org/llama.cpp/issues/21678) ("the server immediately unloads Model A
to load Model B, interrupting the first query") and its fix
[#23640](https://github.com/ggml-org/llama.cpp/pull/23640), which states the desired behaviour as
"router waits because Model A is loading/running".

ollama reaches the same place by a longer road: `findRunnerToUnload` returns a busy runner when
nothing is idle, and the unload is then blocked by the reference count and retried every 10 ms until
it goes idle. The outcome is the same; expressing it as a candidacy rule rather than as a retry loop
makes it assertable as data.

Leases exist for this reason. Polling `WorkerMetrics.ActiveRequests` would be a read of a value that
can change immediately after; a lease the scheduler issues is a fact it owns.

**Trade-offs.** A request can wait behind a long generation with no timeout. Waiting is the behaviour
upstream converged on, and a timeout would be a knob for a case nobody has reported.

---

## D5 — Eviction order is a total order, and keep-alive outranks recency

**Decision.** Among idle workers: shortest keep-alive first, then longest idle, then model
identifier. A negative keep-alive ranks as the most protected.

**Rationale.** Pure LRU was the obvious candidate and is what llama.cpp's router uses. It was
rejected because keep-alive is the only thing the caller said out loud: a model loaded with
`keep_alive: 24h` is pinned, and evicting it ahead of one that took the five-minute default would
discard an explicit instruction in favour of an inferred one. ollama orders the same way.

The final key is not cosmetic. ollama
[#10185](https://github.com/ollama/ollama/pull/10185) is exactly this defect: with equal session
durations the victim came from Go's map iteration order and "varied across runs and platforms". A
scheduler whose decisions are not reproducible cannot be tested and cannot be explained.

Weighting by reload cost was considered and rejected: it inverts the intent, because a large model is
simultaneously the most expensive to reload and the one holding the memory that is needed. An
explicit priority setting was rejected under D6.

**Trade-offs.** A rarely used model with a long keep-alive survives a frequently used one with a
short keep-alive. That is what the caller asked for.

---

## D6 — No new configuration at all

**Decision.** Add no maximum-loaded-models setting, no concurrency variable, no queue bound and no
memory-margin constant. ollama's three scheduler knobs are all declined.

**Rationale.** Taken one at a time:

- **`OLLAMA_MAX_LOADED_MODELS`** — the unit is wrong. The constraint is bytes, and once admission is
  measured in bytes a count cap can only refuse a load that would have fitted. Its issue history is
  almost entirely "does not work" or "is ignored"
  ([#4855](https://github.com/ollama/ollama/issues/4855),
  [#7041](https://github.com/ollama/ollama/issues/7041),
  [#11974](https://github.com/ollama/ollama/issues/11974),
  [#5237](https://github.com/ollama/ollama/issues/5237),
  [#5398](https://github.com/ollama/ollama/issues/5398)) — the signature of a setting whose effect
  users cannot predict.
- **`OLLAMA_NUM_PARALLEL`** — duplicates `ModelLoadOptions.ParallelSequences`, and ADR 0003 D6
  established that concurrency divides one context allocation rather than multiplying memory.
- **`OLLAMA_MAX_QUEUE`** — a bound for a queue this project does not have. `llama-server` defers
  tasks internally in an unbounded deque (`server-queue.h:24`) and never rejects for slot
  exhaustion, so requests to a *loaded* worker need no queueing here.
- **`OLLAMA_GPU_OVERHEAD`** — the hidden margin ADR 0003 D1 forbids.

The repository's own history is the strongest argument: three environment variables doing two jobs
cost a precedence tier, a special-case rule and the only precedence defect this project has had.

**Trade-offs.** No way to cap residency below what memory allows. If that is wanted it will be
wanted for a stated reason, and the reason will name the right unit.

---

## D7 — Reuse is compared field by field, and keep-alive is not one of the fields

**Decision.** Compare the settings a worker is *built* with — context length, parallel sequences, GPU
layers, batch size, KV cache type, device selection — explicitly and one at a time, and report the
first that differs. Exclude `KeepAlive`. Compare `DeviceIds` by sequence.

**Rationale.** `ModelLoadOptions` is a record, so `==` is available and wrong twice. It compares
`IReadOnlyList<string> DeviceIds` by reference, so two independently constructed option sets naming
the same devices compare unequal and silently force a reload. And it includes `KeepAlive`, which no
worker ever sees: it is how long the scheduler holds the worker, not how the worker was built.

Including it would tear down and relaunch a model because a second caller asked to keep it longer.
That is the shape of ollama [#8903](https://github.com/ollama/ollama/issues/8903), where two clients
against one model reloaded it on every switch and the only visible cause was a single differing flag
in a log. This ADR therefore also corrects `ModelLoadOptions`' own remark, which claimed every value
in it requires a restart.

The refusal reason is an output rather than a log line for the same reason
`ResolvedPath` carries its origin (ollama
[#14347](https://github.com/ollama/ollama/issues/14347)): a reload nobody asked for is otherwise
invisible.

**Trade-offs.** A new option must be added to the comparison deliberately. That is the safer default:
a forgotten field causes a spurious reuse, which a test for that field catches, rather than a silent
reload that nothing catches.

---

## D8 — A degraded retry only where upstream declined to fit

**Decision.** On a failed start, retry exactly once with the least disruptive change
`ModelFitPlanner` offers — and only when the caller pinned `ContextLength` or `GpuLayers`. Never
descend a ladder.

**Rationale.** `llama-server` runs `--fit` by default, but it reduces context only when `--ctx-size`
was left unset (`fit.cpp:287-368`) and aborts fitting outright on an explicit `n_gpu_layers` or
`tensor_split` (`fit.cpp:375`, `fit.cpp:384`) — and `common.cpp:1222-1231` never checks the status,
so the load proceeds with the parameters unchanged. This gives the retry an exact, non-overlapping
role: where the caller pinned something, upstream did no fitting and ours is the only fitting there
is; where the caller pinned nothing, upstream already fitted this load with a view of the model that
the control plane does not have, and a second guess from here is worse information wearing the
clothes of better.

One step rather than a ladder because a ladder silently degrades what was asked for, one rung at a
time, and ollama [#17099](https://github.com/ollama/ollama/issues/17099) is the cost of a silent
degradation nobody could see. One step is explainable: this was asked for, this ran, here is why.
ollama also retries exactly once (`oomRetryAttempted`).

The ladder itself is `ModelFitPlanner`'s, entered through `NextStepDown`, which is `Plan` without its
short circuit. Two ladders would eventually disagree about which change is least disruptive.

**Trade-offs.** A pinned load that fails for a non-memory reason still burns one retry. It costs one
launch and the second failure is reported with both attempts named.

---

## D9 — Unloading is process exit, so nothing polls for memory to return

**Decision.** Evicting a model terminates the worker's process tree and awaits its exit. Do not poll
device free memory for recovery, and do not introduce a recovery timeout.

**Rationale.** ollama polls: `waitForVRAMRecovery` samples free memory every 250 ms for five seconds
and gives up if 75 % of the runner's footprint has not returned. That timeout is the user-facing
error in [#4427](https://github.com/ollama/ollama/issues/4427) and four duplicates
([#9160](https://github.com/ollama/ollama/issues/9160),
[#9016](https://github.com/ollama/ollama/issues/9016),
[#7654](https://github.com/ollama/ollama/issues/7654),
[#7745](https://github.com/ollama/ollama/issues/7745)) — five reports of a message that means only
"the poll expired".

Process exit is the event, not a proxy for it: the operating system releases the address space and
the driver destroys the device context. Awaiting `WaitForExitAsync` on a tree killed through the Job
Object is therefore strictly stronger than sampling a counter that lags it. Nothing needs a timeout
because nothing is being guessed at.

This is also the case against the gentler alternative. `llama-server --sleep-idle-seconds` releases a
model's weights inside a living process, but the process keeps its device context, roughly 600 MB per
idle worker — [#19379](https://github.com/ggml-org/llama.cpp/issues/19379) and
[#25570](https://github.com/ggml-org/llama.cpp/issues/25570) are both requests for a mode that
terminates the worker instead. One process per model, which ADR 0001 D2 already requires for crash
isolation, turns out to be what makes eviction exact as well.

**Trade-offs.** Waking a model costs a full process launch rather than a reload inside a live
process. That is the price of the memory actually coming back, and process isolation is what makes a
crash recoverable in the first place.

---

## D10 — Crash-loop backoff, capped

**Decision.** Count consecutive failed starts per model and load configuration, and refuse to
relaunch for 1s, 2s, 4s, 8s, 16s, then 30s. Reset on the first success.

**Rationale.** A model that fails deterministically fails again on the next request. Without a delay
each attempt costs a process launch and a driver initializing, so one broken model becomes a
permanent load on the machine — ollama
[#2147](https://github.com/ollama/ollama/issues/2147) is that failure with the count attached: a
daemon that crash-looped 151 times. ollama's scheduler has no backoff of any kind.

The cap matters more than the curve: an uncapped ladder eventually refuses a model that has since
been fixed, and the goal is to stop wasting the machine rather than to give up.

**Trade-offs.** A transient failure — a device briefly held by another program — delays the next
attempt by a second. The alternative delays every other user of the machine instead.

---

## Gaps against the references, deliberately left open

Classified after reading `server/sched.go` and `tools/server/` in full.

| Gap | Verdict |
|---|---|
| Choosing *which* device or subset of devices to place a model on (ollama's `bestSingleGPUFit`, `OLLAMA_SCHED_SPREAD`) | **Deferred.** The estimator models llama.cpp's default `--split-mode layer` placement, filling devices in order (ADR 0003 D8). Selecting a different subset is a placement optimization, not an admission decision, and it belongs with the estimator when it arrives. |
| Evicting every other model before an OOM retry (ollama's `evictAllAndWait`) | **Declined.** Our retry reduces the request instead. Unloading everything else to retry one model is more destructive than asking that model for less, and D3's rule — evict only when it changes the answer — applies here too. |
| A `ps`-style view of what is resident | **Deferred to `serve`.** `ModelScheduler.Residents` already exposes it; a CLI reading it from a separate process would show nothing until a daemon holds the scheduler. |
| Router-mode `/models` load and unload endpoints | **Deferred to `serve`.** These are a management API, not scheduling. |
