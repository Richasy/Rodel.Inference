# ADR 0003 — Fit is predicted here, enforced upstream

- **Status:** Accepted
- **Date:** 2026-07-26
- **Context:** `InspectModelAsync` and `EstimateMemory` were the last unimplemented members of
  `IInferenceRuntime`, and the only missing inputs to the scheduler. Since they were designed,
  llama.cpp gained first-party parameter fitting (`--fit`, on by default) and ollama retired its own
  detailed estimator in favour of delegating to it. That changes what these methods are for.

---

## D0 — Predict here, enforce upstream

**Decision.** Do not reimplement llama.cpp's estimator. Implement a fast, side-effect-free predictor
whose purpose is to compare *hypothetical* configurations, and let `llama-server` remain the
authority on what is actually allocated.

**Rationale.** Upstream's `llama_params_fit` is authoritative because it builds the real graph with
allocation disabled — and it costs roughly a second and a child process, and answers exactly one
question about one model. The scheduler's questions are of a different shape:

- which of six context lengths is the largest that fits?
- which of four resident models should be evicted to admit a fifth?
- what can this machine run, across a catalogue, before anything is downloaded?

None can afford a subprocess per candidate. `EstimateMemory` is a synchronous pure function for that
reason, and the contract was right to make it one.

The division is therefore: **we predict, upstream enforces.** A prediction that turns out wrong is
corrected by the worker's own report, never by padding.

**Trade-offs.** Two implementations of the same arithmetic, which can drift as architectures gain
new attention shapes. Mitigated by D3.

---

## D1 — No hidden safety factor

**Decision.** `EstimateMemory` returns the arithmetic and nothing else. Headroom is an explicit
`marginBytes` argument the caller sets and the UI shows. Do not adopt ollama's 80% admission
threshold or an equivalent constant.

**Rationale.** Over-estimation reads as the safe direction and is not. ollama
[#17099](https://github.com/ollama/ollama/issues/17099) records an estimator that inflated a model
by 1.2 GiB, pushing it just past a 24 GB card; the scheduler spilled a tenth of it to the CPU and
generation fell from **33.8 to 4.7 tokens per second**. ollama
[#9987](https://github.com/ollama/ollama/issues/9987) is the same project filing the mirror image
against itself: estimates that stopped tracking a sliding-window optimization "caus[ed] us to spill
over to system memory unnecessarily". Under-reporting is equally well documented (ollama
[#7629](https://github.com/ollama/ollama/issues/7629),
[#1906](https://github.com/ollama/ollama/issues/1906)).

Both directions are expensive, so neither is chosen for the caller. A margin that is an argument can
be tuned, tested and displayed; a margin baked into a constant can only be discovered.

**Trade-offs.** A caller that forgets to pass a margin will admit a load with no room for another
consumer. Acceptable: the scheduler is one call site, and process isolation makes an OOM recoverable.

---

## D2 — GGUF parsing belongs to the backend, not to `Core`

**Decision.** The GGUF reader lives in `Rodel.Inference.Runtime.LlamaCpp`. `Core` gets the
backend-neutral `ModelFitPlanner`, which reaches the estimator only through `IInferenceRuntime`.

**Rationale.** The initial instinct was that format parsing is generic and belongs in `Core`, since
an ONNX backend also needs model metadata. It does — but it needs the same *contract*, not the same
*parser*. `ModelInfo` already lives in `Abstractions`, so that sharing is achieved. GGUF itself is
not a neutral interchange format; it is ggml's container, and its key names are llama.cpp's.

Two structural facts settle it. `Runtime.LlamaCpp` does not reference `Core` — both reference only
`Abstractions` — so placing the reader in `Core` would require a new reference in the wrong
direction, from the orchestrator to nothing, or an inversion. And `docs/source-tree.md` already
assigns artifact parsing to the backend project.

**Trade-offs.** A second backend that also consumed GGUF would duplicate a reader. No such backend
is planned: the second backend is ONNX Runtime, which reads ONNX.

---

## D3 — Reconcile against the worker's own report, not against a guess

**Decision.** Treat the estimate as provisional until a worker loads the model, then reconcile
against what llama.cpp reports. Do not tune coefficients by hand.

**Rationale.** llama.cpp emits its own breakdown in exactly the categories this project models:

```
llama_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
llama_memory_breakdown_print: |   - CUDA0 (RTX 4090)   | 24077 =  945 + (19187 = 17904 +     384 +     898) +        3945 |
```

and `llama_kv_cache: size = ...` on every load. That is ground truth, per device, for free.

This is how both coefficients here were obtained rather than assumed. The KV formula was validated:
loading Qwen3-0.6B-Q4_0 at 40960 tokens reports `4480.00 MiB (40960 cells, 28 layers, 1/1 seqs)`,
and the estimator returns 4480 MiB exactly. The compute-buffer term was *corrected*: it began as an
invented multiplier that was 2.5x under the real allocation, and three loads at differing physical
batch sizes (128 -> 7.50 MiB, 512 -> 30.01 MiB, 2048 -> 120.04 MiB) replaced it with a measured
linear coefficient — and revealed that the buffer follows `n_ubatch`, not `n_batch`.

**Trade-offs.** Continuous reconciliation is not wired up yet; `WorkerMetrics.DeviceMemoryBytes` is
where it lands. Until then the compute term is calibrated against one architecture, which is the
term least likely to hold across all of them and the smallest of the three.

> **Update.** Reconciliation is now wired up. `LlamaServerMemoryReport` parses the worker's
> per-buffer announcements as they stream past and `WorkerMetrics.DeviceMemoryBytes` carries them,
> so a load reports what it actually allocated per device. Workers are launched with
> `--log-verbosity 4` because those lines exist at no lower level. The first thing it revealed: at
> full offload llama.cpp keeps the token embedding in host memory, so predicting "all weights on
> device" over-states device usage by roughly 83 MB on Qwen3-0.6B. That is printed, not tuned away.

---

## D8 — Budget per device, and place layers by filling in order

**Decision.** Keep a separate budget per device, charge the per-device backend overhead to each, and
place layers by filling devices in order. Never sum VRAM into one pool.

**Rationale.** This was written the wrong way first — a single summed budget — which is a
contradiction of the project's own recorded rule and would claim a fit that no legal distribution
supports. Ten cards of 1 GiB hold 10 GiB between them, and as one pool would appear to take an 8 GiB
model whole; per device they cannot, because each pays 457 MiB of overhead first. That is the shape
of llama.cpp [#5848](https://github.com/ggml-org/llama.cpp/issues/5848), where 31 GiB across two
cards would not take a 26 GiB model.

Filling in order models llama.cpp's default `--split-mode layer`, which gives each device a
contiguous slice and keeps layer `l`'s cache on the device holding layer `l`. The compute buffer is
charged to the first device that takes a layer, because that is where the graph is scheduled.

**Trade-offs.** `-ts` proportional splitting and `-sm tensor` are not modelled. Both are explicit,
non-default modes; the estimate describes the default placement.

---

## D4 — Enumerate devices through the backend, not through a vendor API
**Decision.** Discover devices by running `llama-server --list-devices --offline` and parsing its
output. Detect *which backend to download* by testing for vendor libraries on disk, by existence
only — never by loading them.

**Rationale.** The printed figures come from `ggml_backend_dev_memory`, the same call the loader will
make, so a prediction cannot disagree with the allocator. One probe covers CUDA, HIP, Vulkan and SYCL
at once, including devices a vendor library cannot see. And it keeps vendor native code out of the
control-plane process, which ADR 0001 D2 forbids.

DXGI was rejected on evidence as well as on principle: it folds WDDM shared system memory into a
device budget, which is the overcounting behind ollama
[#12342](https://github.com/ollama/ollama/issues/12342) and
[#8181](https://github.com/ollama/ollama/issues/8181). NVML covers only NVIDIA, and ollama uses it
solely for a driver version string. ollama reached the same conclusion and made the subprocess its
primary discovery path.

The chicken-and-egg — no payload means no probe — is resolved by the file-existence test, which is
enough to choose a payload and nothing more.

**Trade-offs.** A subprocess launch, roughly 200 ms, and no devices at all until a backend is
installed. Both are one-time, and the fallback is honest rather than invented.

---

## D5 — Integrated devices are reported, never excluded

**Decision.** Mark a device that shares memory with the CPU as integrated, and count it in the budget
like any other.

**Rationale.** Excluding them was the first instinct, on the reasoning that shared memory is not real
VRAM. That is wrong twice over. Our free figure comes from the backend rather than from a system API,
so the WDDM inflation the exclusion was meant to guard against does not arise. And on Apple Silicon
and AMD APUs the shared memory *is* the fast path — excluding it would report "no GPU" to the
constituency behind ollama [#5426](https://github.com/ollama/ollama/issues/5426) (72 reactions) and
[#6282](https://github.com/ollama/ollama/issues/6282) (66 reactions).

**Trade-offs.** A discrete-GPU machine whose integrated adapter is also visible will count both. The
scheduler places per device, so this affects only the "could it fit somewhere" summary.

---

## D6 — Context length is the total; concurrency is not a memory lever

**Decision.** `ModelLoadOptions.ContextLength` maps one-to-one to `llama-server --ctx-size`, meaning
the whole cache. Do not multiply it by `ParallelSequences`, and never offer "reduce concurrency" as a
way to fit.

**Rationale.** This was implemented the other way first, on the assumption that each slot holds its
own cache. Measurement disproved it. At `--ctx-size 40960`, `--parallel 1` reports `n_ctx_seq =
40960` and `--parallel 8` reports `n_ctx_seq = 5120`, with the same allocation:
`n_ctx_seq = kv_unified ? n_ctx : n_ctx / n_seq_max` (`llama-context.cpp`). Concurrency *divides* the
context; it does not multiply the memory.

The multiplication would have overstated a `--parallel 8` load eightfold — the ollama #17099 failure
mode reproduced exactly — and, worse, would have produced a remedy ("serve fewer requests") that
saves nothing. That remedy was deleted rather than kept as a near-miss.

ollama defines `num_ctx` per-sequence and multiplies before passing the flag. Matching the engine
instead of the competitor keeps our flag and its flag meaning the same thing, which is one fewer
translation to be wrong about.

**Trade-offs.** "Context length" colloquially means per-conversation, so the total is surprising with
`--parallel` above one. Mitigated by documenting it and by llama.cpp's own warning when
`n_ctx_seq < n_ctx_train`.

---

## D7 — Only remedies that can be computed are offered

**Decision.** Offer shorter context, KV-cache quantization and partial offload. Do not offer
"try a smaller quantization" yet.

**Rationale.** The first three are re-prices of the same metadata: a pure function has everything it
needs. Suggesting a different quantization requires knowing which quantizations the upstream
repository actually publishes, which is registry knowledge (`Core.ModelResolver`), or a
bits-per-weight table extrapolated from parameter count — a fact baked into the binary, which ADR
0002 D0 rejects.

The roadmap shows this remedy, so it is deferred rather than dropped: it lands when the planner can
consult resolved registry data. Until then, a suggestion that cannot be priced is not made.

**Trade-offs.** Weights-dominated models on small cards get only "offload" as advice, which is the
weakest of the three. Honest, and the gap is recorded here rather than papered over.
