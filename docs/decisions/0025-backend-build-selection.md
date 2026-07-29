# ADR 0025 — What is installed is what runs, and a stated build is never substituted

- **Status:** Accepted
- **Date:** 2026-07-29
- **Supersedes:** the index-carries-a-build-number half of [ADR 0002](0002-model-knowledge.md) D3

## Context

Payloads have coexisted under `<build>-<variant>` since the beginning, and
`LlamaCppRuntimeOptions.Build` has existed for as long. Measured before touching anything: **not one
of the six construction sites ever set it.** The property was reachable, documented and dead — the
same shape as the `--mmproj` defect this repository already records, where a defaulted parameter
cannot be seen to be missing.

So `StartWorkerAsync` asked the release API what the newest build was on **every** load, and used
that. Four consequences, all reproduced on this machine before any code changed:

1. There was no way to say which build to use, and no way to use a build you compiled.
2. Nothing was ever reclaimed. One CUDA payload measures **177.6 MB** extracted, and upstream tags
   several builds a day.
3. `rin doctor` contradicted itself inside one screen: it asked upstream for the newest build,
   looked for *that*, found nothing, and printed `not installed yet; it is fetched on first run` —
   two lines above device data that could only have come from the installed payload it had just
   called absent. The probe accepted any installed build; the load demanded the newest. **One
   command already held two answers to "which build".**
4. Worst, and not on the original list:

```
  Plan
    28/28 layers on device
```

```
EXE   …\runtimes\llama\b10180-win-cpu-x64\llama-server.exe
/ps   "device_memory_bytes": {}
```

Upstream `b10180` published **only** `win-cpu-x64` and `win-cpu-arm64` — no CUDA, no Vulkan, among
sixteen assets. `SelectPayloadAsync` therefore walked CUDA (cannot fetch, `continue`), Vulkan (cannot
fetch, `continue`), and reached the CPU candidate, which is the last one and is returned **without a
device check**. An RTX 4090 with a complete, verified `b10176` CUDA payload on disk ran in system
memory, and was told the opposite. No warning fired: `PayloadFallback` only reports when the whole
loop falls through, and here the CPU candidate *succeeded*. The three existing fallback tests all
pass `accelerators: () => []`, so the accelerated path had no coverage at all.

## What upstream does — read, not assumed

**ollama cannot do this at all.** `LLAMA_CPP_VERSION` pins `b10091` at **build time** and CMake
fetches that source; there is no runtime path to another version. `OLLAMA_LLM_LIBRARY` selects a
*variant*, not a version, and is the anti-pattern: `discover/runner.go:100` skips every directory
whose name does not match, behind `slog.Debug`, so a value naming nothing silently produces a CPU
run with nothing reported. Its own documentation calls it "Experimental", and
[#3891](https://github.com/ollama/ollama/issues/3891) is somebody unable to discover the legal
values.

Consequently every ollama regression is survived by downgrading the whole application:
[#13529](https://github.com/ollama/ollama/issues/13529) (a vendor sync renamed a tensor, models
stopped loading), [#11299](https://github.com/ollama/ollama/issues/11299) (startup regression),
[#16415](https://github.com/ollama/ollama/issues/16415) (34 → 5 tokens per second when a new CUDA
backend raised the driver floor), [#16698](https://github.com/ollama/ollama/issues/16698) (a runner
that stopped releasing its cache).

**LM Studio is the closest analogue and still does not pin versions.** It has a whole verb family —
`lms runtime ls/get/select/remove/update` — but only one version per variant, and
[#2089](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089), "install and manage
specific backend runtime versions", is open with no response. Its
[#351](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/351) is a ROCm runtime upgrade that
silently *corrupted output* — the model loaded normally and generated nonsense — recovered only by
downgrading. Jan travelled the same road: [#4128](https://github.com/janhq/jan/issues/4128) is the
version-and-variant epic, [#5704](https://github.com/janhq/jan/issues/5704) is users hand-editing
`.janrc` to name a variant, [#6971](https://github.com/janhq/jan/issues/6971) is an engine bump
breaking loads on M4.

Silent CPU fallback is the loudest recurring failure of all:
[#14258](https://github.com/ollama/ollama/issues/14258) documents three separate code paths that say
nothing, and [#15918](https://github.com/ollama/ollama/issues/15918) is an entire model on the CPU at
766% and 101 °C with the only evidence behind a debug flag.

Because this project consumes upstream's **release binaries as data**, several builds already sit on
disk. The capability was there; only the control surface was missing.

## Decisions

### D1. One ordered list, and what is installed outranks what is newest

```
1  llamaCppPath    a directory holding a build you compiled
2  llamaCppBuild   a pinned build
3  the newest installed build
4  the newest upstream build, fetched only when nothing is installed
```

One list rather than nested fallbacks, for the reason `StorePaths` records: a nested fallback
silently ranks a setting below every earlier tier, and that is the only precedence defect this
repository has had. Every ordered **pair** is tested, not just adjacent ones.

Tier 3 above tier 4 is the behaviour change. Asking upstream on every load made the machine
non-reproducible and coupled running a model to reaching a network service — the coupling
[ollama #8873](https://github.com/ollama/ollama/issues/8873) is, where a registry incident stopped
people running models already on their disks, and which this repository already forbids for the model
index. It also produced the `b10180` failure above. Upgrading is now `rin backend use --latest`.

### D2. No lock file. The directory listing is the lock

A "pin on first use" record was considered and rejected. It would add a fourth state, *implicitly
pinned*, behaviourally identical to "use what is installed"; it would need a write on the load path,
which a service running as `LocalService` should not be doing; and it would need a rule for what
happens when the locked build is deleted. What is installed already answers the question with no file
and no rule.

### D3. Two settings, because they fail differently

A build tag and a filesystem path are not one value with two spellings — the objection this
repository already makes about one symbol meaning two things — but the decisive argument is
operational. **A pinned build that is absent can be downloaded; a path that is absent cannot.** The
remedies differ, so the errors must differ, and one setting cannot carry two errors. They are also
verified differently (D5), and merged they would leave "pinned *and* local" undefined.

### D4. A stated selection is used verbatim or the load fails saying so

Tiers 1 and 2 are never substituted. `SelectBackendAsync` checks the build it got back and refuses
one that does not match, naming the build that *would* run if the pin were cleared and the command
that clears it. This is the single behaviour the feature exists for: a pin that quietly degrades is
`OLLAMA_LLM_LIBRARY`.

An **unpinned** load still falls back, deliberately, so a release tagged before its binaries upload
cannot stop all inference (ADR 0012's update note). The two are not in tension: one caller stated a
build and one did not.

A local directory's three failures — absent, present with no server, present with something that
will not run — are three messages. Collapsing them into "failed to start" is the defect this
repository records against its own error writer.

### D5. `local` is a third word beside `verified` and `unknown`

ADR 0012 D6 established `verified <digest>` and `unknown` (installed before verification existed). A
build somebody compiled is neither: there is no release digest that could ever be compared against.
Reporting it as `unverified` would imply a check that failed; reporting nothing would be the silent
skip ADR 0012 exists to prevent. It is validated at **write time** instead, by running
`llama-server --version` in it — measured at 88 ms, exit code 0, printing
`version: 10176 (f5b9bd39b)`.

The build number is read from that executable rather than from the directory name, so a rebuilt
directory reports its new number with nothing to re-save, and "which build" always holds a build
number rather than a placeholder standing in for one.

Nothing about a local directory is copied into the payload store, given a payload record, or
reclaimed.

### D6. A payload's *name* claims acceleration; a local build's does not

Reporting "runs without an accelerator" was derived from `LlamaCppPayloadId.IsAccelerated` on the
grounds that deriving beats adding a field. **Real-hardware verification disproved it.** Pointing
`--path` at a directory holding the CUDA payload made `doctor` print *this build has no accelerator
support* two lines above a device probe listing the RTX 4090 — because a local build's identifier
carries no backend token, so the derivation invented a claim about hardware nothing had examined.
That is the Foundry Local [#792](https://github.com/microsoft/Foundry-Local/issues/792) shape, which
this repository already refuses elsewhere.

An asset name is a claim; the absence of one is not the opposite claim. The warning is therefore
restricted to payloads chosen by asset name, and what a local build can see is answered by the device
probe, which is evidence.

The same measurement exposed a second confidently-wrong line: with a CPU build selected, `doctor`
offered *usually a driver older than the backend's CUDA version* and promised *the next candidate is
tried on the next run*. Both are false for a CPU payload, and the second is false for anything
pinned. A CPU build enumerating no accelerator is a third case, and it is now its own message.

### D7. A probe answers a question about the hardware, so it falls back

Wiring the pin into `ProbeHardwareAsync` created a fresh instance of the very defect this ADR
opens with. Measured: pinning `b10181` before it was on disk made the probe filter installed
payloads by that build, find none, and report **no devices** — so a run printed

```
  Plan
    Cuda, Vulkan detected but unusable by this backend · rin backend ls
    0/28 layers fit on device, 4.8 GB spills to host memory
```

and then fetched `b10181`'s CUDA payload and put all 28 layers on the card. `b10181` publishes a
full set of Windows assets; nothing was wrong with it except that it had not been downloaded yet.

"Does this machine have a device a llama.cpp build can see" is a question about the **hardware**, and
any installed payload answers it. So when a pinned build is not installed, the probe falls back to
whatever is, while what actually *runs* stays pinned. Reporting an RTX 4090 as absent is the
confidently-wrong answer this project refuses everywhere else.

The same investigation found that `Process.Start` on a payload that will not run threw out of the
probe entirely rather than rejecting that candidate — a real state, because the upstream binaries
are unsigned and security products truncate or quarantine them (ADR 0012 D5).

### D8. Reclamation is explicit, and automatic pruning is refused

`rin backend rm <build>`. No "keep the last N": N would be a knob with no defensible value, and the
reason several builds coexist is that a user may need to go back to one, so an automatic pruner would
delete exactly what this arrangement is for. LM Studio's answer is also manual, Jan has none, and
ollama's own prune request ([#3728](https://github.com/ollama/ollama/issues/3728)) is still open.

`rin backend ls` reports each build's size — LM Studio #2089's literal complaint is that no inventory
exists. The one guard is derived rather than invented: the pinned build is refused, because removing
it would leave the configuration naming something absent.

### D9. Configuration file only, and no environment variable

`llamaCppBuild` and `llamaCppPath` live in `config.json`, following `StoreConfiguration.ModelIndexEndpoint`
verbatim: no standard variable already names this, so a new one would be a name that has to be
discovered before it can be used, and the file is the tier a service running as another account can
still read. ADR 0013's lesson applies in the direction that produces *fewer* names, not more.

### D10. This is llama.cpp's, not a backend-agnostic mechanism

`OnnxPayloadStore` is structurally identical and is deliberately left alone. The ONNX backend's
primary runtime is the one Windows ML delivers, its payload is a fallback, and it has no measured
identity channel equivalent to `--version`. Generalising now would design for a second case that
cannot be measured. `StorePaths` already sets the precedent with concrete `LlamaCppPayloads` and
`OnnxPayloads` members rather than a map.

### D11. The index does not carry a recommended build number

ADR 0002 D3 states that the published index "also carries the recommended llama.cpp build number".
Measured: `ModelIndex` has no such field, and never had one. It is withdrawn rather than implemented.

The index is a **discovery** layer, not a resolution one — the position `main` adopted in "Make the
model index a discovery layer, not a resolution one". A build number decides which binary *executes*,
so the rule this repository already applies to model names — do not let a name you do not control
decide what gets run — applies with more force, not less. It would also be a fifth precedence tier
answering a question four tiers already answer.

## Consequences

- A machine that has a working backend keeps using it, and no longer changes behaviour because
  upstream tagged something overnight.
- Verified end to end on an RTX 4090: the worker moved from `b10180-win-cpu-x64` with
  `device_memory_bytes: {}` to `b10176-win-cuda-13.3-x64` reporting `CUDA0: 5.1 GB`.
- Payloads still accumulate until somebody removes them. That is the intended trade, and `rin backend
  ls` makes the cost visible — 267 MB across three builds on this machine.
- `rin doctor` and a model load now resolve through the same function, so they cannot disagree again.
- A pinned build that upstream never publishes an asset for is a hard failure. That is the point, and
  the message names the way out.
