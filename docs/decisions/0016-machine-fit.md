# ADR 0016 — What this machine can run is computed, and CPU-only is a machine

- **Status:** Accepted
- **Date:** 2026-07-27
- **Context:** ADR 0014 deferred fit facts out of the model index, so `rin doctor` could say what a
  machine *has* but not what it can *run*. That is the hardest question for somebody new — not
  installation, but which model to choose — and it is the one question this project is uniquely
  placed to answer, because it already computes exact footprints.

---

## D0 — The index carries the model's shape, read from its header

**Decision.** Each indexed model gains an optional `fit` block: architecture, block count, embedding
width, key/value head count, key and value widths, and trained context length. The crawl reads it
from the first bytes of one GGUF file over an HTTP range request.

**Rationale.** Predicting a load needs the block count and the head geometry, and no registry
publishes them — they are in the GGUF header. Reading them at crawl time is what lets a machine be
told what it can run *before* anything is downloaded.

**One header per model, not per quantization.** The block count, embedding width and head geometry
are properties of the model; only the file size differs between quantizations, and the registry
already publishes that. So a crawl reads one header per admitted model.

---

## D1 — Sixteen megabytes, measured rather than guessed

**Decision.** The crawl fetches the first 16 MB, and retries once at 64 MB.

**Rationale.** Measured against five real models by parsing increasing prefixes with this
repository's own parser:

```
Qwen3-0.6B-Q4_0.gguf         0.25 MB ✗   1 MB ✗   4 MB ✗   16 MB ✓
Qwen3.5-4B-Q4_K_M.gguf       0.25 MB ✗   1 MB ✗   4 MB ✗   16 MB ✓
gemma-4-12b-it-Q4_K_M.gguf   0.25 MB ✗   1 MB ✗   4 MB ✗   16 MB ✓
Qwen3-8B-Q8_0.gguf           0.25 MB ✗   1 MB ✗   4 MB ✗   16 MB ✓
Qwen3.6-27B-Q4_K_M.gguf      0.25 MB ✗   1 MB ✗   4 MB ✗   16 MB ✓
```

Four megabytes — the obvious first guess — is never enough, and a 0.6B model needs as much as a 27B
one. The header is dominated by the tokenizer vocabulary and its merges, which barely vary with
parameter count, so the threshold is a property of the format rather than of the model.

**Trade-off.** The crawl gets slower and heavier: measured at `--top 40`, 8m24s against 2m28s, and
about 16 MB per admitted model. That is a scheduled job's cost, paid once a day, so that every
client can answer the question offline.

**Rejected: making the parser tolerate truncation.** It would let a smaller prefix work, at the cost
of complicating a component that is well tested and that everything else depends on, to save
bandwidth in a nightly job.

---

## D2 — Unknown is reported as unknown

**Decision.** A model whose header cannot be read is indexed without a `fit` block, and `doctor`
counts it separately.

**Rationale.** Three of thirty-three models in a real crawl had no readable shape — all of them
speech models (`parakeet`, `nemotron-asr`, `cohere-transcribe`) whose GGUF headers carry no
transformer hyperparameters. Guessing would produce a confident wrong number; dropping them silently
is Foundry Local [#792](https://github.com/microsoft/Foundry-Local/issues/792), a catalogue that
removes what it cannot use and leaves the user no way to tell.

---

## D3 — A machine with no accelerator is a machine, not an error

**Decision.** When no device is visible, models are priced against **free host memory** and the
answer is labelled as such.

**Rationale.** llama.cpp runs on the CPU, and most laptops have nothing else. A feature that answers
"which model should I choose" only for people who already have a discrete GPU is answering the wrong
audience.

```
  Runs on this machine · in system memory at 8192 context · no accelerator visible
    NAME                               QUANT     DOWNLOAD    LOADED
    gemma-4-31b-it                     Q4_K_S     16.2 GB   31.4 GB
    ...
    1 more need more memory than this machine has free
    3 could not be priced; the index has no header for them

    Ordered by size, not by merit: this reports what fits, never what is good.
    These fit in RAM and run on the CPU, which is far slower than a GPU;
    the largest will generate a few tokens per second at best.
```

**The speed caveat is a sentence, not a filter.** Refusing to list large models on a CPU would be a
hidden threshold, which ADR 0003 D1 forbids by name. Saying that they will be slow is a fact the
user can act on; deciding for them which sizes are acceptable is not this program's call.

---

## D3a — Correction: the machine that motivated D3 was not CPU-only

This decision was first written citing the development machine as evidence: it detected CUDA and
Vulkan, installed and verified a CUDA payload, and enumerated **no devices**, so the feature printed
nothing at all. That was recorded as "CPU-only machines are common".

**The evidence was wrong, and checking it found a real defect.** The machine has an NVIDIA Quadro
P620. Its driver is 516.40, whose ceiling is **CUDA 11.7**, and the payload chosen for it was
**CUDA 13.3**. That payload loaded, ran, and printed an empty device list with no error. The Vulkan
payload — already the second entry in the same candidate list — reported
`Vulkan0: Quadro P620 (2191 MiB)` on the same machine.

D3 itself stands: genuinely CPU-only machines exist and must be answered. But the machine used as
its evidence was a GPU machine being told it had none, which is D4 below.

---

## D4 — A payload that enumerates nothing is a rejected candidate, not an answer

**Decision.** When accelerators were detected but the selected payload reports no devices, move to
the next candidate — installing it if necessary — and accept a blind payload only at the last
candidate, which is always CPU.

**Rationale.** Accelerator detection is a file-presence test: `nvcuda.dll` exists, so CUDA is offered
first (`AcceleratorProbe.cs`). It cannot see the driver's version, and therefore cannot see whether
the driver can run the CUDA version the payload was built against. When it cannot, nothing fails —
the payload starts and lists no devices — and every layer above concludes the machine has no GPU.

That is precisely Foundry Local
[#792](https://github.com/microsoft/Foundry-Local/issues/792), cited in this repository's own
research as the failure to avoid: a component that cannot load quietly removes the accelerator
variants, and inference is an order of magnitude slower with nothing on screen to explain it. It was
reproduced here by accident, in this project, on the machine it was being written on.

Measured after the change, on that machine:

```
  Devices
    Vulkan0    Quadro P620 · 1.8 GB free of 2.1 GB
```

and a real run placed weights on it: `Vulkan0 holds 854 MB`. Before the change the same command ran
entirely on the CPU.

**`doctor` distinguishes the two situations,** because their remedies are opposite — one is a driver
problem and the other is simply a CPU machine:

```
  Devices
    Cuda, Vulkan detected, but the win-cuda-13.3-x64 payload enumerates none
    usually a driver older than the backend's CUDA version;
    the next candidate is tried on the next run: win-vulkan-x64, win-cpu-x64
```

**Rejected: reading the driver version and choosing from it.** It would mean a table mapping driver
versions to CUDA versions, maintained by hand, for every vendor — a compiled-in fact that goes
stale, which ADR 0002 D0 rejects. Asking the payload what it can see is the same question answered
by the component that actually has to answer it.

**Rejected: probing on every launch.** The walk stops at the first candidate that sees a device, and
a machine with no accelerator detected skips it entirely, so the common paths pay nothing.

---

## D4 — One quantization per model, the largest that fits

**Decision.** Each model appears once, at the largest quantization this machine can hold.

**Rationale.** Six quantizations of one model are not six answers, and listing them would push every
other model off the screen. The largest that fits is the best quality of those weights the machine
can hold, which is the useful one.

---

## D5 — Ordered by fit, never by merit

**Decision.** The list is ordered by predicted footprint, largest first, with the alias as a final
key so the output is reproducible.

**Rationale.** ADR 0002 D2. This project has no privileged basis for judging model quality and would
have to revise that judgement constantly. Feasibility on the user's own hardware is the thing only
it can compute, and the biggest model that fits is the most capability the machine can hold.

The printed line saying so is part of the decision: a ranked list with no explanation reads as a
recommendation.

---

## D6 — The GGUF adapter lives in the composition root

**Decision.** `IModelHeaderReader` is declared in Core; `GgufHeaderReader` implements it in the
Server.

**Rationale.** `Rodel.Inference.Runtime.LlamaCpp` does not reference Core, and Core must not
reference a backend. The Server references both, which makes it the place where a format-specific
reader is wired to a format-neutral crawl — the same shape `ModelFitPlanner` already has with
`IInferenceRuntime`. It also makes a crawl testable with no network and no real GGUF.

---

## Consequences

- The index schema gains an optional field. Older clients ignore it; a client that has it and a
  model that lacks it reports unknown. No version bump was needed.
- `rin doctor` now reads the index and prices every entry, which is arithmetic over a few dozen
  entries and adds no measurable time.
- The scheduled crawl needs a longer timeout, and now transfers a few gigabytes per run.

## Deferred

- **Predicted tokens per second.** The roadmap sketches it, and it would be the most useful column
  on the table. It needs a throughput model calibrated per device and per quantization, and an
  uncalibrated guess printed next to exact memory figures would borrow their credibility. It waits
  for measurements.
