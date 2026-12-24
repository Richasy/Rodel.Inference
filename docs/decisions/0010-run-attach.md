# ADR 0010 — An interactive run borrows the service, unless it pinned something

**Status:** Accepted
**Date:** 2026-07

## Context

`rin serve` holds models resident for the whole machine, and ADR 0009 made it installable as a
service so it is usually running. `rin run` still started its own worker through its own scheduler,
so a user with a service holding `qwen3:4b` who typed `rin run qwen3:4b` paid for the weights twice
— the exact waste ADR 0008 removed for library consumers and left behind for the command line.

This was deferred in ADR 0008 with a reason that turns out to be wrong, and the correction is worth
stating plainly because it is what unblocked the work:

> "an attached session cannot print the hardware probe, the fit plan or the measured allocation"

Two thirds of that is false and the last third is available. The probe reads
`llama-server --list-devices` and the plan is arithmetic over the GGUF header and this machine —
neither needs to own the worker. The measured allocation is reported by the service's own `/ps`,
which already returns `device_memory_bytes` per resident model. Nothing about attaching costs the
run its output.

## Decisions

### D1. Attach when there is nothing in the way, and say so either way

`rin run` uses a running service when **all** of the following hold: nothing was pinned, `--local`
was not given, a service answered the identifying handshake, and that service actually serves this
model. Otherwise it runs a private worker, exactly as before.

Every outcome prints one sentence naming which happened and why. A run that quietly changed where it
executed would be a run whose memory cost nobody can account for.

Discovery is the SDK's, not a second copy of it: the ordered endpoint list, the handshake and the
loopback rewriting live in `Rodel.Inference` and are tested there.

### D2. Anything pinned means a private worker, with no comparison against what is resident

`--ctx` and `--gpu-layers` are decided when a model is *loaded*. A run that pins one and attaches to
a service holding that model differently has three possible behaviours, and the evidence rules out
two:

- **Silently ignore the flag.** A filed defect elsewhere: LM Studio
  [#1463](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463), where just-in-time
  loading dropped a saved context length.
- **Silently reload the service's copy.** This evicts a model other applications are using. ollama
  [#8029](https://github.com/ollama/ollama/issues/8029) is two clients with different context sizes
  thrashing one model in and out; [#8903](https://github.com/ollama/ollama/issues/8903) is the same
  between two front-ends; [#10948](https://github.com/ollama/ollama/issues/10948) and
  [#5842](https://github.com/ollama/ollama/issues/5842) are the same class.
- **Run privately.** Honest, harmless, and what happens.

There is deliberately **no** comparison between the pinned values and the resident ones. It would
save a worker only when they happen to match, and it would require a rule for whether an explicit
`--ctx 4096` matches a model the service loaded at the backend's default — a rule existing purely to
disambiguate the optimisation that created it. The upstream research proposed an interactive prompt
for this case; a command that may be scripted must not stop to ask a question.

### D3. Availability is asked of the service, not worked out from paths

A service is pinned to the store it was installed against (ADR 0009 D4), so it can be running and
still not serve a model just pulled into a different one. `rin run` asks it what it serves. Comparing
store paths would be a second source of truth about the same question, and the one that can be stale.

### D4. The measured allocation is read from the service

When attached, the run prints what the service reports holding, and says plainly when the model is
not resident yet. It does not print a local prediction-versus-measurement comparison for a load it
did not perform — describing a state the runtime is not in is Jan
[#8517](https://github.com/janhq/jan/issues/8517), a model shown as loaded while device memory was
empty.

### D5. `--local` exists because this changes an existing command

Pinning an unrelated load option should not be the only way to get a private worker. One flag, one
meaning, and it makes a behaviour change opt-out-able for anyone who was relying on the old one.

### D6. The executable references its own package

The attached path goes through `Rodel.Inference` rather than a second implementation of this
project's own wire format. The alternative was roughly 120 lines in the executable, which already has
the OpenAI DTOs because it serves them.

**The cost is real and was measured:** `rin.exe` grows from 16.70 MB to 20.09 MB, about 20 %. A small
install is a stated product trade (`docs/roadmap.md`), so this is not free. It is accepted because
the alternative is a second reader of our own SSE living beside the first, and two renderings of one
protocol drifting apart is a failure this repository has already designed against once — ADR 0008 D2
exists entirely to prevent it.

## Consequences

- A model used through `rin run` now stays resident after the conversation ends, because the service
  owns it and its keep-alive applies. That is the intent, and it is a visible change: leaving a
  conversation no longer frees device memory.
- `rin run` still pulls. The daemon serves only what is already in the store (ADR 0005), so fetching
  remains the command line's job even when the conversation is not.
- A private run does not disturb the service. Verified: after `rin run --ctx 4096` completed, the
  service's residency was byte-for-byte unchanged.

## Verification

Against a service on port 11923, with a model in the store:

```
  Worker
    using the service at http://127.0.0.1:11923/, which keeps the model loaded for every application.
    not loaded yet; the service loads it on the first message
```

then, once the service had loaded it:

```
  Worker
    using the service at http://127.0.0.1:11923/, which keeps the model loaded for every application.
    CUDA0 holds 4.8 GB in the service
```

and with a pinned context length:

```
  Worker
    running in a private worker: --ctx is decided when a model loads, and a running service holds
    its own copy for every application on this machine.
    ready in 1.2s
    CUDA0 holds 798 MB
    predicted 887 MB on device · 89 MB less than predicted
```

`GET /ps` on the service before and after that private run returned the same
`"device_memory_bytes":{"CUDA0":5102339357}` — the private worker took nothing from it.

## Update to ADR 0008

The deferral note in ADR 0008 stated that an attached `rin run` could not produce the hardware probe,
the fit plan or the measured allocation. That is corrected here rather than rewritten there: the
first two are local computations and the third is served by `/ps`.
