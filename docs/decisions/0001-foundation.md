# ADR 0001 — Foundation

- **Status:** Accepted
- **Date:** 2026-07-25
- **Context:** Rodel.Inference is a local model inference stack for .NET, delivered as both a
  resident service with a CLI and a NuGet core package other applications embed. These are the
  foundational decisions taken after a source-level survey of Ollama and llama.cpp plus a review of
  the .NET inference ecosystem. Long narrative: [`docs/investigation/`](../investigation/).

This is a consolidated foundation ADR. Each decision (D0–D7) is independently load-bearing.

---

## D0 — Runtime baseline

**Decision.** Target `net10.0`; `LangVersion=preview`; publish the Server with **NativeAOT**;
every library carries `IsAotCompatible=true`.

**Rationale.** The executable is both a daemon and a CLI. A CLI pays process startup on every
invocation, so AOT's instant start is a user-visible feature, and a single self-contained binary
removes the shared-runtime prerequisite from installation. Enabling it from the first commit means
a reflection-dependent dependency is rejected when it is introduced rather than discovered during
release preparation.

**Trade-offs.** JSON must use the source-generated serializer, and any dependency that requires
runtime code generation is disqualified. Verified at foundation time: the Server publishes to a
4.1 MB `rodel-inference.exe` that runs.

**Rejected.** A framework-dependent deployment (installation prerequisite, slower CLI start), and
deferring AOT until later (the point of the gate is that it fails cheaply and early).

---

## D1 — Target framework is portable, not `net10.0-windows`

**Decision.** Build for plain `net10.0`. Windows-specific hosting — Service registration, Job
Objects, Event Log — lives behind runtime-checked seams and conditional package references.

**Rationale.** Windows is the differentiation, not a restriction. The control plane, the model
store and the worker protocol are all portable; nothing in them needs the Windows TFM. Choosing the
Windows TFM would close the door on a Linux host for no present benefit.

**Trade-offs.** Windows-only functionality needs an availability check rather than a compile-time
guarantee.

---

## D2 — Inference runs in isolated worker processes

**Decision.** The control plane **never** loads a native inference library. Each loaded model is
served by a separate child process that the supervisor owns, communicating over HTTP on a loopback
port with a per-launch bearer token, enrolled in a Windows Job Object where available.

**Rationale.** This is the decision the whole architecture rests on, and it is empirically
validated upstream: Ollama built its own in-process Go engine and then **removed it**, moving text
inference to an upstream `llama-server` subprocess (`ollama/CMakeLists.txt` line 39;
`ollama/llm/llama_server.go` line 1; `ollama/runner/runner.go` now only dispatches image and MLX
engines). An in-process binding also makes an access violation, a native assertion, an ABI mismatch
or a driver fault fatal to the entire service, which is unacceptable for a resident daemon.

Process isolation additionally buys: independent restart after a crash, OOM recovery by killing one
worker rather than the host, per-model backend selection in one deployment, and the ability to run
backends whose global initialization is not re-entrant.

**Trade-offs.** An IPC hop per request and a per-worker memory floor. Neither is material next to
the milliseconds a decode step already costs.

**Rejected.** Loading `libllama` in-process by default. An explicitly opted-in embedded mode may be
offered later for single-application desktop scenarios, clearly marked as trusted.

---

## D3 — llama.cpp is consumed as a released binary, not vendored source

**Decision.** Pin an upstream llama.cpp build number as **data**. Resolve and download the official
prebuilt release archive matching the host's accelerator and architecture on demand.

**Rationale.** Upstream publishes per-backend Windows archives on every build — CPU x64/arm64,
CUDA, Vulkan, HIP, SYCL, OpenVINO, OpenCL. Consuming them keeps this repository free of a C++
toolchain and CI matrix while staying within days of upstream, which is what Ollama achieves by
pinning a tag. Vendoring source would import the entire native build problem for no gain.

**Trade-offs.** A first-run download, and a dependency on upstream's release cadence and asset
naming. Payload identity is therefore modelled explicitly so a naming change is a one-line fix.

---

## D4 — LLamaSharp is not the default backend

**Decision.** Do not build on LLamaSharp as the primary path. Keep it as a possible opt-in
in-process backend only.

**Rationale.** Measured on 2026-07-25: LLamaSharp v0.27.0, the latest release, pins llama.cpp
commit `3f7c29d3` dated 2026-04-16, while upstream `HEAD` is 2026-07-24 — roughly a **3.3 month**
lag, against Ollama's few days. More decisively, the features this project needs most —
`llama-server`'s router mode, multimodal `mtmd`, built-in tools, chat-template handling and the
Anthropic-compatible surface — live in llama.cpp's `tools/server/`, which a library binding cannot
reach at all. A binding also fixes backend selection at static initialization, so one process
cannot switch between CUDA, Vulkan and CPU, which the scheduler requires.

**Trade-offs.** We give up in-process call latency, which D2 already rejected on other grounds.

---

## D5 — One canonical event stream, translated per protocol

**Decision.** Every backend emits a single internal `InferenceEvent` stream. Each wire protocol —
OpenAI Chat Completions, OpenAI Responses, Ollama NDJSON, Anthropic Messages — is an independent
translation of it.

**Rationale.** Without this seam the cost is backends multiplied by protocols, and every new
backend must re-implement every protocol correctly. With it, a backend is written once and a
protocol is written once. Reasoning is a distinct channel from output text because the protocols
disagree on how to surface it, and merging them makes the distinction unrecoverable downstream.

**Trade-offs.** One extra mapping layer, and a protocol feature with no canonical representation
must be added to the canonical model first.

> **Update.** The protocol set named here has been narrowed: Ollama NDJSON is no longer planned, and
> the surface is OpenAI Chat Completions, OpenAI Responses and Anthropic Messages. The decision this
> section records is unaffected — the seam exists because there is more than one protocol, and there
> still is. See ADR 0007.

---

## D6 — Contracts model the whole engine, not just chat

**Decision.** `Rodel.Inference.Abstractions` exposes hardware probing, model inspection, memory
estimation, worker lifetime and metrics as first-class operations, and takes **no dependency
outside the BCL**. `Microsoft.Extensions.AI` types are an adapter layer above it, not the contract.

**Rationale.** `IChatClient` deliberately does not model model pulling, backend selection, load and
unload, memory estimation, KV leases, quantization, grammar compilation or batching policy. A local
host must decide *whether* a model can be loaded before committing to load it, so those steps have
to be separate and individually testable or the scheduler cannot plan. Exposing both layers gives
downstream applications ecosystem portability through `IChatClient` without capping what the engine
can express. Keeping the contract assembly dependency-free matters because every dependency added
here propagates to every consumer of the NuGet core package.

**Trade-offs.** Two layers to maintain. The adapter is thin and mechanical.

---

## D7 — Model store is content-addressed with immutable digests

**Decision.** Mutable names live in `manifests/`; immutable content lives in `blobs/sha256-<hex>`.
Downloads land in `partial/` and are renamed in only after digest verification. Every stored
reference records the digest it resolved to, plus provenance: source repository, upstream commit or
OCI manifest digest, license and acceptance state.

**Rationale.** This is the OCI-shaped layout Ollama uses (`ollama/manifest/`), so an artifact pulled
from an OCI registry maps onto it without translation, and two tags sharing a weights file store it
once. Recording provenance is not bookkeeping: a tag can be repointed upstream, so a record keeping
only the name cannot describe what actually ran, and gated or licence-restricted models need an
auditable acceptance trail. Upstream project licences cover code, never model weights or their
acceptable-use terms.

**Trade-offs.** More metadata than a flat directory of GGUF files. That metadata is the
differentiator identified for enterprise use.

