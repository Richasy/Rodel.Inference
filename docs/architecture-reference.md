# Architecture Reference (Rodel.Inference)

Deep reference material moved out of root `AGENTS.md` so the contributor index stays compact.
For project placement rules see [`source-tree.md`](source-tree.md); for build and packaging commands
see [`development.md`](development.md); for reproducible gotchas see
[`pitfalls-reference.md`](pitfalls-reference.md).

## Product Positioning

`Rodel.Inference` is **not** "another Ollama" (`llama-server` already ships router mode, model
lifecycle, Hugging Face downloads, idle sleep, and OpenAI + Anthropic surfaces). It is a reliable
**local model operating layer for the .NET ecosystem**, built on four differentiation pillars:

1. **Windows first-class deployment** — native Windows Service (`LocalService` least privilege),
   Windows Job Object process-tree cleanup, ETW and Windows Event Log, ARM64 support, corporate
   proxy/private CA interop, and digest-verified backend payloads with controlled updates.
2. **Process isolation and crash recovery** — native inference kernels run in isolated worker child
   processes so access violations, native assertions, or driver faults never kill the control plane;
   bounded OOM downgrade retry and capped crash-loop backoff recover cleanly.
3. **Multi-engine unified scheduling** — GGUF (`llama.cpp`), ONNX Runtime GenAI (CUDA + Windows NPU
   probe), and speech synthesis (`audio.cpp`) scheduled behind one canonical model store and
   residency table.
4. **Defensible model provenance** — immutable Hugging Face commits, SHA-256 blob digests,
   license/notice layers, and recorded gated/derivative license acceptance.

**Dual-mode NuGet facade (`Embedded` / `Client`)**: One .NET / `Microsoft.Extensions.AI` API either
embeds the control plane inside a desktop application (zero external daemon prerequisite) or attaches
to a running resident daemon so multiple applications share loaded weights.

## Verified Upstream Architectural Findings (Do Not Re-litigate)

### Ollama abandoned its in-process Go inference engine

Verified directly in upstream source:

- `ollama/CMakeLists.txt:39` — "GGML backend for inference is provided by llama-server"
- `ollama/llm/llama_server.go:1` — "wraps the llama-server binary as a subprocess"
- `ollama/runner/runner.go` — Go runner remains only for `--imagegen-engine` / `--mlx-engine`
- `ollama/LLAMA_CPP_VERSION` — pins an upstream tag, fetches source via `FetchContent`, and patches

We supervise upstream worker binaries out-of-process rather than repeating the path Ollama already
built and retired.

### Why LLamaSharp is not the primary backend (measured 2026-07)

- LLamaSharp `v0.27.0` pinned llama.cpp commit `3f7c29d3` (2026-04-16) against upstream HEAD
  (2026-07-24) — ~3.3 months behind, whereas Ollama (`b10091` vs `b10107`) trailed by only days.
- `llama-server` router mode, `mtmd` multimodal support, built-in tools, chat templates, and
  Anthropic compatibility live in `tools/server/` and are unreachable through a `libllama` binding.
- Static backend initialization locks backend choice per process, blocking runtime switching across
  CUDA, Vulkan, and CPU that the scheduler requires.
- `include/llama.h` (84 KB, 242 `LLAMA_API` exports) churns daily; hand-maintained bindings lag.
- LLamaSharp remains only an optional, explicitly opted-in trusted in-process backend.

### Upstream prebuilt distribution strategy

Upstream llama.cpp publishes daily Windows prebuilt archives with zero C++ toolchain requirement:

```text
llama-b10107-bin-win-cpu-x64.zip          17.4 MB
llama-b10107-bin-win-vulkan-x64.zip       31.9 MB
llama-b10107-bin-win-cuda-13.3-x64.zip   137.7 MB
llama-b10107-bin-win-cpu-arm64.zip        11.5 MB
(plus hip-radeon, sycl, openvino, opencl-adreno)
```

## External Reference Repository Map

Local clone locations depend on the machine; never commit personal directory paths.

| Repository | Remote | Why it is referenced |
| --- | --- | --- |
| **ollama** (primary) | `ollama/ollama` | Control-plane reference (MIT, Go): `server/sched.go` scheduling & VRAM accounting, `server/routes.go` API surface, `manifest/` CAS store, `llm/llama_server.go` subprocess supervision, `discover/` hardware probing. MIT covers code only, not upstream model weights/terms. |
| **llama.cpp** (primary) | `ggml-org/llama.cpp` | Inference kernel & worker protocol authority (MIT): `tools/server/README.md` (router mode, `/models*`, `--sleep-idle-seconds`, slots/continuous batching, grammar, `mtmd` multimodal, OpenAI + Anthropic endpoints) and `include/llama.h`. |
| **ggml** | `ggml-org/ggml` | Tensor runtime & dynamic backend loader (`GGML_BACKEND_DL`). |
| **Sprout** | `Richasy/Sprout` | Engineering conventions origin: `.editorconfig`, `Directory.Build.props` quality gates, ADR format, Win32 tray shell seams. |

For horizontal comparisons (LocalAI, Jan, llama-swap, Docker Model Runner, RamaLama, Foundry Local),
inspect remote repositories on demand rather than requiring local clones.

## Architecture Decision Records (`docs/decisions/`)

**ADR numbering rule**: Use a placeholder during development and claim `max + 1` on `main` at merge
time so reserved ranges never leave gaps.

- [ADR 0001 — Foundation](decisions/0001-foundation.md): `net10.0` + NativeAOT baseline, process-isolation red line, prebuilt llama.cpp binaries (not LLamaSharp), canonical `InferenceEvent` stream, CAS store.
- [ADR 0002 — Model knowledge is fetched, not baked](decisions/0002-model-knowledge.md): Algorithms in binary, facts in refreshable HF/ModelScope index, anti-noise filter, `rin` naming.
- [ADR 0003 — Fit is predicted here, enforced upstream](decisions/0003-model-fit.md): Pure-function memory prediction vs upstream `--fit`, no hidden safety margin, `--list-devices`, per-device budgets, `--ctx-size` total cache semantics.
- [ADR 0004 — The scheduler decides as data, and evicts by exiting](decisions/0004-scheduler.md): Pure-function decisions, request-driven, resident measured reconciliation, never evict busy workers, total eviction order, field-by-field reuse (excluding keep-alive), unload = process exit, capped crash backoff.
- [ADR 0005 — The OpenAI surface is rendered, not proxied](decisions/0005-openai-surface.md): Render from canonical events, golden byte snapshots, incremental tool-call deltas + real indices, relaxed JSON escaping, loopback-only default + refuse unauthenticated external bind, port `11922`.
- [ADR 0006 — A worker's purpose is part of what it is](decisions/0006-embeddings.md): `--embeddings` is a restriction (`ModelLoadOptions.Purpose`), mandatory `encoding_format: base64`, index-ordered batches, reject token arrays.
- [ADR 0007 — Three protocols, and Ollama is not one of them](decisions/0007-protocol-scope.md): Fixed surface: OpenAI Chat Completions, OpenAI Responses, Anthropic Messages; Ollama native permanently out of scope.
- [ADR 0008 — One API, two modes, and the mode is never a secret](decisions/0008-dual-mode-sdk.md): Dedicated `Rodel.Inference` facade + `Microsoft.Extensions.AI` adapters, shared canonical translator with dual-mode equivalence tests, ordered endpoint list, explicit-must-answer / probed-falls-back, `/health` identity handshake, write-time bind→connect conversion, never auto-start daemon.
- [ADR 0009 — A Windows service is viable, and the measurement is the reason](decisions/0009-windows-service.md): Measured RTX 4090 GPU access from session 0 (`LocalService` 4545 t/s, `SYSTEM` 5194 t/s vs interactive 5111 t/s); least-privilege `LocalService`, read-only model store, post-`StartAsync` device probe, `%ProgramData%` discovery file, `install`/`uninstall`.
- [ADR 0010 — An interactive run borrows the service, unless it pinned something](decisions/0010-run-attach.md): Attach when unpinned + no `--local` + handshake OK + service lists model; pinned options always run private; query service `/ps` for residency; explain every placement decision.
- [ADR 0011 — The tray watches the daemon, and never owns it](decisions/0011-tray-ownership.md): Separate `rin-tray` WinExe (bare Win32 `LibraryImport` + `[UnmanagedCallersOnly]`), observer-only (`TrayStatePolicy` 5×3 matrix), UAC via `ShellExecuteExW("runas", sc.exe)`, `StartupApproved` honored, `ITrayShell` recording fake seam.
- [ADR 0012 — A backend payload is verified against the index, not against itself](decisions/0012-payload-verification.md): Second-channel SHA-256 verification against GitHub release API `digest`, stream-hash during download, distinct short-transfer vs digest-mismatch errors, verify before extract, `rin-payload.json` audit trail.
- [ADR 0013 — A mirror is configured; a proxy is not](decisions/0013-network-endpoints.md): Plain `HttpClient` honors system/env proxies (`rin doctor` diagnoses); mirror via `HF_ENDPOINT` > `config.json` > official hub; D9 correction: .NET does NOT bypass loopback automatically, so all local calls use `LoopbackHttp` (`UseProxy = false`).
- [ADR 0014 — A short name is a model, and the tag is always a quantization](decisions/0014-model-index.md)
- [ADR 0015 — Acquisition is one act, and a split model is not loadable in pieces](decisions/0015-pull.md)
- [ADR 0016 — What this machine can run is computed, and CPU-only is a machine](decisions/0016-machine-fit.md)
- [ADR 0017 — The Anthropic surface is rendered too, and it does not guess](decisions/0017-anthropic-messages.md)
- [ADR 0018 — A protocol is rendered from the stream, and refused where it needs a memory](decisions/0018-responses-surface.md)
- [ADR 0019 — Both log channels were already wired; nothing was speaking](decisions/0019-diagnostics.md)
- [ADR 0020 — The surface is completed where a client breaks, and stops where it would lie](decisions/0020-api-surface.md)
- [ADR 0021 — A reranker is a third worker, and its score is not a probability](decisions/0021-rerank.md)
- [ADR 0022 — A second backend is proven on hardware nobody has](decisions/0022-onnx-npu-backend.md)
- [ADR 0023 — Media is delivered, or the request is refused](decisions/0023-multimodal-input.md)
- [ADR 0024 — What a refactor may not change is written down as a test](decisions/0024-behaviour-preserving-change.md)
- [ADR 0025 — What is installed is what runs, and a stated build is never substituted](decisions/0025-backend-build-selection.md)
- [ADR 0026 — A constraint is served or refused, never dropped](decisions/0026-constrained-output.md)
- [ADR 0027 — Speculation is a relation between two models, so it is not a flag on one](decisions/0027-speculation-shape.md)
- [ADR 0028 — A backend is a build and a variant, and only one of them was choosable](decisions/0028-backend-choice.md)
- [ADR 0029 — A model's own account of itself is a separate question from what it costs](decisions/0029-model-show.md)
- [ADR 0030 — A cache belongs to the blocks that have one](decisions/0030-hybrid-kv-cache.md)
- [ADR 0031 — A model thinks out loud, and the wait says what it is waiting for](decisions/0031-reasoning-display.md)
- [ADR 0032 — A layer that looks at a window is not charged for the context](decisions/0032-sliding-window-kv.md)
- [ADR 0033 — What a conversation cost is a measurement, not a stopwatch](decisions/0033-session-usage.md)
- [ADR 0034 — A profile is how a model is loaded, and the prompt comes with it](decisions/0034-profiles.md)
- [ADR 0035 — Speech is a separate contract, and audio.cpp is its worker](decisions/0035-audio-speech.md)
