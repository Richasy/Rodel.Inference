---
applyTo: "src/**,tests/**,build/**,website/**"
---

# Verification loop (Rodel.Inference)

This project supervises native worker processes and speaks several wire protocols verbatim. Both
facts shape verification: process lifecycle bugs are invisible to unit tests, and "the route is
registered" is not the same as "the client works".

## Principles (strongest → weakest)

1. **Data assertions over live inference.** Canonical event streams, protocol translations,
   manifest/digest handling, memory estimates, and scheduler decisions are plain data; assert them
   headless in milliseconds with no model loaded.
2. **Fake the worker, not the protocol.** A test double implementing `IInferenceRuntime` with a
   scripted `InferenceEvent` sequence exercises the control plane without a GPU; reserve real
   `llama-server` / ONNX / audio.cpp launches for small integration checks.
3. **Protocol conformance is a golden test.** Pin exact wire bytes (SSE framing, event ordering,
   terminal markers) per supported protocol as snapshots.
4. **AOT gate from commit 1.** `Server`, `Tray`, and `Worker.Onnx` publish with NativeAOT; every
   library carries `IsAotCompatible=true` so reflection-based JSON/code fails when introduced.
5. **Process hygiene is correctness.** Tests launching a worker must assert the process tree exits.

**Key seam**: `IInferenceRuntime` / `IInferenceWorker` is simultaneously the backend-isolation seam,
headless-test seam, and verification boundary. Assert everything above it as data; integration-test
only what is below it.

## Per layer

- **Abstractions / Payloads:** pure contracts and verification rules; verified by compilation above.
- **Model store:** digest validation, path traversal rejection, blob dedup, resume, atomic publish.
- **Scheduler:** fit estimation, placement, eviction order, keep-alive, OOM retry, crash backoff
  against a fake runtime with scripted hardware profiles.
- **Runtimes (`LlamaCpp`, `OnnxRuntimeGenAI`, `AudioCpp`):** payload resolution and argument
  construction as pure data assertions; process launch and readiness as narrow integration tests.
- **Server:** golden protocol snapshots per protocol plus cancellation propagation tests.

## Commit gate (hard rule)

**No commit unless all are clean (0 warnings / 0 errors):**

1. `pwsh ./build/check-style.ps1` (runs `dotnet format Rodel.Inference.slnx --no-restore --verify-no-changes`; add `-Fix` to apply).
2. `dotnet build Rodel.Inference.slnx` reports **0 warnings / 0 errors**.
3. `dotnet test Rodel.Inference.slnx` passes (MTP runner — never pass `--nologo`).
4. `pwsh ./build/check-dependencies.ps1` reports zero known NuGet advisories.
5. If user-visible behaviour changed, `website/` is updated in **both languages** and passes
   `npm run lint`, `npm run types:check`, `npm run build`, and `npm run check:static` in `website/`.

Packaging or native-runtime changes must also pass `pwsh ./build/pack-onnx-worker.ps1` (publishes
NativeAOT executables, packs all 7 packages, builds an isolated consumer, preserves license/readme).

## AOT smoke

```powershell
dotnet publish src\Rodel.Inference.Server\Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help
```

`PublishAot` lives in each executable's `.csproj`; **never** pass `-p:PublishAot=true` globally.

## Post-feature self-review

Before declaring a feature complete, run the design checks in
[`design.instructions.md`](design.instructions.md) (upstream issue audit, design justification,
bilingual `website/` sync, pitfalls refresh in `docs/pitfalls-reference.md`), perform a gap analysis
against `ollama/ollama` and `ggml-org/llama.cpp` (`MISSING-COMMON` / `MISSING-NICHE` / `OK`), and
re-run the full gate above.
