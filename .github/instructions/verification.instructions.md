---
applyTo: "**"
---

# Verification loop (Rodel.Inference)

This project supervises native worker processes and speaks several wire protocols verbatim. Both
facts shape verification: process lifecycle bugs are invisible to unit tests, and "the route is
registered" is not the same as "the client works".

## Principles (strongest → weakest)

1. **Data assertions over live inference.** The canonical event stream, protocol translations,
   manifest/digest handling, memory estimates and scheduler decisions are plain data. Assert them
   headless, in milliseconds, with no model loaded.
2. **Fake the worker, not the protocol.** A test double that implements `IInferenceRuntime` and
   replays a scripted `InferenceEvent` sequence exercises the whole control plane without a GPU.
   Reserve real `llama-server` launches for a small set of integration tests.
3. **Protocol conformance is a golden test.** For every supported protocol, pin the exact byte
   stream a client receives — SSE framing, event ordering, terminal markers — as a snapshot.
4. **AOT gate from commit 1.** The Server publishes with NativeAOT. Reflection- or
   `System.Text.Json`-reflection-dependent code must be rejected when it is introduced, not at
   release time. Every library carries `IsAotCompatible=true`.
5. **Process hygiene is correctness.** A test that launches a worker must assert the process tree
   is gone afterwards. A leaked `llama-server` holding several GB of VRAM is a real failure mode.

## Key insight

`IInferenceRuntime` / `IInferenceWorker` is simultaneously the **backend-isolation seam**, the
**headless-test seam** and the **verification boundary**. Assert everything above it as data;
integration-test only what is below it.

## Per layer

- **Abstractions:** pure contracts; verified by the fact that everything above compiles against
  them without casting to a concrete type.
- **Model store:** digest validation, path traversal rejection, blob deduplication, resume and
  atomic publish. Filesystem tests on a temp root.
- **Scheduler:** fit estimation, placement, eviction order, keep-alive expiry, OOM retry and
  crash-loop throttling — all against a fake runtime with scripted hardware profiles.
- **Runtime.LlamaCpp:** payload resolution and argument construction are pure functions and get
  data assertions; process launch and readiness get a small integration suite.
- **Server:** protocol translation snapshots per protocol, plus cancellation propagation tests.

## The dev loop (every change)

`implement → dotnet format → build (analyzers + EnforceCodeStyleInBuild + TreatWarningsAsErrors)
→ headless tests → protocol snapshots (if it touches an endpoint) → AOT publish smoke.`

## Commit gate (hard rule)

**No commit unless all are clean:**

1. `dotnet format Rodel.Inference.slnx --verify-no-changes` exits 0.
2. `dotnet build Rodel.Inference.slnx` reports **0 warnings / 0 errors**.
3. `dotnet test Rodel.Inference.slnx` passes.
4. If the change alters user-visible behaviour, `website/` is updated **in both languages** and
   `npm run build` succeeds in `website/`.

Use `pwsh ./build/check-style.ps1` as the shared style-check entry point and add `-Fix` to apply fixes.
`pwsh ./build/check-dependencies.ps1` rejects known NuGet advisories, including transitive packages.
PR validation also runs website lint/type/audit checks and `build/pack-onnx-worker.ps1`, which
publishes the NativeAOT executables and builds an isolated consumer of the complete package feed.
Packaging changes must pass that consumer check and preserve all license/readme assets.

No exceptions — fix or revert first; never commit a dirty or warning-emitting tree.

## AOT smoke

```powershell
dotnet publish src\Rodel.Inference.Server\Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help
```

`PublishAot` lives in the Server csproj. Do **not** pass `-p:PublishAot=true` on the command line:
a command-line `-p:` is a global property applied to every project in the graph.

## Post-feature self-review (mandatory, self-initiated)

When a feature's implementation and tests pass, **before** declaring it done:

1. **Read the upstream issue tracker**, not just the upstream implementation. Search
   `ollama/ollama` and `ggml-org/llama.cpp` for the feature, sorted by reactions, and read the
   failures. Every recurring failure becomes a design decision and a test, with the issue cited.
   See [`design.instructions.md`](design.instructions.md).
2. **Question whether the design is justified.** What breaks if this element is removed? Does it
   duplicate something? Does a rule exist only to disambiguate it? Delete rather than defend, even
   if it was merged an hour ago.
3. **Docs are part of "done".** Update `website/` in **both languages** in the same pull request,
   with console output copied from real runs, and refresh the DO/DON'T assertions.
4. **Gap analysis against the references.** Read the corresponding implementation **and its tests**
   in `repos\ollama` and `repos\llama.cpp`. Classify each gap: **MISSING-COMMON** (add now),
   **MISSING-NICHE** (defer with an ADR note), or **OK**.
5. **Re-run the full gate** after any additions, then commit.
