# Rodel.Inference Contributor Instructions

> Local model operating layer for .NET: a Windows-first resident daemon + CLI (`rin`) and dual-mode (`Embedded`/`Client`) NuGet facade supervising isolated native workers (`llama.cpp`, ONNX Runtime GenAI, `audio.cpp`). Universal workflow/review discipline is governed by `eng-core`; local scratch lives in `.copilot-work/` (git-excluded).

## Architecture & Reference Map

- **Architecture & upstream findings**: [`docs/architecture-reference.md`](docs/architecture-reference.md) — positioning, Ollama/LLamaSharp evidence, prebuilt archive matrix, external reference map (`ollama/ollama`, `ggml-org/llama.cpp`, `ggml-org/ggml`, `Richasy/Sprout`), and full ADR index (`0001`–`0035`).
- **Source tree & placement rules**: [`docs/source-tree.md`](docs/source-tree.md)
- **Development, C# conventions & packaging**: [`docs/development.md`](docs/development.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`.editorconfig`](.editorconfig)
- **Direction & validation boundaries**: [`docs/roadmap.md`](docs/roadmap.md)
- **Architecture Decision Records**: [`docs/decisions/`](docs/decisions/) (English; claim `max + 1` on `main` at merge time — never pre-reserve ranges)
- **Pitfalls & gotchas archive (35 sections)**: [`docs/pitfalls-reference.md`](docs/pitfalls-reference.md) (indexed by [`.github/instructions/pitfalls.instructions.md`](.github/instructions/pitfalls.instructions.md))
- **Worktree & squash-PR runbook**: [`docs/workflow.md`](docs/workflow.md) (summary in [`.github/instructions/workflow.instructions.md`](.github/instructions/workflow.instructions.md))
- **Design & verification gates**: [`.github/instructions/design.instructions.md`](.github/instructions/design.instructions.md), [`.github/instructions/verification.instructions.md`](.github/instructions/verification.instructions.md)
- **Bilingual user docs site**: `website/` (Fumadocs, English + Simplified Chinese)

## Project & Backend Topology

- `src/Rodel.Inference.Abstractions` — Stable ABI contracts + internal `ProcessJob`; **BCL-only** (zero external dependencies).
- `src/Rodel.Inference.Payloads` — Release catalog & SHA-256 payload verification; **BCL-only** (not even `Abstractions`).
- `src/Rodel.Inference.Core` — CAS model store, scheduler, worker supervision, daemon discovery, fit planner; never references concrete backends.
- `src/Rodel.Inference.Runtime.{LlamaCpp,OnnxRuntimeGenAI,AudioCpp}` — Backend drivers (`Abstractions` + `Payloads` only; never `Core` or sibling runtimes).
- `src/Rodel.Inference` — Consumer NuGet facade (`Embedded`/`Client` `InferenceEngine` + `Microsoft.Extensions.AI` adapters); only library allowed to reference concrete backends.
- `src/Rodel.Inference.Server` (`rin`, NativeAOT console), `src/Rodel.Inference.Tray` (`rin-tray`, NativeAOT Win32 WinExe observer), `src/Rodel.Inference.Worker.Onnx` (`rin-onnx-worker`, NativeAOT stdio worker), `src/Rodel.Inference.Markdown` (non-packable Server helper).
- `tests/Rodel.Inference.Tests` — Headless MTP test suite (fake `IInferenceRuntime`, golden protocol snapshots; no model weights or GPU required).

## Standard Verification Gates

```powershell
# Restore, style, zero-warning build, headless tests, and dependency advisories
dotnet restore Rodel.Inference.slnx
pwsh ./build/check-style.ps1          # add -Fix to format
dotnet build Rodel.Inference.slnx     # must be 0 warnings / 0 errors
dotnet test Rodel.Inference.slnx      # MTP runner: NEVER pass --nologo
pwsh ./build/check-dependencies.ps1

# NativeAOT CLI smoke (NEVER pass -p:PublishAot=true on the command line)
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help

# Windows x64 full ONNX worker + 7-package local feed consumer gate (when changing packaging/runtime)
pwsh ./build/pack-onnx-worker.ps1

# Bilingual docs site gate (required whenever user-visible behavior changes)
Push-Location website; npm ci; npm audit --audit-level=low; npm run lint; npm run types:check; npm run build; npm run check:static; Pop-Location
```

- **Text-only fast path**: Contributor-doc edits (`docs/`, `AGENTS.md`, `.github/instructions/`) require diff review and `git diff --check`, not builds or tests.

## Hard Boundaries

1. **Process isolation red line**: Never load `libllama`, ONNX Runtime, `audio.cpp`, or any native inference library into the control plane. Workers run as isolated child processes enrolled in Windows Job Objects; unload means killing the process tree and awaiting exit.
2. **Layering & API stability**: Respect the project dependency graph above; group files by sub-feature with flat namespaces (`Rodel.Inference.Core`, not `Core.Store`); maintain `PublicAPI.Shipped.txt` / `PublicAPI.Unshipped.txt` on every packable project; never reference non-packable projects from packable ones.
3. **Protocol & security invariants**: Fixed wire surface is OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages (never Ollama native), rendered from canonical `InferenceEvent` and pinned by golden byte snapshots (streaming + incremental tool-call deltas + `stream_options.include_usage` + cancellation). Use `LoopbackHttp` (`UseProxy = false`) for local calls; refuse non-loopback bind without API key; validate Host/Origin; accept `data:` media URIs only; verify backend archives against release API SHA-256 digests before extraction.
4. **Evidence-first design & bilingual sync**: Before designing user-configurable/installable/troubleshooting features, audit `ollama/ollama` and `ggml-org/llama.cpp` issues sorted by reactions and cite them. Keep committed engineering artifacts in English; update `website/` in both English and Simplified Chinese in the same PR when user-visible behavior changes, with tests pinning documented behavior.
5. **Worktree & PR discipline**: Primary checkout ALWAYS stays on `main` (never `git switch -c` / `git checkout -b` there). Develop in `..\Rodel.Inference-<slug>` on branch `richasy/<slug>` from latest `origin/main`; squash-merge PRs only (never push directly to `main`), then remove the worktree and branch.
