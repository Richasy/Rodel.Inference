# Rodel.Inference

A local model inference stack for .NET: a resident service with a CLI, and a NuGet core package
other applications embed.

> **Status: foundation.** The contracts, build infrastructure and quality gates are in place. The
> scheduler, model store and protocol adapters are not implemented yet.

## What this is

A **control plane in C# that supervises native inference workers**, rather than a binding that
loads an inference kernel into its own process.

That distinction is the project. Ollama built its own in-process engine and then removed it, moving
inference to an upstream `llama-server` subprocess; this project starts where that migration ended.
See [ADR 0001 D2](docs/decisions/0001-foundation.md).

## What this is not

Not another Ollama clone. Upstream `llama-server` now ships a router mode with multi-model
management, autoload and eviction, Hugging Face downloads, idle sleeping and both OpenAI- and
Anthropic-compatible endpoints. Re-implementing that in C# would add nothing.

The gap this fills is a **reliable local-model operating layer for .NET**:

- **Windows as a first-class deployment target** — Service hosting, Job Object process-tree
  cleanup, Event Log and ETW, ARM64, enterprise proxies and private CAs, signed backend packs.
- **Worker isolation and crash recovery** — a native fault kills one worker, not the service.
- **A second backend for NPUs** via ONNX Runtime, where llama.cpp is largely absent on Windows,
  scheduled through the same abstraction as GGUF models.
- **Native speech synthesis through audio.cpp** — Qwen3-TTS and a provenance-pinned IndexTTS 2.5
  GGUF run in isolated CPU/CUDA workers and surface as OpenAI Audio Speech plus
  Microsoft.Extensions.AI.
- **Defensible model provenance** — immutable digests, upstream commits, licence and acceptance
  records.
- **Embedded *and* client modes from one API** — a desktop application can host the engine
  in-process with no external dependency, or attach to the shared resident service. Ollama's
  architecture cannot offer the former.

Synthesize and play speech with one command; a private worker pulls the model on first use:

```powershell
rin speak hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice `
  "Hello from Rodel Inference." --voice Vivian --play
```

IndexTTS 2.5 uses a reference voice and records explicit acceptance of its model license:

```powershell
rin speak hf:Richasy/IndexTTS-2.5-GGUF "A calm and welcoming voice." `
  --language en --voice-ref voice.wav --accept-license --play
```

## Layout

| Project | Role |
|---|---|
| `src/Rodel.Inference.Abstractions` | The stable ABI floor: runtime, worker, model and canonical event-stream contracts. **No dependency outside the BCL.** |
| `src/Rodel.Inference.Core` | Orchestration: content-addressed model store, memory-aware scheduler, worker supervision. |
| `src/Rodel.Inference.Runtime.AudioCpp` | The speech backend: supervises verified `audiocpp_server` payloads and serves Qwen3-TTS. |
| `src/Rodel.Inference.Runtime.LlamaCpp` | The llama.cpp backend: supervises upstream `llama-server`, resolves per-RID native payloads. |
| `src/Rodel.Inference.Runtime.OnnxRuntimeGenAI` | The ONNX Runtime GenAI backend and its isolated generation worker. |
| `src/Rodel.Inference.Server` | ASP.NET Core control plane and CLI in one NativeAOT executable (`rin`). |
| `tests/Rodel.Inference.Tests` | Headless test suite. |
| `website/` | The user-facing documentation site — fumadocs, English and Chinese. |

Each project's role and the rule for where a new file goes are in
[`docs/source-tree.md`](docs/source-tree.md).

## Storage

Models and llama.cpp payloads default to `%LOCALAPPDATA%\Rodel.Inference` — local application data
rather than the roaming profile, because these are caches measured in gigabytes.

```
models\blobs\sha256-…      weights, content-addressed
models\manifests\hf\…      names, pointing at digests
models\partial\            unverified downloads, resumable
runtimes\llama\b10107-…    the llama.cpp payload
runtimes\audio.cpp\…       verified audio.cpp CPU/CUDA payloads
```

Both locations are configurable and resolve independently, since models are cold data that belong on
a large disk while payloads are read on every launch.

Precedence is a single ordering — the more immediate the source, the higher the priority:

| # | Source | Example |
|---|---|---|
| 1 | Command line | `rin run --models-dir D:\ai\models …` |
| 2 | Environment | `RODEL_INFERENCE_MODELS`, `RODEL_INFERENCE_RUNTIMES` |
| 3 | Config file | `rin config set --models-dir D:\ai\models` |
| 4 | Default | `%LOCALAPPDATA%\Rodel.Inference` |

Each path resolves on its own, so a config file that sets only `runtimesPath` leaves the models path
free to follow an environment variable.

To place both under one root, expand it once when saving rather than carrying a general setting
around at run time:

```powershell
rin config set --home D:\ai
```

`rin config` prints the effective paths **and which source decided each one**, and flags a directory
that cannot be written to or a path likely to break the native worker.

## Building

```powershell
dotnet build Rodel.Inference.slnx
dotnet test Rodel.Inference.slnx
dotnet format Rodel.Inference.slnx --verify-no-changes
```

All three must be clean before a commit. The build treats warnings as errors and enforces code
style, so "it builds" already means "it is formatted and analyzer-clean".

> Do not pass `--nologo` to `dotnet test`: the .NET 10 SDK forwards it to the test application,
> which reports zero tests. See [pitfalls](.github/instructions/pitfalls.instructions.md).

AOT publish, which is part of the gate for the executable:

```powershell
dotnet publish src\Rodel.Inference.Server\Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help
```

## Contributing

Every change ships as a **squash-merged pull request** from its own **git worktree**; the main
checkout stays on `main` and is never pushed to directly. The full loop — worktree creation,
branch naming, PR conventions and post-merge cleanup — is in
[`.github/instructions/workflow.instructions.md`](.github/instructions/workflow.instructions.md).

## Documentation

- [`docs/roadmap.md`](docs/roadmap.md) — what gets built, in what order, and what using it feels like.
- [`docs/decisions/`](docs/decisions/) — architecture decision records; start with
  [ADR 0001](docs/decisions/0001-foundation.md) and
  [ADR 0002](docs/decisions/0002-model-knowledge.md).
- [`docs/source-tree.md`](docs/source-tree.md) — where a new file belongs.
- [`docs/investigation/`](docs/investigation/) — the research this design rests on.
- [`AGENTS.md`](AGENTS.md) — session briefing for AI agents working in this repository.
- [`.github/instructions/`](.github/instructions/) — workflow, verification gate, design discipline
  and pitfalls.
- [`.github/skills/`](.github/skills/) — the opening and closing checklist for a feature, and how to
  write the hand-off prompt that starts one in a fresh session.

User-facing documentation lives in [`website/`](website/) — a bilingual (English and Chinese)
fumadocs site. Run it with `cd website && npm run dev`. Anything that changes what a user sees must
update it, in both languages, in the same pull request.

## Licence

MIT. Note that this covers the code only: model weights, model trademarks and upstream models'
acceptable-use terms are separate and are not granted by it.
