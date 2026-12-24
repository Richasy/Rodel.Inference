<div align="center">
  <img src="https://rin.richasy.net/icon.png" width="88" height="88" alt="Rodel.Inference icon" />
  <h1>Rodel.Inference</h1>
  <p><strong>Local models. Native workers. One .NET API.</strong></p>
  <p>A Windows-first operating layer for local AI — from a standalone CLI and shared OpenAI/Anthropic daemon to an embeddable <code>Microsoft.Extensions.AI</code> SDK.</p>
  <p><strong>English</strong> · <a href="https://github.com/Richasy/Rodel.Inference/blob/main/README.zh-CN.md">简体中文</a></p>
  <p>
    <a href="https://github.com/Richasy/Rodel.Inference/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563eb?style=flat-square" alt="MIT license" /></a>
    <img src="https://img.shields.io/badge/.NET-10-512BD4?style=flat-square" alt=".NET 10" />
    <img src="https://img.shields.io/badge/publish-NativeAOT-0f766e?style=flat-square" alt="NativeAOT publishing" />
    <img src="https://img.shields.io/badge/target-Windows%20x64-0078D4?style=flat-square" alt="Windows x64 primary target" />
    <img src="https://img.shields.io/badge/status-preview-d97706?style=flat-square" alt="Preview" />
  </p>
  <p>
    <a href="https://rin.richasy.net/">Website</a> ·
    <a href="https://rin.richasy.net/docs/">Documentation</a> ·
    <a href="https://github.com/Richasy/Rodel.Inference/releases/latest">Releases</a> ·
    <a href="https://www.nuget.org/packages/Rodel.Inference">NuGet</a> ·
    <a href="https://github.com/Richasy/Rodel.Inference/issues">Issues</a>
  </p>
</div>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#cli">CLI</a> ·
  <a href="#http-server">HTTP server</a> ·
  <a href="#dotnet-sdk">.NET SDK</a> ·
  <a href="#windows-service">Windows service</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#documentation">Documentation</a>
</p>

---

**Rodel.Inference** is not another inference kernel — it is the **operating layer** above one.
Native engines (`llama.cpp`, ONNX Runtime GenAI, `audio.cpp`) run as **isolated child worker processes**,
while a disciplined C# control plane handles digest-verified model acquisition, hardware probing,
memory planning, worker scheduling, Windows Service hosting, and canonical wire protocols.

Run a model from the terminal with `rin`, share one resident GPU copy across local OpenAI and
Anthropic clients with `rin serve`, or drop `Rodel.Inference` into any .NET 10 application through
standard `Microsoft.Extensions.AI` interfaces.

> [!NOTE]
> **Preview software.** APIs and packaging may still evolve before `1.0`.
> **Windows x64** is the primary validation target. Core managed libraries build cross-platform,
> while Windows Service hosting, Job Object supervision, `rin-tray`, and the packaged ONNX
> generation worker target Windows.

<a id="get-started"></a>
## Get started

### Requirements

| Requirement | Details |
| --- | --- |
| **Operating system** | Windows 10 / 11 (**Windows x64** primary validation target) |
| **CLI runtime** | None — published `rin.exe` and `rin-tray.exe` are self-contained NativeAOT binaries |
| **.NET SDK (for NuGet consumers)** | [.NET 10](https://dotnet.microsoft.com/download/dotnet/10.0) (`net10.0`) |
| **Hardware** | CPU-only works out of the box; NVIDIA (CUDA / Vulkan) and AMD / Intel (Vulkan) GPUs are detected automatically; supported Windows NPUs are inspected via `rin probe` |
| **Storage & network** | Disk space for model weights and backend payloads (default `%LOCALAPPDATA%\Rodel.Inference`); internet access to Hugging Face or ModelScope for first downloads |

### Install

**Option 1 — Prebuilt CLI & tray (recommended for CLI / server users)**

Download the latest Windows x64 archive from
[GitHub Releases](https://github.com/Richasy/Rodel.Inference/releases/latest), extract `rin.exe`
(and optionally `rin-tray.exe` plus `LICENSE`, `NOTICE`, and `THIRD-PARTY-NOTICES.txt`) into a
folder on your `PATH`, then check your machine:

```powershell
rin --help
rin doctor
```

**Option 2 — .NET SDK via NuGet (for .NET 10 applications)**

```powershell
dotnet add package Rodel.Inference --prerelease
```

**Option 3 — Build from source**

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) pinned in
[`global.json`](https://github.com/Richasy/Rodel.Inference/blob/main/global.json), Git, and on Windows the Visual Studio **Desktop development with C++**
workload and a Windows SDK:

```powershell
git clone https://github.com/Richasy/Rodel.Inference.git
cd Rodel.Inference
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
```

The NativeAOT binary is written to `bin/Rodel.Inference.Server/Release/net10.0/win-x64/publish/rin.exe`.
For contributor tests, style checks, and local 7-package NuGet feed validation, see
[docs/development.md](https://github.com/Richasy/Rodel.Inference/blob/main/docs/development.md).

Continue with [Installation & requirements](https://rin.richasy.net/docs/guide/install/).

<a id="cli"></a>
## Terminal CLI (`rin`)

### Run your first model in one command

```powershell
rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
```

The first run probes your hardware, fetches and SHA-256-verifies a matching `llama.cpp` backend,
prints immutable provenance (repository, commit, license, base model) before transferring weights,
verifies every downloaded shard, shows the memory plan, starts an isolated worker, and opens an
interactive Markdown-rendered session.

For one-shot scripting (plain text when stdout is redirected):

```powershell
rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0 --prompt "Reply with exactly: PONG"
```

### Everyday CLI workflows

```powershell
# Inspect hardware, accelerators, registry latency, and installed backends
rin doctor

# Discover models, pull into the store, and estimate device memory fit
rin search qwen3
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin fit hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0

# Create a reusable profile (model + context/decoding options + system prompt)
rin profile new coder --model hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin run coder

# Synthesize speech to a WAV file via audio.cpp v0.9.9 (Qwen3-TTS / IndexTTS 2.5 / VoxCPM2 / CosyVoice3)
rin speak hf:audio-cpp/audio.cpp-gguf:voxcpm2-q8_0 "Hello from Rodel.Inference." --instructions "Calm, clear narrator" --output hello.wav

# Point future model or backend storage at new directories (does not move existing files)
rin config set --models-dir D:\AI\models
rin config set --runtimes-dir D:\AI\runtimes
```

> [!TIP]
> **Hugging Face slow or unreachable?** Rodel.Inference treats **Hugging Face (`hf:`)** and
> **ModelScope (`ms:`)** as peer registries. Pull directly from ModelScope with `ms:owner/repo:QUANT`,
> or configure a Hugging Face mirror via `HF_ENDPOINT` / `rin config set --hf-endpoint <url>`.
> System proxies are honored automatically for external downloads, while loopback daemon calls always
> bypass proxies. See [Proxies & mirrors](https://rin.richasy.net/docs/guide/network/).

<details>
<summary><strong>All 17 CLI commands &amp; rin-tray</strong></summary>

| Command | Purpose |
| --- | --- |
| `rin run` | Prepare a chat model or profile and start an interactive or single-prompt session (attaches to a running service unless `--local` / `--ctx` / `--gpu-layers` is passed). |
| `rin speak` | Pull an `audio.cpp` speech model if needed and synthesize a complete WAV file. |
| `rin pull` | Download and SHA-256-verify a model (including split GGUF shards or `--draft-file` draft heads). |
| `rin fit` | Predict device memory fit before loading. |
| `rin show` | Inspect stored model metadata, provenance, architecture, and license records. |
| `rin list` | List models stored on this machine. |
| `rin search` | Search the refreshable Hugging Face / ModelScope model index. |
| `rin index` | Refresh or inspect the cached model discovery index. |
| `rin rm` | Remove a stored model reference and reclaim unreferenced blobs. |
| `rin doctor` | Diagnose hardware, accelerators, registry latency, backend payloads, and Windows Service state. |
| `rin backend` | List, select, install, or reclaim `llama.cpp` backend builds and accelerator variants. |
| `rin probe` | Probe Windows NPUs and ONNX Runtime execution providers inside an isolated child process. |
| `rin config` | View or set persistent configuration (`--models-dir`, `--runtimes-dir`, `--home`, `--hf-endpoint`). |
| `rin profile` | Manage named Markdown profiles (`ls`, `show`, `new`). |
| `rin serve` | Run the HTTP inference daemon in the foreground. |
| `rin ps` | Show resident models, measured VRAM/RAM, context size, and keep-alive on the running daemon. |
| `rin service` | Install or uninstall the `RodelInference` Windows Service (Windows only, elevated). |
| `rin-tray` | Optional Windows notification-area observer (`rin-tray --status` prints observed state). |

Full syntax, environment variables, and exit codes: [CLI reference](https://rin.richasy.net/docs/reference/cli/).

</details>

<a id="http-server"></a>
## Shared local HTTP server (`rin serve`)

Pull the models you want to serve, then start the daemon:

```powershell
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin serve
```

By default `rin serve` binds `http://127.0.0.1:11922` and makes a best-effort write of its
reachable address to `%ProgramData%\Rodel.Inference\daemon.json` so `rin run`, `rin ps`, `rin-tray`,
and the .NET SDK can discover it automatically (set `RODEL_INFERENCE_ENDPOINT` explicitly when
running an unprivileged foreground daemon on a non-default `--port`).

### Endpoints

| Method & Path | Surface | What it does |
| --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat | Streaming SSE (`data: [DONE]`) and complete JSON; `reasoning_content`, tools, JSON schema, `data:` vision/audio URIs. |
| `POST /v1/responses` | OpenAI Responses | Streaming and complete JSON (stateless — refuses `previous_response_id` / `store: true`). |
| `POST /v1/messages` | Anthropic Messages | Streaming and complete JSON; `thinking` blocks, tool use, native Anthropic error envelopes. |
| `POST /v1/embeddings` | OpenAI Embeddings | `float` and `base64` batches in input order (refuses pre-tokenized integer arrays). |
| `POST /v1/audio/speech` | OpenAI Audio | Complete `audio/wav` synthesis via `audio.cpp`. |
| `POST /v1/rerank`, `POST /rerank` | Jina / TEI Rerank | Cross-encoder document scoring. |
| `GET /v1/models`, `GET /v1/models/{*id}` | OpenAI Models | Stored models and profiles (never triggers background downloads). |
| `POST /models/load`, `POST /models/unload` | Lifecycle | Warm a model ahead of time or immediately reap its worker to free VRAM. |
| `GET /ps`, `GET /health` | Control plane | Live residency & measured memory; daemon identity, accelerators, and protocol list. |

### Connect OpenAI or Anthropic clients

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11922/v1", api_key="unused")

stream = client.chat.completions.create(
    model="hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0",
    messages=[{"role": "user", "content": "Explain worker isolation in two sentences."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

```powershell
# Anthropic Messages example (works in both Windows PowerShell 5.1 and PowerShell 7+)
$body = @{
    model      = 'hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0'
    max_tokens = 128
    messages   = @(@{ role = 'user'; content = 'Reply with PONG.' })
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:11922/v1/messages `
    -Headers @{ 'anthropic-version' = '2023-06-01' } `
    -ContentType 'application/json' -Body $body

# Free GPU memory immediately when done
$unload = @{ model = 'hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:11922/models/unload `
    -ContentType 'application/json' -Body $unload
```

**Security boundaries:** Non-loopback bindings (`--host 0.0.0.0`) are refused unless `--api-key` is
configured (accepted via `Authorization: Bearer` or `x-api-key`). Loopback listeners enforce a
`localhost` / loopback `Host` header, reject cross-origin browser requests, and require
`application/json` on `POST` endpoints. There is no Ollama native (`/api/*`) surface.
See [The server](https://rin.richasy.net/docs/guide/server/) and
[HTTP API reference](https://rin.richasy.net/docs/reference/http-api/).

<a id="dotnet-sdk"></a>
## .NET SDK (`Rodel.Inference`)

`InferenceEngine` exposes standard `Microsoft.Extensions.AI` contracts (`IChatClient`,
`IEmbeddingGenerator`, `ITextToSpeechClient`) through a single dual-mode API:

| Situation | Selected mode | What happens |
| --- | --- | --- |
| `rin serve` or Windows Service is running | **Client** | Attaches over HTTP (discovered via `daemon.json` or `127.0.0.1:11922`); multiple apps share one GPU copy. |
| No service is running | **Embedded** | Hosts the C# scheduler in your process; native inference **still runs in isolated child workers**. |
| Explicit `Endpoint` / `RODEL_INFERENCE_ENDPOINT` | **Client (strict)** | Must answer `/health` handshake; throws rather than silently falling back to `Embedded`. |

`CreateAsync` never secretly spawns a background daemon, and `engine.Resolution.Explanation` always
tells you which mode was selected and why.

### Streaming chat (facade package only)

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();
Console.WriteLine($"{engine.Mode}: {engine.Resolution.Explanation}");

using var chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("Explain local worker isolation."))
{
    Console.Write(update.Text);
}
```

### Tools & reasoning middleware

`Rodel.Inference` depends only on `Microsoft.Extensions.AI.Abstractions`. Add
`Microsoft.Extensions.AI` (`dotnet add package Microsoft.Extensions.AI`) to compose middleware such
as `AsBuilder().UseFunctionInvocation()`:

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();
using IChatClient chat = (await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0"))
    .AsBuilder()
    .UseFunctionInvocation()
    .Build();

var options = new ChatOptions
{
    Tools = [AIFunctionFactory.Create(
        (string city) => $"It is sunny in {city}.",
        "get_weather",
        "Looks up weather for a city.")],
    Reasoning = new ReasoningOptions { Effort = ReasoningEffort.Medium },
};

await foreach (var update in chat.GetStreamingResponseAsync("What is the weather in Tokyo?", options))
{
    Console.Write(update.Text);
}
```

### Caller-owned local GGUF files, embeddings, speech & DI

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

// Explicit Embedded mode: bind caller-owned GGUF files + optional projector & context budget
await using var embedded = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Embedded,
});
using var localChat = await embedded.GetChatClientFromFilesWithOptionsAsync(
    new ModelArtifacts(@"D:\Models\my-model.gguf", @"D:\Models\mmproj.gguf"),
    new ModelLoadOptions { ContextLength = 16384 });

// Embeddings & speech work in both Client and Embedded modes
await using var engine = await InferenceEngine.CreateAsync();
var embeddings = await engine.GetEmbeddingGeneratorAsync("hf:ggml-org/embeddinggemma-300M-GGUF:Q8_0");
var vectors = await embeddings.GenerateAsync(["first text", "second text"]);

// Speech synthesis (Microsoft.Extensions.AI experimental contract MEAI001)
#pragma warning disable MEAI001
var speech = await engine.GetTextToSpeechClientAsync("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
var wav = await speech.GetAudioAsync("Hello.", new TextToSpeechOptions { VoiceId = "Vivian", Language = "English" });
#pragma warning restore MEAI001
```

In ASP.NET Core / Generic Host apps, keep `await using var engine = await InferenceEngine.CreateAsync();`
around `await app.RunAsync();` — registering a caller-created instance with `AddSingleton(engine)`
does not make the DI container dispose it. Full guide:
[The .NET package](https://rin.richasy.net/docs/guide/dotnet/).

<details>
<summary><strong>NuGet package topology (7 packages)</strong></summary>

| Package | Role |
| --- | --- |
| `Rodel.Inference` | Consumer facade (`InferenceEngine`, `Embedded`/`Client` sessions, `Microsoft.Extensions.AI` adapters; bundles `runtimes/win-x64/native/rin-onnx-worker.exe`). |
| `Rodel.Inference.Abstractions` | BCL-only contracts (`IInferenceRuntime`, `IInferenceWorker`, `InferenceEvent`, `ModelLoadOptions`). |
| `Rodel.Inference.Payloads` | BCL-only release catalog and SHA-256 backend payload verification. |
| `Rodel.Inference.Core` | CAS model store, fit planner, scheduler, worker supervision, and daemon discovery. |
| `Rodel.Inference.Runtime.LlamaCpp` | `llama.cpp` driver for GGUF chat, vision, embeddings, and reranking. |
| `Rodel.Inference.Runtime.OnnxRuntimeGenAI` | ONNX Runtime GenAI driver + Windows NPU probe. |
| `Rodel.Inference.Runtime.AudioCpp` | `audio.cpp v0.9.9` driver (CUDA, Vulkan, CPU) for Qwen3-TTS, IndexTTS 2.5, VoxCPM2, and CosyVoice3 speech synthesis. |

</details>

<a id="windows-service"></a>
## Windows Service & notification-area tray

Place `rin.exe` in a **machine-wide directory** (such as `C:\Program Files\Rodel.Inference` — not
inside `%USERPROFILE%`, which `LocalService` cannot read), then install the native Windows Service
so every terminal session and .NET application shares one resident GPU copy from boot:

```powershell
# Run from an elevated terminal
rin service install
Start-Service RodelInference
```

- Runs under least-privilege `NT AUTHORITY\LocalService` (measured full CUDA GPU access in Session 0).
- Grants read-only access to the model store, write access only to runtimes and `%ProgramData%\Rodel.Inference`.
- After changing storage directories with `rin config set`, stop and uninstall before reinstalling
  (`Stop-Service RodelInference; rin service uninstall; rin service install; Start-Service RodelInference`).
- Pair with optional **`rin-tray`** (`rin-tray.exe`) to see live daemon state and loaded VRAM from
  the notification area. `rin-tray` strictly observes and controls SCM — **exiting the tray never
  stops the daemon**.

See [Running as a service](https://rin.richasy.net/docs/guide/service/) and
[The tray icon](https://rin.richasy.net/docs/guide/tray/).

<a id="capabilities"></a>
## Capabilities & boundaries

| Capability | What is implemented |
| --- | --- |
| **Text & multimodal generation** | GGUF via `llama.cpp` (streaming, reasoning, function calling, JSON schema, `data:` images/audio); supported ONNX models via ONNX Runtime GenAI (`win-x64` worker). |
| **Embeddings & reranking** | Dedicated worker purposes (`--embeddings`, `--reranking`) with OpenAI `/v1/embeddings`, Jina/TEI `/v1/rerank` & `/rerank`, and `IEmbeddingGenerator`. |
| **Speech synthesis** | `audio.cpp v0.9.9` workers (CUDA, Vulkan, CPU) for official Qwen3-TTS Safetensors, provenance-pinned IndexTTS 2.5, and standalone Apache-2.0 GGUF packages for VoxCPM2 (48 kHz) and CosyVoice3 (`rin speak`, `/v1/audio/speech`, `ITextToSpeechClient`). |
| **Protocols** | OpenAI Chat Completions, OpenAI Responses (stateless), and Anthropic Messages rendered from canonical `InferenceEvent` streams (pinned by golden byte tests), plus dedicated OpenAI Embeddings, OpenAI Audio Speech, and Jina/TEI Rerank contracts. |
| **Model store & provenance** | Hugging Face & ModelScope peers, disk-space pre-checks, resumable downloads, split GGUF shards, content-addressed SHA-256 blobs, and license/provenance manifests. |
| **Memory & scheduling** | Pre-load fit prediction, post-load measured memory reconciliation, warm worker reuse, keep-alive, explicit unload, OOM downgrade retry, and capped crash-loop backoff. |
| **Advanced decoding (opt-in)** | FP8 KV cache, n-gram drafting, explicit draft models (`--draft-file`), MTP, and MoE expert caching on compatible `llama.cpp` profiles. |
| **Windows integration** | Native Windows Service (`LocalService`), Job Object process-tree cleanup, ETW & rolling file logs, corporate proxies / private CAs, and `rin-tray`. |

**Important boundaries:**
- Advanced decoding is opt-in; some trained draft/head pairs have contract coverage without
  performance benchmarks, and advanced memory estimates report lower bounds rather than fit verdicts
  ([Decoding guide](https://rin.richasy.net/docs/guide/decoding/)).
- `rin probe` reports installed Windows NPUs and ONNX execution providers honestly; NPU probing is
  not a guarantee that every model runs on an NPU ([NPU guide](https://rin.richasy.net/docs/guide/npu/)).
- Process isolation manages crash containment and lifetime, not security sandboxing; run only models
  and backends you trust ([Security boundaries](https://rin.richasy.net/docs/reference/about/)).

<a id="architecture"></a>
## Architecture

```mermaid
flowchart LR
    Apps[".NET applications"] --> SDK["InferenceEngine"]
    Clients["CLI / HTTP clients"] --> Service["rin serve / Windows Service"]
    SDK -- "Client (auto / explicit)" --> Service
    SDK -- "Embedded" --> Embedded["In-process C# control plane"]
    Service --> Workers["Isolated native workers (Job Object)"]
    Embedded --> Workers
    Workers --> Engines["llama.cpp · ONNX GenAI · audio.cpp"]
```

- **Storage & precedence:** Models and backend payloads default to `%LOCALAPPDATA%\Rodel.Inference`
  and can be pointed to separate directories via `rin config set` (which updates configured paths
  without migrating existing files on disk). Precedence is strictly
  **CLI flags > environment variables > `config.json` > defaults**
  ([Storage](https://rin.richasy.net/docs/guide/storage/)).
- **Process isolation red line:** Native inference libraries are never loaded into `rin`, the
  Windows Service, or a host `.NET` application; unloading terminates the entire worker process tree
  and awaits exit.

<a id="documentation"></a>
## Find the right guide

The bilingual documentation site is hosted at **[rin.richasy.net](https://rin.richasy.net/)**
(English and Simplified Chinese, static offline search via `Ctrl+K`, plus `/llms.txt`).

| I want to… | Start here |
| --- | --- |
| Install `rin`, `rin-tray`, or the `.NET` package | [Installation & requirements](https://rin.richasy.net/docs/guide/install/) · [Quickstart](https://rin.richasy.net/docs/guide/quickstart/) |
| Understand `hf:` / `ms:` references or move storage | [Model references](https://rin.richasy.net/docs/guide/model-references/) · [Storage](https://rin.richasy.net/docs/guide/storage/) |
| Configure mirrors, corporate proxies, or profiles | [Proxies & mirrors](https://rin.richasy.net/docs/guide/network/) · [Profiles](https://rin.richasy.net/docs/guide/profiles/) |
| Connect OpenAI, Responses, or Anthropic clients | [The server](https://rin.richasy.net/docs/guide/server/) · [HTTP API reference](https://rin.richasy.net/docs/reference/http-api/) · [Anthropic](https://rin.richasy.net/docs/guide/anthropic/) · [Responses](https://rin.richasy.net/docs/guide/responses/) |
| Use vision, audio input, reranking, or TTS | [Images & audio](https://rin.richasy.net/docs/guide/vision/) · [Reranking](https://rin.richasy.net/docs/guide/rerank/) · [Speech synthesis](https://rin.richasy.net/docs/guide/speech/) |
| Embed local AI in a `.NET 10` application | [The .NET package](https://rin.richasy.net/docs/guide/dotnet/) |
| Inspect backends, VRAM planning, scheduling, or decoding | [Backends](https://rin.richasy.net/docs/guide/backend/) · [Memory & fit](https://rin.richasy.net/docs/guide/memory/) · [Scheduling](https://rin.richasy.net/docs/guide/scheduling/) · [Decoding](https://rin.richasy.net/docs/guide/decoding/) |
| Run ONNX models or probe Windows NPUs | [ONNX models](https://rin.richasy.net/docs/guide/onnx/) · [NPU](https://rin.richasy.net/docs/guide/npu/) |
| Host as a Windows Service or use the tray | [Windows Service](https://rin.richasy.net/docs/guide/service/) · [The tray icon](https://rin.richasy.net/docs/guide/tray/) |
| Look up CLI commands, logs, or troubleshoot | [CLI reference](https://rin.richasy.net/docs/reference/cli/) · [Logs](https://rin.richasy.net/docs/guide/logs/) · [FAQ](https://rin.richasy.net/docs/reference/faq/) |

<details>
<summary><strong>Contributor &amp; engineering documentation (in this repository)</strong></summary>

- [Development guide](https://github.com/Richasy/Rodel.Inference/blob/main/docs/development.md) — SDK prerequisites, formatting, zero-warning build, MTP tests, NativeAOT publish, and 7-package NuGet feed validation.
- [Architecture reference](https://github.com/Richasy/Rodel.Inference/blob/main/docs/architecture-reference.md) — positioning, upstream Ollama / `llama.cpp` evidence, and full ADR index.
- [Source tree](https://github.com/Richasy/Rodel.Inference/blob/main/docs/source-tree.md) — project dependency graph and file placement rules.
- [Architecture decisions](https://github.com/Richasy/Rodel.Inference/tree/main/docs/decisions) — ADR `0001`–`0035`.
- [Pitfalls archive](https://github.com/Richasy/Rodel.Inference/blob/main/docs/pitfalls-reference.md) — reproducible gotchas and upstream issue citations.
- [Roadmap & boundaries](https://github.com/Richasy/Rodel.Inference/blob/main/docs/roadmap.md) — implemented foundation and validation boundaries.
- [Website guide](https://github.com/Richasy/Rodel.Inference/blob/main/website/README.md) · [Static Nginx deployment](https://github.com/Richasy/Rodel.Inference/blob/main/website/deploy/README.md) — local docs development, static link verification, and packaging.

</details>

## Troubleshooting, contributing & security

- **Before filing an issue:** run `rin doctor` (and `rin probe --json` for ONNX/NPU questions), check
  the [FAQ](https://rin.richasy.net/docs/reference/faq/) and [Logs guide](https://rin.richasy.net/docs/guide/logs/),
  and **strip API keys, tokens, personal paths, or private prompts** before posting on
  [GitHub Issues](https://github.com/Richasy/Rodel.Inference/issues).
- **Security vulnerabilities:** report privately via
  [GitHub Security Advisories](https://github.com/Richasy/Rodel.Inference/security/advisories/new)
  per [SECURITY.md](https://github.com/Richasy/Rodel.Inference/blob/main/SECURITY.md).
- **Contributing:** focused PRs with regression coverage and matching English + Simplified Chinese
  docs are welcome. Start with [CONTRIBUTING.md](https://github.com/Richasy/Rodel.Inference/blob/main/CONTRIBUTING.md).

## License & acknowledgments

Project-authored code and documentation are licensed under the [MIT License](https://github.com/Richasy/Rodel.Inference/blob/main/LICENSE).
Third-party software retains its own terms; see [NOTICE](https://github.com/Richasy/Rodel.Inference/blob/main/NOTICE) and
[THIRD-PARTY-NOTICES.txt](https://github.com/Richasy/Rodel.Inference/blob/main/THIRD-PARTY-NOTICES.txt). Model weights, tokenizer files, reference
voices, and model usage terms are separate from this repository's license.

Built with [.NET](https://dot.net/),
[Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai/),
[llama.cpp](https://github.com/ggml-org/llama.cpp),
[ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai),
[audio.cpp](https://github.com/0xShug0/audio.cpp),
[Spectre.Console](https://github.com/spectreconsole/spectre.console), and
[Fumadocs](https://fumadocs.dev/).
