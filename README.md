<div align="center">
  <h1>Rodel.Inference</h1>
  <p><strong>Local models. Native workers. One .NET API.</strong></p>
  <p>A Windows-first operating layer for local AI — from an embedded library to a shared inference service.</p>
  <p><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563eb?style=flat-square" alt="MIT license" /></a>
    <img src="https://img.shields.io/badge/.NET-10-512BD4?style=flat-square" alt=".NET 10" />
    <img src="https://img.shields.io/badge/publish-NativeAOT-0f766e?style=flat-square" alt="NativeAOT publishing" />
    <img src="https://img.shields.io/badge/status-preview-d97706?style=flat-square" alt="Preview" />
  </p>
  <p>
    <a href="#get-started">Get started</a> ·
    <a href="#the-net-api">.NET API</a> ·
    <a href="#capabilities">Capabilities</a> ·
    <a href="#documentation">Documentation</a> ·
    <a href="CONTRIBUTING.md">Contribute</a>
  </p>
</div>

---

Rodel.Inference manages the work around local inference: acquiring verified model files, choosing a backend,
scheduling workers, tracking memory and translating streaming protocols. The C# control plane supervises
**separate native worker processes**, keeping inference faults outside the application that hosts it.

Use it in a desktop app through `Microsoft.Extensions.AI`, run a conversation from the terminal,
or let several applications share one resident service.

> [!NOTE]
> **Preview software.** Build from source with the instructions below. APIs and packaging may change.
> Backend availability depends on the operating system, hardware and model; the main validation target is Windows x64.

## Capabilities

| Capability | What is available |
| --- | --- |
| **Generation** | GGUF through llama.cpp; supported ONNX models through ONNX Runtime GenAI. Streaming, reasoning, tools and multimodal input depend on the model and backend. |
| **Embeddings & reranking** | Dedicated worker purposes and the corresponding HTTP and .NET surfaces. |
| **Speech synthesis** | audio.cpp workers for Qwen3-TTS and a provenance-pinned IndexTTS 2.5 conversion. Model-specific licenses and voice requirements apply. |
| **Protocols** | OpenAI Chat Completions, Responses, Embeddings and Audio Speech; Anthropic Messages; documented reranking routes. |
| **Model storage** | Hugging Face and ModelScope sources, digest-verified downloads, resumable transfers, content-addressed blobs and provenance records. |
| **Worker lifecycle** | Reuse, keep-alive, unload, crash backoff, memory planning and measured allocations. |
| **Windows integration** | Windows Service hosting, process-tree supervision and an optional notification-area application. |
| **Decoding options** | FP8 KV, ngram drafting, explicit draft models, MTP and MoE expert caching on compatible llama.cpp configurations. |

Advanced decoding remains opt-in. Several draft algorithms have contract coverage without benchmarks for
trained target/head pairs; advanced memory plans are incomplete lower bounds. See the
[decoding guide](website/content/docs/guide/decoding.mdx) for the exact validation boundaries.

## Get started

### Build the CLI

Requirements: the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0), Git, and
[NativeAOT build prerequisites](https://learn.microsoft.com/dotnet/core/deploying/native-aot/).
On Windows, install the Visual Studio C++ desktop build tools and a Windows SDK.

```powershell
git clone https://github.com/Richasy/Rodel.Inference.git
cd Rodel.Inference
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
```

The executable is `bin/Rodel.Inference.Server/Release/net10.0/win-x64/publish/rin.exe`.
A published NativeAOT CLI does not require the .NET runtime on the destination machine.

### Run a model

```powershell
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0 --ctx 2048
```

The first run acquires a matching backend and model files, verifies their digests, prints the load plan
and starts a worker. Network access and sufficient disk, RAM and device memory are required.
Use qualified references such as `hf:owner/repository:QUANT`; search results are discovery aids.

After adding the publish directory to your `PATH`:

```powershell
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin serve
```

The service listens on `http://127.0.0.1:11922` by default. Point an OpenAI-compatible client at
`http://127.0.0.1:11922/v1`, using the stored model reference or a profile name.
The service runs models already in its store; use `rin pull` to acquire them first.

## The .NET API

From the repository root, create an external consumer referencing the source project:

```powershell
dotnet new console --name InferenceDemo --output ../InferenceDemo --framework net10.0
dotnet add ../InferenceDemo/InferenceDemo.csproj reference src/Rodel.Inference/Rodel.Inference.csproj
```

After pulling the example model above, use the standard `IChatClient` interface:

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();
using var chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("Explain what a local inference worker does."))
{
    Console.Write(update.Text);
}
```

With no explicit mode, the SDK probes for a compatible service and otherwise hosts an Embedded control
plane. An explicitly configured endpoint must respond. Embedded inference still runs in child processes;
Client mode shares the service's workers. `engine.Resolution` reports the selected mode and reason.

An explicitly Embedded engine can also use caller-owned absolute GGUF paths, with optional projectors
and load options. See the [.NET guide](website/content/docs/guide/dotnet.mdx).
For NuGet distribution, [build the complete package set](docs/development.md#package-and-publish-validation),
including the standalone ONNX worker when needed.

## How it fits together

```mermaid
flowchart LR
    Apps[".NET applications"] --> SDK["InferenceEngine"]
    Clients["CLI / HTTP clients"] --> Service["rin service"]
    SDK -- Client --> Service
    SDK -- Embedded --> Embedded["In-process control plane"]
    Service --> Workers["Isolated native workers"]
    Embedded --> Workers
    Workers --> Engines["llama.cpp · ONNX GenAI · audio.cpp"]
```

Model storage and runtime payloads default to `%LOCALAPPDATA%\Rodel.Inference`.
They can be moved independently with `rin config set`. Command-line values take precedence over
environment variables, then configuration, then defaults. See [storage](website/content/docs/guide/storage.mdx).

Windows service and tray functionality is Windows-only. The packaged ONNX generation worker currently
targets Windows x64; a portable managed build does not establish native-backend support on every platform.

## Documentation

| Read | For |
| --- | --- |
| [User guide](website/content/docs/index.mdx) · [中文指南](website/content/docs/index.zh.mdx) | CLI, profiles, storage, service hosting, protocols and backend behavior. |
| [Development](docs/development.md) | Prerequisites, style checks, tests, NativeAOT and package verification. |
| [Architecture decisions](docs/decisions/) | The reasons behind storage, scheduling, isolation and protocol boundaries. |
| [Source map](docs/source-tree.md) | Project ownership and where a change belongs. |
| [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) | Review workflow and responsible vulnerability reporting. |

To run the bilingual documentation site: `cd website`, `npm ci`, then `npm run dev`.
The site is English-first and includes Simplified Chinese pages.

## Contributing

Small, focused contributions are welcome. Describe the user-visible behavior, include meaningful regression
coverage when needed, and update both documentation languages. The repository checks formatting,
analyzers, public API declarations, tests, documentation builds and NativeAOT publishing.
Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License & acknowledgments

Project-authored code and documentation are licensed under the [MIT License](LICENSE).
Third-party software retains its own terms; see [NOTICE](NOTICE) and
[THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt). Model weights, tokenizer data, reference voices,
trademarks and model usage terms are separate.

Built with [.NET](https://dot.net/), [Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai/),
[llama.cpp](https://github.com/ggml-org/llama.cpp), [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai),
[audio.cpp](https://github.com/0xShug0/audio.cpp), [Spectre.Console](https://github.com/spectreconsole/spectre.console)
and [Fumadocs](https://fumadocs.dev/).
