# Rodel.Inference

Local AI inference SDK for .NET 10 built on `Microsoft.Extensions.AI`. One API attaches to a running `rin serve` daemon (Client mode) or hosts the control plane in your process (Embedded mode) — in both modes, native engines (`llama.cpp`, ONNX Runtime GenAI, `audio.cpp`) run in **isolated child worker processes**, never inside your application process.

> **Preview** · Targets `net10.0` (Windows x64 primary validation target; core libraries build cross-platform).

## Install

```bash
dotnet add package Rodel.Inference --prerelease
```

Pull models into the shared local store with `rin pull <model>` before referencing them by model ID, or pass an absolute `.gguf` file path directly in explicit `Embedded` mode.

## Quick start — Chat (`IChatClient`)

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();

IChatClient chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("Say hello."))
{
    Console.Write(update.Text);
}
```

### Existing local GGUF files (Embedded mode)

Bind caller-owned `.gguf` weights directly without copying them into the shared store:

```csharp
await using var engine = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Embedded,
});

// Single GGUF (or first shard of a split GGUF)
IChatClient chat = await engine.GetChatClientAsync(@"D:\Models\local-model.gguf");

// Vision GGUF with a separate mmproj projector and explicit context budget
IChatClient vision = await engine.GetChatClientFromFilesWithOptionsAsync(
    new ModelArtifacts(@"D:\Models\vision.gguf", @"D:\Models\mmproj.gguf"),
    new ModelLoadOptions { ContextLength = 16384 });
```

## Tool calling

`Rodel.Inference` references `Microsoft.Extensions.AI.Abstractions` rather than the full middleware package. Add `Microsoft.Extensions.AI` (`dotnet add package Microsoft.Extensions.AI`) to compose middleware such as `UseFunctionInvocation()`:

```csharp
IChatClient chat = (await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0"))
    .AsBuilder()
    .UseFunctionInvocation()
    .Build();

var options = new ChatOptions
{
    Tools = [AIFunctionFactory.Create(
        (string city) => $"Sunny in {city}.",
        "get_weather",
        "Looks up the weather for a city.")],
};

var response = await chat.GetResponseAsync("What is the weather in Paris?", options);
Console.WriteLine(response.Text);
```

## Embeddings (`IEmbeddingGenerator`)

```csharp
IEmbeddingGenerator<string, Embedding<float>> embeddings =
    await engine.GetEmbeddingGeneratorAsync("hf:ggml-org/embeddinggemma-300M-GGUF:Q8_0");

var vectors = await embeddings.GenerateAsync(["First passage", "Second passage"]);
```

## Speech synthesis (`ITextToSpeechClient`)

Supports Qwen3-TTS, IndexTTS 2.5, VoxCPM2 (48 kHz), and CosyVoice3 via isolated `audio.cpp` workers:

```csharp
#pragma warning disable MEAI001

ITextToSpeechClient speech =
    await engine.GetTextToSpeechClientAsync("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");

var response = await speech.GetAudioAsync(
    "Hello from Rodel.Inference.",
    new TextToSpeechOptions { VoiceId = "Vivian", Language = "English" });
```

## Dependency injection

Create and own `InferenceEngine` with `await using` around the host lifetime so embedded workers shut down cleanly when the app exits:

```csharp
var builder = WebApplication.CreateBuilder(args);

await using var engine = await InferenceEngine.CreateAsync();
var chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

builder.Services.AddSingleton(engine);
builder.Services
    .AddChatClient(chat)
    .UseFunctionInvocation()
    .UseLogging();

var app = builder.Build();
await app.RunAsync();
```

## Embedded vs. Client mode

By default, `InferenceEngine.CreateAsync()` selects the first endpoint source in precedence order (`Endpoint` → `RODEL_INFERENCE_ENDPOINT` → `daemon.json` → `http://127.0.0.1:11922`) and tries only that endpoint. Explicit endpoints (`Endpoint` or `RODEL_INFERENCE_ENDPOINT`) throw if unreachable; probed endpoints (`daemon.json` or the default port) fall back to `Embedded` when no `rin serve` service answers. Inspect or pin the mode explicitly:

```csharp
await using var engine = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Client,                  // or InferenceMode.Embedded
    Endpoint = new Uri("http://127.0.0.1:11922"), // optional explicit daemon URL
    ApiKey = Environment.GetEnvironmentVariable("RODEL_INFERENCE_API_KEY"),
});

Console.WriteLine($"{engine.Mode}: {engine.Resolution.Explanation}");
var availableModels = await engine.GetModelsAsync();
```

## Packages

Install **`Rodel.Inference`** for application development. Lower-layer packages are published for custom hosts and backend authors:

| Package | Role |
| --- | --- |
| `Rodel.Inference` | Primary .NET SDK facade (`InferenceEngine` + `Microsoft.Extensions.AI` adapters + bundled `win-x64` ONNX worker) |
| `Rodel.Inference.Abstractions` | Zero-dependency contracts (`IInferenceRuntime`, `IInferenceWorker`, `InferenceEvent`) |
| `Rodel.Inference.Core` | Content-addressed model store, fit planner, scheduler, daemon discovery |
| `Rodel.Inference.Payloads` | SHA-256 verified native backend payload acquisition |
| `Rodel.Inference.Runtime.LlamaCpp` | `llama.cpp` worker runtime |
| `Rodel.Inference.Runtime.OnnxRuntimeGenAI` | ONNX Runtime GenAI worker runtime |
| `Rodel.Inference.Runtime.AudioCpp` | `audio.cpp` speech synthesis runtime |

## Documentation

- [.NET SDK Guide](https://rin.richasy.net/docs/guide/dotnet/)
- [Website & Documentation](https://rin.richasy.net/)
- [GitHub Repository](https://github.com/Richasy/Rodel.Inference)
