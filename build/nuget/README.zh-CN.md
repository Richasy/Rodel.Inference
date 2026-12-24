# Rodel.Inference

面向 .NET 10 的本地 AI 推理 SDK，基于标准 `Microsoft.Extensions.AI` 接口。同一套 API 可自动附着到正在运行的 `rin serve` 守护进程（Client 模式），或在当前进程内托管控制面（Embedded 模式）—— 无论哪种模式，原生推理引擎（`llama.cpp`、ONNX Runtime GenAI、`audio.cpp`）始终运行在**隔离的子进程 Worker** 中，绝不加载进宿主应用进程。

> **预览版** · 目标框架 `net10.0`（Windows x64 为主要验证目标，核心托管库支持跨平台编译）。

## 安装

```bash
dotnet add package Rodel.Inference --prerelease
```

使用模型引用前请先通过 `rin pull <model>` 将模型拉入本地共享仓库；或在显式 `Embedded` 模式下直接传入本地 `.gguf` 文件绝对路径。

## 快速开始 — 对话（`IChatClient`）

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();

IChatClient chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("你好，请介绍一下自己。"))
{
    Console.Write(update.Text);
}
```

### 直接绑定本地 GGUF 文件（Embedded 模式）

无需复制到共享仓库，直接加载调用方持有的 `.gguf` 权重文件：

```csharp
await using var engine = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Embedded,
});

// 单个 GGUF（或分片 GGUF 的首个分片）
IChatClient chat = await engine.GetChatClientAsync(@"D:\Models\local-model.gguf");

// 多模态 GGUF + 独立 mmproj 投影器，并指定上下文预算
IChatClient vision = await engine.GetChatClientFromFilesWithOptionsAsync(
    new ModelArtifacts(@"D:\Models\vision.gguf", @"D:\Models\mmproj.gguf"),
    new ModelLoadOptions { ContextLength = 16384 });
```

## 工具调用（Function Calling）

在 `Microsoft.Extensions.AI` 家族中，`Rodel.Inference` 仅直接引用 `Microsoft.Extensions.AI.Abstractions` 契约包。如需使用 `UseFunctionInvocation()` 等中间件，请额外安装 `Microsoft.Extensions.AI`（`dotnet add package Microsoft.Extensions.AI`）：

```csharp
IChatClient chat = (await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0"))
    .AsBuilder()
    .UseFunctionInvocation()
    .Build();

var options = new ChatOptions
{
    Tools = [AIFunctionFactory.Create(
        (string city) => $"{city} 今天晴朗。",
        "get_weather",
        "查询指定城市的天气。")],
};

var response = await chat.GetResponseAsync("巴黎现在天气怎么样？", options);
Console.WriteLine(response.Text);
```

## 向量嵌入（`IEmbeddingGenerator`）

```csharp
IEmbeddingGenerator<string, Embedding<float>> embeddings =
    await engine.GetEmbeddingGeneratorAsync("hf:ggml-org/embeddinggemma-300M-GGUF:Q8_0");

var vectors = await embeddings.GenerateAsync(["第一段文本", "第二段文本"]);
```

## 语音合成（`ITextToSpeechClient`）

通过隔离的 `audio.cpp` Worker 支持 Qwen3-TTS、IndexTTS 2.5、VoxCPM2（48 kHz）与 CosyVoice3：

```csharp
#pragma warning disable MEAI001

ITextToSpeechClient speech =
    await engine.GetTextToSpeechClientAsync("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");

var response = await speech.GetAudioAsync(
    "你好，欢迎使用 Rodel.Inference。",
    new TextToSpeechOptions { VoiceId = "Vivian", Language = "Chinese" });
```

## 依赖注入（DI）

请在宿主生命周期外层使用 `await using` 持有 `InferenceEngine`，确保应用退出时 Embedded 模式的 Worker 进程被干净回收：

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

## Embedded 与 Client 模式

默认情况下，`InferenceEngine.CreateAsync()` 按优先级选中首个命中的端点来源（`Endpoint` → `RODEL_INFERENCE_ENDPOINT` → `daemon.json` → `http://127.0.0.1:11922`）并仅尝试该端点：显式指定的端点（`Endpoint` 或 `RODEL_INFERENCE_ENDPOINT`）不可达时会直接抛出异常；探测得到的端点（`daemon.json` 或默认端口）在无 `rin serve` 服务响应时回退到 `Embedded` 模式。也可以显式固定模式或端点：

```csharp
await using var engine = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Client,                  // 或 InferenceMode.Embedded
    Endpoint = new Uri("http://127.0.0.1:11922"), // 可选：显式指定服务地址
    ApiKey = Environment.GetEnvironmentVariable("RODEL_INFERENCE_API_KEY"),
});

Console.WriteLine($"{engine.Mode}: {engine.Resolution.Explanation}");
var availableModels = await engine.GetModelsAsync();
```

## 包结构

应用开发直接安装 **`Rodel.Inference`** 即可；其余下层包面向自定义宿主与后端扩展：

| 包名 | 职责 |
| --- | --- |
| `Rodel.Inference` | 主入口 .NET SDK（`InferenceEngine` + `Microsoft.Extensions.AI` 适配器 + 内置 `win-x64` ONNX Worker） |
| `Rodel.Inference.Abstractions` | 零外部依赖契约层（`IInferenceRuntime`、`IInferenceWorker`、`InferenceEvent`） |
| `Rodel.Inference.Core` | 内容寻址模型仓库、显存适配规划、调度器与守护进程发现 |
| `Rodel.Inference.Payloads` | 基于 SHA-256 校验的原生后端资产下载与解压 |
| `Rodel.Inference.Runtime.LlamaCpp` | `llama.cpp` Worker 运行时 |
| `Rodel.Inference.Runtime.OnnxRuntimeGenAI` | ONNX Runtime GenAI Worker 运行时 |
| `Rodel.Inference.Runtime.AudioCpp` | `audio.cpp` 语音合成运行时 |

## 文档链接

- [.NET SDK 集成指南](https://rin.richasy.net/zh/docs/guide/dotnet/)
- [官方网站与完整文档](https://rin.richasy.net/zh/)
- [GitHub 仓库](https://github.com/Richasy/Rodel.Inference)
