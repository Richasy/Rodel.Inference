<div align="center">
  <img src="https://rin.richasy.net/icon.png" width="88" height="88" alt="Rodel.Inference 图标" />
  <h1>Rodel.Inference</h1>
  <p><strong>本地模型，原生 Worker，统一 .NET API。</strong></p>
  <p>Windows 优先的本地 AI 操作层 —— 从独立 CLI、多协议共享推理服务到可嵌入应用的 <code>Microsoft.Extensions.AI</code> SDK。</p>
  <p><a href="https://github.com/Richasy/Rodel.Inference/blob/main/README.md">English</a> · <strong>简体中文</strong></p>
  <p>
    <a href="https://github.com/Richasy/Rodel.Inference/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563eb?style=flat-square" alt="MIT 许可证" /></a>
    <img src="https://img.shields.io/badge/.NET-10-512BD4?style=flat-square" alt=".NET 10" />
    <img src="https://img.shields.io/badge/publish-NativeAOT-0f766e?style=flat-square" alt="NativeAOT 发布" />
    <img src="https://img.shields.io/badge/target-Windows%20x64-0078D4?style=flat-square" alt="Windows x64 优先验证" />
    <img src="https://img.shields.io/badge/status-preview-d97706?style=flat-square" alt="预览版" />
  </p>
  <p>
    <a href="https://rin.richasy.net/zh/">官方网站</a> ·
    <a href="https://rin.richasy.net/zh/docs/">中文文档</a> ·
    <a href="https://github.com/Richasy/Rodel.Inference/releases/latest">下载发行版</a> ·
    <a href="https://www.nuget.org/packages/Rodel.Inference">NuGet</a> ·
    <a href="https://github.com/Richasy/Rodel.Inference/issues">反馈问题</a>
  </p>
</div>

<p align="center">
  <a href="#开始使用">开始使用</a> ·
  <a href="#cli">命令行 CLI</a> ·
  <a href="#http-服务">HTTP 服务</a> ·
  <a href="#net-sdk">.NET SDK</a> ·
  <a href="#windows-服务">Windows 服务</a> ·
  <a href="#能力与边界">能力与边界</a> ·
  <a href="#架构">架构</a> ·
  <a href="#文档导航">文档导航</a>
</p>

---

**Rodel.Inference** 不是又一个推理内核，而是推理引擎之上的**操作层**。
原生引擎（`llama.cpp`、ONNX Runtime GenAI、`audio.cpp`）以**独立的子进程 Worker** 运行，
由严谨的 C# 控制平面统一负责模型摘要校验、硬件探测、显存规划、Worker 调度、Windows 服务托管与规范协议渲染。

你可以直接用 `rin` 在终端与模型对话，用 `rin serve` 为各类 OpenAI / Anthropic 客户端提供共享显存的本地服务，
也可以通过标准 `Microsoft.Extensions.AI` 接口把 `Rodel.Inference` 直接嵌入任何 .NET 10 应用。

> [!NOTE]
> **当前为预览版。** `1.0` 之前 API 与打包形态仍可能调整。
> **Windows x64** 是主要验证目标；核心托管库可跨平台编译，Windows 服务、Job Object 监管、`rin-tray`
> 与打包的 ONNX 生成 Worker 面向 Windows。

<a id="开始使用"></a>
## 开始使用

### 环境要求

| 项目 | 说明 |
| --- | --- |
| **操作系统** | Windows 10 / 11（**Windows x64** 为主要验证目标） |
| **CLI 运行时** | 无须安装 .NET 运行时 —— 发布的 `rin.exe` 与 `rin-tray.exe` 为自包含 NativeAOT 二进制 |
| **.NET SDK（接入 NuGet 包时）** | [.NET 10](https://dotnet.microsoft.com/download/dotnet/10.0)（`net10.0`） |
| **硬件** | 纯 CPU 开箱可用；自动识别 NVIDIA（CUDA / Vulkan）与 AMD / Intel（Vulkan）显卡；受支持的 Windows NPU 通过 `rin probe` 检测 |
| **磁盘与网络** | 需预留模型权重与后端空间（默认 `%LOCALAPPDATA%\Rodel.Inference`）；首次下载需要访问 Hugging Face 或 ModelScope |

### 安装方式

**方式一：下载预编译 CLI 与托盘（推荐终端 / 服务用户）**

从 [GitHub Releases](https://github.com/Richasy/Rodel.Inference/releases/latest) 下载最新的 Windows x64 压缩包，
将 `rin.exe`（及可选的 `rin-tray.exe`，连同 `LICENSE`、`NOTICE` 与 `THIRD-PARTY-NOTICES.txt`）解压到已加入 `PATH` 的目录，
然后验证本机环境：

```powershell
rin --help
rin doctor
```

**方式二：通过 NuGet 安装 .NET SDK（面向 .NET 10 应用）**

```powershell
dotnet add package Rodel.Inference --prerelease
```

**方式三：从源码构建**

需要满足 [`global.json`](https://github.com/Richasy/Rodel.Inference/blob/main/global.json) 的 [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)、Git，
以及 Windows 上的 Visual Studio **使用 C++ 的桌面开发**工作负载和 Windows SDK：

```powershell
git clone https://github.com/Richasy/Rodel.Inference.git
cd Rodel.Inference
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
```

发布产物位于 `bin/Rodel.Inference.Server/Release/net10.0/win-x64/publish/rin.exe`。
完整的贡献者测试、代码风格校验与本地 7 包 NuGet 源验证见 [docs/development.md](https://github.com/Richasy/Rodel.Inference/blob/main/docs/development.md)。

更多细节见[安装与环境要求](https://rin.richasy.net/zh/docs/guide/install/)。

<a id="cli"></a>
## 命令行工具（`rin`）

### 一条命令运行第一个模型

```powershell
rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
```

首次运行会自动探测硬件、获取并校验匹配版本的 `llama.cpp` 后端、在传输任何字节前打印不可变溯源信息
（仓库、提交哈希、许可证与基础模型）、逐片校验 SHA-256、展示显存计划、启动隔离 Worker，并进入支持
Markdown 渲染的终端对话。

单次脚本调用（重定向 stdout 时自动输出纯文本，不带终端控制符）：

```powershell
rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0 --prompt "Reply with exactly: PONG"
```

### 日常 CLI 工作流

```powershell
# 检查本机硬件、加速设备、注册表实测延迟与后端状态
rin doctor

# 搜索模型、拉取到本地仓库，并预估设备显存适配
rin search qwen3
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin fit hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0

# 创建可复用配置档（绑定模型、上下文/解码参数与系统提示词）
rin profile new coder --model hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin run coder

# 通过 audio.cpp v0.9.9 合成完整 WAV 语音（Qwen3-TTS / IndexTTS 2.5 / VoxCPM2 / CosyVoice3）
rin speak hf:audio-cpp/audio.cpp-gguf:voxcpm2-q8_0 "你好，这是 Rodel.Inference。" --instructions "温和清晰的旁白" --output hello.wav

# 为后续模型或后端存储配置新目录（不会自动搬运已有文件）
rin config set --models-dir D:\AI\models
rin config set --runtimes-dir D:\AI\runtimes
```

> [!TIP]
> **国内网络或 Hugging Face 访问缓慢？** Rodel.Inference 将 **Hugging Face（`hf:`）** 与
> **ModelScope（`ms:`）** 作为平等注册表：直接用 `ms:owner/repo:QUANT` 从魔搭拉取，或通过
> `HF_ENDPOINT` / `rin config set --hf-endpoint <url>` 配置镜像。系统代理会自动用于外部下载，
> 而指向本机回环服务的请求强制绕过代理。详见[代理、镜像与受限网络](https://rin.richasy.net/zh/docs/guide/network/)。

<details>
<summary><strong>全部 17 个 CLI 命令与 rin-tray 速览</strong></summary>

| 命令 | 作用 |
| --- | --- |
| `rin run` | 准备对话模型或配置档并开始交互或单次推理（存在兼容服务时自动附着，传入 `--local`/`--ctx`/`--gpu-layers` 时走私有 Worker）。 |
| `rin speak` | 按需拉取 `audio.cpp` 语音模型并合成完整 WAV 文件。 |
| `rin pull` | 下载并 SHA-256 校验模型（支持分片 GGUF 与 `--draft-file` 草稿模型）。 |
| `rin fit` | 在加载前预估本机显存/内存适配情况。 |
| `rin show` | 查看已存储模型的元数据、溯源、架构与许可记录。 |
| `rin list` | 列出本机仓库中已存储的模型。 |
| `rin search` | 检索可刷新的 Hugging Face / ModelScope 模型索引。 |
| `rin index` | 刷新或检查本地缓存的模型发现索引。 |
| `rin rm` | 删除模型引用并回收未被引用的内容寻址 Blob。 |
| `rin doctor` | 诊断硬件、加速设备、注册表延迟、后端负载与 Windows 服务状态。 |
| `rin backend` | 列出、切换、安装或清理 `llama.cpp` 构建版本与加速变体。 |
| `rin probe` | 在独立子进程中探测 Windows NPU 与 ONNX Runtime 执行提供程序。 |
| `rin config` | 查看或修改持久化配置（`--models-dir`、`--runtimes-dir`、`--home`、`--hf-endpoint`）。 |
| `rin profile` | 管理具名 Markdown 配置档（`ls`、`show`、`new`）。 |
| `rin serve` | 在前台启动 HTTP 推理守护进程。 |
| `rin ps` | 查看运行中服务的驻留模型、实测显存/内存、上下文与保活状态。 |
| `rin service` | 安装或卸载 `RodelInference` Windows 服务（仅 Windows，需管理员权限）。 |
| `rin-tray` | 可选的 Windows 通知区域观察器（`rin-tray --status` 输出当前观测状态）。 |

完整参数、环境变量与退出码见 [CLI 命令参考](https://rin.richasy.net/zh/docs/reference/cli/)。

</details>

<a id="http-服务"></a>
## 共享本地 HTTP 服务（`rin serve`）

先拉取需要提供的模型，再启动服务：

```powershell
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin serve
```

`rin serve` 默认监听 `http://127.0.0.1:11922`，并会尽力将可连接地址写入全机共享的
`%ProgramData%\Rodel.Inference\daemon.json`，供 `rin run`、`rin ps`、`rin-tray` 与 `.NET SDK`
自动发现（若以非管理员权限前台使用自定义 `--port`，请通过 `RODEL_INFERENCE_ENDPOINT` 显式指定）。

### 端点列表

| 方法与路径 | 协议面 | 说明 |
| --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat | 流式 SSE（`data: [DONE]`）与非流式；支持 `reasoning_content`、工具调用、JSON Schema 与 `data:` 图像/音频 URI。 |
| `POST /v1/responses` | OpenAI Responses | 流式与非流式（无状态 —— 显式拒绝 `previous_response_id` / `store: true`）。 |
| `POST /v1/messages` | Anthropic Messages | 流式与非流式；支持 `thinking` 块、工具调用与原生 Anthropic 错误信封。 |
| `POST /v1/embeddings` | OpenAI Embeddings | 支持 `float` 与 `base64` 按序批处理（拒绝整数 token 数组）。 |
| `POST /v1/audio/speech` | OpenAI Audio | 通过 `audio.cpp` 生成完整 `audio/wav`。 |
| `POST /v1/rerank`、`POST /rerank` | Jina / TEI Rerank | 跨编码器文档重排序。 |
| `GET /v1/models`、`GET /v1/models/{*id}` | OpenAI Models | 返回已存储模型与配置档（绝不触发后台下载）。 |
| `POST /models/load`、`POST /models/unload` | 生命周期 | 提前预热模型，或立即终止 Worker 回收显存。 |
| `GET /ps`、`GET /health` | 控制平面 | 查询实时驻留与实测显存；查询服务标识、可见加速器与协议列表。 |

### 对接 OpenAI / Anthropic 客户端

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11922/v1", api_key="unused")

stream = client.chat.completions.create(
    model="hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0",
    messages=[{"role": "user", "content": "用两句话解释为什么要把推理 Worker 进程隔离。"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

```powershell
# Anthropic Messages 调用示例（同时兼容 Windows PowerShell 5.1 与 PowerShell 7+）
$body = @{
    model      = 'hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0'
    max_tokens = 128
    messages   = @(@{ role = 'user'; content = 'Reply with PONG.' })
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:11922/v1/messages `
    -Headers @{ 'anthropic-version' = '2023-06-01' } `
    -ContentType 'application/json' -Body $body

# 用完立即释放显存
$unload = @{ model = 'hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:11922/models/unload `
    -ContentType 'application/json' -Body $unload
```

**安全边界**：非回环监听（如 `--host 0.0.0.0`）未配置 `--api-key` 时会被直接拒绝（同时支持
`Authorization: Bearer` 与 `x-api-key`）；回环监听强制校验 `localhost` / 回环 `Host` 头、拒绝跨站浏览器请求，
并要求所有 `POST` 携带 `application/json`。不提供 Ollama 原生（`/api/*`）路由。
详见 [HTTP 服务](https://rin.richasy.net/zh/docs/guide/server/) 与
[HTTP API 速查](https://rin.richasy.net/zh/docs/reference/http-api/)。

<a id="net-sdk"></a>
## .NET SDK（`Rodel.Inference`）

`InferenceEngine` 通过同一套双模式 API 提供标准 `Microsoft.Extensions.AI` 契约
（`IChatClient`、`IEmbeddingGenerator`、`ITextToSpeechClient`）：

| 运行情况 | 选定模式 | 行为 |
| --- | --- | --- |
| 本机已运行 `rin serve` 或 Windows 服务 | **Client** | 通过 HTTP 附着（自动读取 `daemon.json` 或 `127.0.0.1:11922`），多应用共享同一份显存权重。 |
| 本机没有运行中的服务 | **Embedded** | 在当前进程内托管 C# 调度器，原生推理**仍然运行在独立子进程 Worker 中**。 |
| 显式指定 `Endpoint` / `RODEL_INFERENCE_ENDPOINT` | **Client（严格）** | 必须通过 `/health` 握手；不可达时直接抛错，绝不静默回退到 `Embedded`。 |

`CreateAsync` 绝不背着用户拉起后台常驻进程，且 `engine.Resolution.Explanation` 始终透明汇报最终模式及原因。

### 流式对话（仅需门面包）

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

await using var engine = await InferenceEngine.CreateAsync();
Console.WriteLine($"{engine.Mode}: {engine.Resolution.Explanation}");

using var chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("解释为什么要隔离原生推理 Worker。"))
{
    Console.Write(update.Text);
}
```

### 工具调用与思考链中间件

`Rodel.Inference` 刻意只依赖 `Microsoft.Extensions.AI.Abstractions`。如需使用 `AsBuilder().UseFunctionInvocation()`
等中间件管道，请额外安装 `Microsoft.Extensions.AI`（`dotnet add package Microsoft.Extensions.AI`）：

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

await foreach (var update in chat.GetStreamingResponseAsync("东京现在天气如何？", options))
{
    Console.Write(update.Text);
}
```

### 本地 GGUF 直连、嵌入、语音与依赖注入

```csharp
using Microsoft.Extensions.AI;
using Rodel.Inference;

// 显式 Embedded 模式：直接绑定调用方管理的 GGUF 文件、可选 projector 与上下文预算
await using var embedded = await InferenceEngine.CreateAsync(new InferenceEngineOptions
{
    Mode = InferenceMode.Embedded,
});
using var localChat = await embedded.GetChatClientFromFilesWithOptionsAsync(
    new ModelArtifacts(@"D:\Models\my-model.gguf", @"D:\Models\mmproj.gguf"),
    new ModelLoadOptions { ContextLength = 16384 });

// 文本嵌入与语音合成在 Client 和 Embedded 模式下均可使用
await using var engine = await InferenceEngine.CreateAsync();
var embeddings = await engine.GetEmbeddingGeneratorAsync("hf:ggml-org/embeddinggemma-300M-GGUF:Q8_0");
var vectors = await embeddings.GenerateAsync(["第一段文本", "第二段文本"]);

// 语音合成（Microsoft.Extensions.AI 实验性契约 MEAI001）
#pragma warning disable MEAI001
var speech = await engine.GetTextToSpeechClientAsync("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
var wav = await speech.GetAudioAsync("你好。", new TextToSpeechOptions { VoiceId = "Vivian", Language = "Chinese" });
#pragma warning restore MEAI001
```

在 ASP.NET Core / Generic Host 应用中，请在 `await app.RunAsync();` 外层保持
`await using var engine = await InferenceEngine.CreateAsync();` —— 直接把外部创建的实例交给
`AddSingleton(engine)` 时，DI 容器不会自动释放它。完整用法见
[Rodel.Inference .NET 包](https://rin.richasy.net/zh/docs/guide/dotnet/)。

<details>
<summary><strong>NuGet 包分层结构（共 7 个包）</strong></summary>

| 包名 | 职责 |
| --- | --- |
| `Rodel.Inference` | 面向应用开发者的门面包（`InferenceEngine`、`Embedded`/`Client` 会话、`Microsoft.Extensions.AI` 适配器；内置 `runtimes/win-x64/native/rin-onnx-worker.exe`）。 |
| `Rodel.Inference.Abstractions` | 仅依赖 BCL 的稳定契约（`IInferenceRuntime`、`IInferenceWorker`、`InferenceEvent`、`ModelLoadOptions`）。 |
| `Rodel.Inference.Payloads` | 仅依赖 BCL 的发布目录与 SHA-256 后端摘要校验。 |
| `Rodel.Inference.Core` | CAS 模型存储、显存规划、调度器、Worker 监管与守护进程发现。 |
| `Rodel.Inference.Runtime.LlamaCpp` | `llama.cpp` 驱动（GGUF 对话、多模态、嵌入与重排序）。 |
| `Rodel.Inference.Runtime.OnnxRuntimeGenAI` | ONNX Runtime GenAI 驱动与 Windows NPU 探测。 |
| `Rodel.Inference.Runtime.AudioCpp` | `audio.cpp v0.9.9` 驱动（CUDA、Vulkan、CPU），支持 Qwen3-TTS、IndexTTS 2.5、VoxCPM2 与 CosyVoice3 语音合成。 |

</details>

<a id="windows-服务"></a>
## Windows 服务与通知区域托盘

请先将 `rin.exe` 放在**全机可读的目录**（如 `C:\Program Files\Rodel.Inference` —— 不要留在 `%USERPROFILE%` 下，
`LocalService` 无法读取用户目录），再注册为原生 Windows 服务，开机即可由所有终端与 .NET 应用共享同一份 GPU 驻留模型：

```powershell
# 在管理员权限终端中执行
rin service install
Start-Service RodelInference
```

- 以最小权限 `NT AUTHORITY\LocalService` 运行（实测 Session 0 可正常使用 CUDA GPU）。
- 对模型目录仅授予只读权限，仅对后端目录和 `%ProgramData%\Rodel.Inference` 授予写权限。
- 用 `rin config set` 修改存储目录后，需先停止并卸载旧服务再重新安装
  （`Stop-Service RodelInference; rin service uninstall; rin service install; Start-Service RodelInference`）。
- 可选搭配 **`rin-tray`**（`rin-tray.exe`）在系统托盘观察服务状态与实测显存占用。`rin-tray` 只观察不托管，
  **退出托盘绝不会停止后台推理服务**。

详见[作为 Windows 服务运行](https://rin.richasy.net/zh/docs/guide/service/) 与
[托盘图标](https://rin.richasy.net/zh/docs/guide/tray/)。

<a id="能力与边界"></a>
## 能力与边界

| 能力领域 | 当前实现 |
| --- | --- |
| **文本与多模态生成** | `llama.cpp` 运行 GGUF（流式、思考链、工具调用、JSON Schema、`data:` 图像/音频）；ONNX Runtime GenAI 运行受支持的 ONNX 模型（`win-x64` 独立 Worker）。 |
| **嵌入与重排序** | 独立 Worker 用途（`--embeddings`、`--reranking`），提供 OpenAI `/v1/embeddings`、Jina/TEI `/v1/rerank` & `/rerank` 与 `IEmbeddingGenerator`。 |
| **语音合成** | `audio.cpp v0.9.9` Worker（CUDA、Vulkan、CPU），支持官方 Qwen3-TTS Safetensors、固定溯源的 IndexTTS 2.5 以及 VoxCPM2（48 kHz）与 CosyVoice3 独立 Apache-2.0 GGUF 包（`rin speak`、`/v1/audio/speech`、`ITextToSpeechClient`）。 |
| **协议面** | OpenAI Chat Completions、OpenAI Responses（无状态）与 Anthropic Messages 统一由规范 `InferenceEvent` 流渲染并以黄金字节快照锁死；OpenAI Embeddings、OpenAI Audio Speech 与 Jina/TEI Rerank 采用各自独立契约。 |
| **模型存储与溯源** | Hugging Face 与 ModelScope 双注册表、传输前磁盘余量检查、断点续传、分片 GGUF、内容寻址 SHA-256 Blob 及许可溯源清单。 |
| **显存与调度** | 加载前显存预测、加载后实测对账、热 Worker 复用、保活回收、显式卸载、OOM 降级重试与有界崩溃退避。 |
| **高级解码（显式启用）** | 兼容 `llama.cpp` 配置下的 FP8 KV 缓存、n-gram 草稿、独立草稿模型（`--draft-file`）、MTP 与 MoE 专家缓存。 |
| **Windows 集成** | 原生 Windows 服务（`LocalService`）、Job Object 进程树回收、ETW 与滚动文件日志、企业代理/私有 CA 及 `rin-tray`。 |

**关键边界说明：**
- 高级解码选项默认关闭；部分草稿/目标模型配对目前仅覆盖契约测试而无全量性能基准，高级显存计划仅作下界参考
  （见[缓存精度与投机解码](https://rin.richasy.net/zh/docs/guide/decoding/)）。
- `rin probe` 如实报告 Windows NPU 与 ONNX 执行提供程序，但不承诺任意模型皆可直接在 NPU 上运行
  （见 [NPU 检测](https://rin.richasy.net/zh/docs/guide/npu/)）。
- 进程隔离用于崩溃隔离与进程树生命周期管理，并非安全沙箱；请仅运行你信任的模型与后端
  （见[关于与安全边界](https://rin.richasy.net/zh/docs/reference/about/)）。

<a id="架构"></a>
## 架构

```mermaid
flowchart LR
    Apps[".NET 应用"] --> SDK["InferenceEngine"]
    Clients["CLI / HTTP 客户端"] --> Service["rin serve / Windows 服务"]
    SDK -- "Client（自动 / 显式）" --> Service
    SDK -- "Embedded" --> Embedded["应用内 C# 控制平面"]
    Service --> Workers["隔离的原生 Worker（Job Object）"]
    Embedded --> Workers
    Workers --> Engines["llama.cpp · ONNX GenAI · audio.cpp"]
```

- **存储与配置优先级**：模型与后端默认保存在 `%LOCALAPPDATA%\Rodel.Inference`，可通过 `rin config set` 分别
  指定新的目标目录（仅更改配置路径，不会自动搬运已有文件）。优先级严格为
  **命令行参数 > 环境变量 > `config.json` > 默认值**
  （见[存储位置](https://rin.richasy.net/zh/docs/guide/storage/)）。
- **进程隔离红线**：原生推理库绝不加载进 `rin`、Windows 服务或宿主 `.NET` 应用进程；卸载模型即终止整个 Worker 进程树并等待退出。

<a id="文档导航"></a>
## 按需查文档

完整中英双语文档站部署在 **[rin.richasy.net/zh/](https://rin.richasy.net/zh/)**（支持 `Ctrl+K` 本地静态全文搜索与 `/llms.txt`）。

| 我想…… | 从这里开始 |
| --- | --- |
| 安装 `rin`、`rin-tray` 或 `.NET` NuGet 包 | [安装与环境要求](https://rin.richasy.net/zh/docs/guide/install/) · [快速开始](https://rin.richasy.net/zh/docs/guide/quickstart/) |
| 搞懂 `hf:` / `ms:` 引用格式或迁出 C 盘 | [模型引用](https://rin.richasy.net/zh/docs/guide/model-references/) · [存储位置](https://rin.richasy.net/zh/docs/guide/storage/) |
| 配置镜像、企业代理或可复用模型配置档 | [代理与镜像](https://rin.richasy.net/zh/docs/guide/network/) · [配置档](https://rin.richasy.net/zh/docs/guide/profiles/) |
| 对接 OpenAI、Responses 或 Anthropic 客户端 | [HTTP 服务](https://rin.richasy.net/zh/docs/guide/server/) · [HTTP API 速查](https://rin.richasy.net/zh/docs/reference/http-api/) · [Anthropic](https://rin.richasy.net/zh/docs/guide/anthropic/) · [Responses](https://rin.richasy.net/zh/docs/guide/responses/) |
| 使用图像/音频输入、重排序或语音合成 | [图像与音频](https://rin.richasy.net/zh/docs/guide/vision/) · [重排序](https://rin.richasy.net/zh/docs/guide/rerank/) · [语音合成](https://rin.richasy.net/zh/docs/guide/speech/) |
| 在 `.NET 10` 应用中嵌入本地推理 | [Rodel.Inference .NET 包](https://rin.richasy.net/zh/docs/guide/dotnet/) |
| 管理后端版本、显存规划、调度或高级解码 | [后端与校验](https://rin.richasy.net/zh/docs/guide/backend/) · [显存与适配](https://rin.richasy.net/zh/docs/guide/memory/) · [调度与驻留](https://rin.richasy.net/zh/docs/guide/scheduling/) · [投机解码](https://rin.richasy.net/zh/docs/guide/decoding/) |
| 运行 ONNX 模型或探测 Windows NPU | [ONNX 模型](https://rin.richasy.net/zh/docs/guide/onnx/) · [NPU 检测](https://rin.richasy.net/zh/docs/guide/npu/) |
| 安装 Windows 常驻服务或托盘图标 | [Windows 服务](https://rin.richasy.net/zh/docs/guide/service/) · [托盘图标](https://rin.richasy.net/zh/docs/guide/tray/) |
| 查阅全部 CLI 参数、日志或排查常见故障 | [CLI 命令参考](https://rin.richasy.net/zh/docs/reference/cli/) · [日志与诊断](https://rin.richasy.net/zh/docs/guide/logs/) · [常见问题](https://rin.richasy.net/zh/docs/reference/faq/) |

<details>
<summary><strong>贡献者与工程文档（英文，位于本仓库）</strong></summary>

- [开发指南](https://github.com/Richasy/Rodel.Inference/blob/main/docs/development.md) — SDK 依赖、代码风格、零警告编译、MTP 测试、NativeAOT 发布与 7 包本地 NuGet 校验。
- [架构参考](https://github.com/Richasy/Rodel.Inference/blob/main/docs/architecture-reference.md) — 产品定位、Ollama / `llama.cpp` 上游调研依据及完整 ADR 索引。
- [源码地图](https://github.com/Richasy/Rodel.Inference/blob/main/docs/source-tree.md) — 项目依赖图与文件归属规则。
- [架构决策记录](https://github.com/Richasy/Rodel.Inference/tree/main/docs/decisions) — ADR `0001`–`0035`。
- [踩坑归档](https://github.com/Richasy/Rodel.Inference/blob/main/docs/pitfalls-reference.md) — 可复现工程陷阱与上游 issue 引证。
- [路线与边界](https://github.com/Richasy/Rodel.Inference/blob/main/docs/roadmap.md) — 已落地基础能力与当前验证边界。
- [文档站说明](https://github.com/Richasy/Rodel.Inference/blob/main/website/README.md) · [Nginx 静态部署](https://github.com/Richasy/Rodel.Inference/blob/main/website/deploy/README.md) — 本地开发、静态链接检查与打包脚本。

</details>

## 排障、参与贡献与安全

- **提交 Issue 前**：先运行 `rin doctor`（ONNX / NPU 问题另附 `rin probe --json`），对照
  [常见问题](https://rin.richasy.net/zh/docs/reference/faq/) 与 [日志与诊断](https://rin.richasy.net/zh/docs/guide/logs/)，
  并在发布到 [GitHub Issues](https://github.com/Richasy/Rodel.Inference/issues) 前**务必脱敏移除 API Key、令牌、个人路径或私密提示词**。
- **安全漏洞**：请按 [SECURITY.md](https://github.com/Richasy/Rodel.Inference/blob/main/SECURITY.md) 通过
  [GitHub Security Advisories](https://github.com/Richasy/Rodel.Inference/security/advisories/new) 私密报告。
- **参与贡献**：欢迎聚焦具体行为、附带有效回归测试并同步中英双语文档的 PR，请从 [CONTRIBUTING.md](https://github.com/Richasy/Rodel.Inference/blob/main/CONTRIBUTING.md) 开始。

## 许可证与致谢

项目自有代码与文档采用 [MIT 许可证](https://github.com/Richasy/Rodel.Inference/blob/main/LICENSE)。第三方软件保留各自条款，见 [NOTICE](https://github.com/Richasy/Rodel.Inference/blob/main/NOTICE) 与
[THIRD-PARTY-NOTICES.txt](https://github.com/Richasy/Rodel.Inference/blob/main/THIRD-PARTY-NOTICES.txt)。模型权重、tokenizer 数据、参考音色与模型使用条款独立于本项目许可。

基于 [.NET](https://dot.net/)、
[Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai/)、
[llama.cpp](https://github.com/ggml-org/llama.cpp)、
[ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai)、
[audio.cpp](https://github.com/0xShug0/audio.cpp)、
[Spectre.Console](https://github.com/spectreconsole/spectre.console) 与
[Fumadocs](https://fumadocs.dev/) 构建。
