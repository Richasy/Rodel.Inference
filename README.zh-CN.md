<div align="center">
  <h1>Rodel.Inference</h1>
  <p><strong>本地模型，原生 Worker，统一 .NET API。</strong></p>
  <p>Windows 优先的本地 AI 操作层，从应用内嵌入到多应用共享的推理服务。</p>
  <p><a href="README.md">English</a> · <strong>简体中文</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563eb?style=flat-square" alt="MIT 许可证" /></a>
    <img src="https://img.shields.io/badge/.NET-10-512BD4?style=flat-square" alt=".NET 10" />
    <img src="https://img.shields.io/badge/publish-NativeAOT-0f766e?style=flat-square" alt="NativeAOT 发布" />
    <img src="https://img.shields.io/badge/status-preview-d97706?style=flat-square" alt="预览版" />
  </p>
  <p>
    <a href="#开始使用">开始使用</a> ·
    <a href="#net-api">.NET API</a> ·
    <a href="#功能">功能</a> ·
    <a href="#文档">文档</a> ·
    <a href="CONTRIBUTING.md">参与贡献</a>
  </p>
</div>

---

Rodel.Inference 管理本地推理周围的工作：获取并校验模型文件、选择后端、调度 Worker、记录内存占用，
以及转换流式协议。C# 控制平面监管**独立的原生 Worker 进程**，将推理故障隔离在宿主应用之外。

可以通过 `Microsoft.Extensions.AI` 将它嵌入桌面应用，在终端中与模型对话，
也可以让多个应用共用一个常驻推理服务。

> [!NOTE]
> **当前为预览版。** 请按下方说明从源码构建，API 和打包方式仍可能变化。
> 后端可用性取决于操作系统、硬件与模型，主要验证目标为 Windows x64。

## 功能

| 能力 | 已有实现 |
| --- | --- |
| **文本生成** | llama.cpp 运行 GGUF；ONNX Runtime GenAI 运行受支持的 ONNX 模型。流式输出、思考、工具调用与多模态能力取决于模型和后端。 |
| **嵌入与重排** | 独立 Worker 用途，以及对应的 HTTP 和 .NET 接口。 |
| **语音合成** | audio.cpp Worker 支持 Qwen3-TTS 和固定溯源的 IndexTTS 2.5 转换产物；须满足模型自身许可及参考音色要求。 |
| **协议** | OpenAI Chat Completions、Responses、Embeddings、Audio Speech；Anthropic Messages；文档列明的重排路由。 |
| **模型存储** | Hugging Face 与 ModelScope 来源、摘要校验、断点续传、内容寻址及溯源记录。 |
| **Worker 生命周期** | 复用、保活、卸载、崩溃退避、内存计划和实际分配记录。 |
| **Windows 集成** | Windows Service、进程树监管及可选的通知区域应用。 |
| **解码选项** | 在兼容的 llama.cpp 配置上使用 FP8 KV、ngram、独立 draft、MTP 和 MoE 专家缓存。 |

高级解码需要显式启用。部分草稿算法已完成契约测试，尚未验证具体训练配对的性能；
高级内存计划仍是不完整的下界。完整验证边界见[解码指南](website/content/docs/guide/decoding.zh.mdx)。

## 开始使用

### 构建 CLI

需要 [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)、Git，以及
[NativeAOT 构建依赖](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)。
Windows 上请安装 Visual Studio C++ 桌面构建工具和 Windows SDK。

```powershell
git clone https://github.com/Richasy/Rodel.Inference.git
cd Rodel.Inference
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
```

可执行文件位于 `bin/Rodel.Inference.Server/Release/net10.0/win-x64/publish/rin.exe`。
发布后的 NativeAOT CLI 在目标机器上无须安装 .NET 运行时。

### 运行模型

```powershell
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0 --ctx 2048
```

首次运行会获取匹配的后端与模型文件、校验摘要、展示加载计划并启动 Worker。
需要网络，以及足够的磁盘、系统内存和设备内存。请使用 `hf:owner/repository:QUANT`
形式的完整引用，搜索结果用于发现模型。

将发布目录加入 `PATH` 后：

```powershell
rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0
rin serve
```

服务默认监听 `http://127.0.0.1:11922`。将 OpenAI 兼容客户端指向
`http://127.0.0.1:11922/v1`，模型名填写已存储的完整引用或 Profile 名称。
服务只运行仓库中已经存在的模型，先通过 `rin pull` 获取。

## .NET API

在仓库根目录创建外部示例项目，并引用源码项目：

```powershell
dotnet new console --name InferenceDemo --output ../InferenceDemo --framework net10.0
dotnet add ../InferenceDemo/InferenceDemo.csproj reference src/Rodel.Inference/Rodel.Inference.csproj
```

拉取上面的示例模型后，使用标准 `IChatClient` 接口：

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

不显式指定模式时，SDK 先探测兼容服务，否则在当前应用中托管 Embedded 控制平面。
显式配置的服务地址必须能够响应。Embedded 的推理依然运行在子进程中；Client 模式共享服务的 Worker。
`engine.Resolution` 会报告最终模式和选择原因。

显式 Embedded 引擎也可以使用调用方管理的 GGUF 绝对路径，并指定 projector 和加载选项，
参见 [.NET 指南](website/content/docs/guide/dotnet.zh.mdx)。分发 NuGet 包时，请
[构建完整包集](docs/development.md#package-and-publish-validation)，需要 ONNX 时包含独立 Worker。

## 架构

```mermaid
flowchart LR
    Apps[".NET 应用"] --> SDK["InferenceEngine"]
    Clients["CLI / HTTP 客户端"] --> Service["rin 服务"]
    SDK -- Client --> Service
    SDK -- Embedded --> Embedded["应用内控制平面"]
    Service --> Workers["独立原生 Worker"]
    Embedded --> Workers
    Workers --> Engines["llama.cpp · ONNX GenAI · audio.cpp"]
```

模型和后端文件默认保存在 `%LOCALAPPDATA%\Rodel.Inference`，可通过 `rin config set` 分别迁移。
配置优先级为命令行、环境变量、配置文件、默认值，见[存储指南](website/content/docs/guide/storage.zh.mdx)。

Windows Service 与托盘仅用于 Windows。打包的 ONNX 生成 Worker 目前面向 Windows x64；
托管代码能够跨平台构建，并不代表所有原生后端都已在各平台验证。

## 文档

| 入口 | 内容 |
| --- | --- |
| [English guide](website/content/docs/index.mdx) · [中文指南](website/content/docs/index.zh.mdx) | CLI、Profile、存储、服务托管、协议和后端行为。 |
| [开发指南](docs/development.md) | 环境依赖、代码规范、测试、NativeAOT 与包验证。 |
| [架构决策](docs/decisions/) | 存储、调度、隔离及协议边界的设计理由。 |
| [源码地图](docs/source-tree.md) | 项目职责与修改归属。 |
| [贡献指南](CONTRIBUTING.md) · [安全说明](SECURITY.md) | 审查流程与漏洞报告。 |

运行双语文档站：`cd website`、`npm ci`、`npm run dev`。
文档以英文为默认语言，并提供简体中文页面。

## 参与贡献

欢迎聚焦具体问题的小规模贡献。说明用户可观察的行为，在需要时提供有实际回归价值的测试，
并同步更新两种语言的用户文档。仓库检查格式、分析器、公共 API 声明、测试、文档构建和 NativeAOT 发布。
从 [CONTRIBUTING.md](CONTRIBUTING.md) 开始。

## 许可证与致谢

项目自有代码和文档采用 [MIT 许可证](LICENSE)。第三方软件保留各自条款，见
[NOTICE](NOTICE) 与 [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt)。
模型权重、tokenizer 数据、参考声音、商标及模型使用条款独立于本项目许可。

基于 [.NET](https://dot.net/)、[Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai/)、
[llama.cpp](https://github.com/ggml-org/llama.cpp)、[ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai)、
[audio.cpp](https://github.com/0xShug0/audio.cpp)、[Spectre.Console](https://github.com/spectreconsole/spectre.console)
与 [Fumadocs](https://fumadocs.dev/) 构建。
