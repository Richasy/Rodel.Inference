# AGENTS.md — Rodel.Inference

> **Rodel.Inference = .NET 的本地模型操作层。** 一个 Windows 优先的常驻推理服务 + 可被任意 .NET 应用引用的
> NuGet 核心包：C# 控制平面监管原生 worker 进程，而不是把推理内核塞进自己的进程。
> 本文件是每次会话的"引导清单"——参考代码在哪、关键结论别丢、边界在哪。

## 语言偏好

始终使用**中文**回复用户（技术术语保留英文）。

**但所有会提交的产物一律英文**：代码注释、`docs/`、ADR、README、commit message、PR 标题/正文、
配置文件注释。唯一例外是 `docs/investigation/` 下的中文调研记录（定点快照，允许中文）。

## 原则

秉持第一性原则。不要替用户假定需求：方向不清就先问，路径非最优或有更优解就直接说。

**调研先行（每块新功能）**：动手前先读参考地图里 ollama / llama.cpp 的对应实现——这两个仓库是本项目的
权威参照，它们已经把大部分坑踩过一遍。综合比较后得出 Rodel.Inference 自己的方案，先报告确认、再动手实现。

**读上游 issue（硬规则，凡涉及用户可配置/可命名/可安装/可排障的功能）**：不只读实现，**更要读
issue 列表**——实现告诉你他们怎么做，issue 告诉你他们哪里做错了。按 reactions 排序，读失败案例而不是
功能请求。实战效果：搜「存储位置」搜出**光标题里带 `OLLAMA_MODELS` 的就有 35 个 issue**，四类反复出现
的失败全部变成了我们的设计决策和测试，没有一条是能靠想出来的。写进 DO/DON'T 时**必须附 issue 链接**。

**质疑设计是否成立，而不只是能否工作（硬规则）**：功能能跑 ≠ 设计正确。宣布完成前逐项自问：
删掉它会坏什么？（答案若是「多打一行字」就删）它是否重复了已有的东西？是否存在一条只为给它消歧而存在
的规则？便利性能否挪到写入时？——**该删就删，哪怕是一小时前刚合并的**。删掉比永远解释它便宜。
真实案例：三个环境变量干两件事，代价是一个优先级层级 + 一条特例规则 + 本仓库唯一的优先级缺陷。

**文档与代码同步（硬规则）**：改动只要影响用户可见行为，**同一个 PR 里必须更新 `website/`，且中英双语
同步**。文档声称的行为必须有测试钉死——CLI 打印的优先级表曾和解析器完全相反，两边都写得很认真，只是
没人检查。详见 [`.github/instructions/design.instructions.md`](.github/instructions/design.instructions.md)。

**提交门槛（硬规则）**：commit 前必须 `dotnet format --verify-no-changes` + 构建 + 测试全过，达到
**0 警告 0 错误**，否则不许提交（详见 [`.github/instructions/verification.instructions.md`](.github/instructions/verification.instructions.md)）。

**Worktree + PR 纪律（硬规则，绝不能破）**：地基之后，每块新功能**必须**在它**自己的独立 git worktree**
里开（`C:\…\Rodel.Inference-<slug>`，分支 `richasy/<slug>`，基于最新 `origin/main`），完成后提 PR 进
`main`、**squash merge**，合并后清理本地 worktree + 本地分支 + 远端分支。
**绝对禁止**在主 checkout `C:\…\Rodel.Inference` 上 `git switch -c` / `git checkout -b` 建功能分支——
主 checkout **永远停在 `main`**，本机会有多个并行 worktree 同时在飞，切走会污染其他 worktree 的构建。
**绝不直接 push 到 `main`。** 完整流程见
[`.github/instructions/workflow.instructions.md`](.github/instructions/workflow.instructions.md)。

**进程隔离是架构红线（硬规则）**：**绝不**把 `libllama` / 任何原生推理库加载进控制平面进程。一次
access violation、原生断言或驱动崩溃会带走整个服务。推理一律在独立 worker 进程里，通过 HTTP 通信，
崩溃可被监管器回收重启。in-process 模式只能是显式选择的、标注为"受信任嵌入"的可选项。

**踩坑清单（习惯）**：开发中可复现的小坑用 DO/DON'T 断言记进
[`.github/instructions/pitfalls.instructions.md`](.github/instructions/pitfalls.instructions.md)。
动手前扫一眼，踩到新坑就补一条——别让同一个坑咬第二次。

**协议兼容不是注册路由（硬规则）**：宣称 OpenAI 兼容之前必须有流式 + 工具调用的一致性测试。
`data: [DONE]` 终止帧、取消传播、`stream_options.include_usage`、**增量 tool-call 参数 delta**、
并行 tool calls、finish reason、token 用量——少一个就不算兼容。

## 项目定位（已达成共识）

**不是**"再做一个 Ollama"。llama.cpp 的 `llama-server` 已内置 router 模式（多模型管理、自动加载/卸载、
HF 下载、空闲休眠、OpenAI + Anthropic 双兼容），单纯复刻的价值已被上游吃掉。

**是**"给 .NET 生态做一个可靠的本地模型操作层"。四个差异化支点：

1. **Windows 一等公民部署** —— 真 Windows Service、Job Object 进程树回收、ETW/Event Log、ARM64、
   企业代理与私有 CA、签名的后端包与受控更新。
2. **进程隔离与崩溃恢复** —— worker 崩溃不影响控制平面，OOM 后可降级重试。
3. **NPU / ONNX 第二后端** —— llama.cpp 在 Windows NPU 上基本空白，而这条路只有 .NET 走得顺。
   目标是 GGUF + ONNX 双引擎统一调度，这是目前市面上没有的。
4. **可辩护的模型溯源** —— HF commit + OCI digest + license/provenance + gated 模型接受记录。

**NuGet 包的 Embedded / Client 双模式**是 Ollama 结构上给不了的，这是本项目最独特的一张牌：
同一套 API，既能进程内嵌入（单机桌面应用零外部依赖），也能连已运行的常驻服务（多应用共享）。

## 关键架构决策（源码级验证过，别推翻）

**Ollama 自己已经放弃了自研引擎。** 它现在是 Go 编排层 + llama.cpp 官方 `llama-server` 子进程（HTTP）：

- `ollama/CMakeLists.txt:39` — "GGML backend for inference is provided by llama-server"
- `ollama/llm/llama_server.go:1` — "wraps the llama-server binary as a subprocess"
- `ollama/runner/runner.go` — Go runner 只剩 `--imagegen-engine` / `--mlx-engine`
- `ollama/LLAMA_CPP_VERSION` — pin 上游 tag，构建时 FetchContent 拉源码 + 打 patch

它先自研 Go 引擎、再砍掉改成拉子进程。**我们没有理由重走它已走完并放弃的那一段。**

**为什么不用 LLamaSharp 当主力后端**（实测数据，2026-07）：

- v0.27.0（最新发布）pin llama.cpp `3f7c29d3` (2026-04-16)，上游 HEAD 已是 2026-07-24 → **落后约 3.3 个月**
- 对比 Ollama pin b10091 vs 上游 b10107 → **仅差数天**
- `llama-server` 的 router 模式、mtmd 多模态、built-in tools、chat template、Anthropic 兼容层
  **全部写在 `tools/server/` 里，binding 拿不到**
- 静态初始化后后端配置锁死，一个进程里无法在 CUDA/Vulkan/CPU 间切换——而调度器恰恰需要这个
- `include/llama.h` 84KB / 242 个 `LLAMA_API` 导出，上游日更，手工维护追不上是必然

LLamaSharp 只保留为**可选的 in-process 嵌入后端**，不做默认路径。

**分发策略**：llama.cpp 官方每天发布 Windows 预编译产物，按硬件下载即可，零 C++ 工具链：

```
llama-b10107-bin-win-cpu-x64.zip          17.4 MB
llama-b10107-bin-win-vulkan-x64.zip       31.9 MB
llama-b10107-bin-win-cuda-13.3-x64.zip   137.7 MB
llama-b10107-bin-win-cpu-arm64.zip        11.5 MB
（另有 hip-radeon / sycl / openvino / opencl-adreno）
```

## 参考资料地图

本机 `repos\` = `C:\Users\zrich\source\repos\`。

| 库 | 本地路径 | 远程 | 作用 / 为什么参考 |
|---|---|---|---|
| **ollama** ⭐ | `repos\ollama` | `ollama/ollama` | **首要架构参照**（MIT，Go）。控制平面的权威范本：`server/sched.go` 调度与显存记账、`server/routes.go` 全部 API 面、`manifest/` 内容寻址存储、`llm/llama_server.go` 子进程监管、`discover/` 硬件探测。注意它的 MIT 只覆盖代码，不覆盖模型权重与上游模型条款。 |
| **llama.cpp** ⭐ | `repos\llama.cpp` | `ggml-org/llama.cpp` | **推理内核 + worker 协议的权威**（MIT）。`tools/server/README.md` 是必读：router 模式、`/models*` 生命周期、`--sleep-idle-seconds`、slots/连续批处理、grammar、mtmd 多模态、OpenAI + Anthropic 端点。`include/llama.h` 是 C API 面。 |
| **ggml** | `repos\ggml` | `ggml-org/ggml` | 张量库本体与后端注册表；理解 `GGML_BACKEND_DL` 动态后端加载。 |
| **Sprout** | `repos\Sprout` | `Richasy/Sprout` | **本仓库的工程约定来源**：`.editorconfig`、`Directory.Build.props` 质量门禁、ADR 体例、skills/instructions 组织方式。 |

> 需要横向对照时（LocalAI / Jan / llama-swap / Docker Model Runner / RamaLama / Foundry Local），
> 优先派 explore/research agent 读远程仓库，不必都克隆到本机。

## 源码树规范

见 [`docs/source-tree.md`](docs/source-tree.md)。要点：

- `src/Rodel.Inference.Abstractions` —— 稳定 ABI 底座，**除 BCL 外零依赖**。加一个依赖会传染给每个下游。
- `src/Rodel.Inference.Core` —— 编排核心（模型仓库 CAS、调度器、worker 监管、daemon 发现）。
- `src/Rodel.Inference.Runtime.LlamaCpp` —— llama-server 后端驱动 + 产物解析。
- `src/Rodel.Inference` —— **面向 NuGet 消费者的门面包**：`InferenceEngine` 的 Embedded/Client 双模式，
  以及 `Microsoft.Extensions.AI` 的 `IChatClient` / `IEmbeddingGenerator` 适配。唯一允许引用具体后端的库。
- `src/Rodel.Inference.Server` —— ASP.NET Core 控制平面 + CLI 合一可执行文件（NativeAOT）。
- `src/Rodel.Inference.Tray` —— **第二个可执行文件** `rin-tray`：Windows 通知区域图标（NativeAOT，裸 Win32）。
  只依赖 `Core`，只观察 daemon、不拥有它。
- `website/` —— **面向用户的文档站**（fumadocs，中英双语）。与 `docs/` 分工明确：
  `docs/` 是给贡献者的工程记录（ADR / 源码树 / 调研），只用英文；`website/` 是给使用者的，双语。
- 按**子特征**分文件夹，不按 `Models/Services/Helpers` 这类技术性分类。
- 子文件夹下**命名空间保持扁平**（`Rodel.Inference.Core` 而非 `Rodel.Inference.Core.Store`）。

## 跨会话延续

本仓库的任务会跨会话推进，所以「怎么开局」和「怎么收尾」被固化成一对技能：

- **[`rodel-inference-startup`](.github/skills/rodel-inference-startup/SKILL.md)** —— 新会话开一块
  功能时执行的清单：worktree、绿基线、**实现 + issue 两条线的调研**、四项提交门禁、双语文档、
  合并后清理。**每次都跑完整流程，不要因为「这次很小」跳步** —— 最常被跳过的那几步（绿基线、
  读上游 issue、质疑设计是否成立），恰恰是历史上真正抓到缺陷的那几步。
- **[`rodel-inference-kickoff`](.github/skills/rodel-inference-kickoff/SKILL.md)** —— 本会话给
  下一个会话写开场白时用：给地图、给分叉、给倾向，**但不给已经查好的结论**（下个会话要从零查）。

两者是一对：kickoff 写简报，startup 是简报所指向的清单。

## 设计决策（ADR）

见 [`docs/decisions/`](docs/decisions/)（英文，地基决策的权威记录）。已有：

- [ADR 0001 — Foundation](docs/decisions/0001-foundation.md)：运行时基线、进程隔离红线、
  llama.cpp 消费方式、为什么不用 LLamaSharp、规范化事件流、契约分层、内容寻址存储
- [ADR 0002 — Model knowledge is fetched, not baked](docs/decisions/0002-model-knowledge.md)：
  二进制只放算法不放事实、结构化反噪声过滤、只报事实与适配度不做品味排名、
  可刷新索引、HF + ModelScope 双源、`rin` 命名
- [ADR 0003 — Fit is predicted here, enforced upstream](docs/decisions/0003-model-fit.md)：
  快速纯函数预测 vs 上游 `--fit` 权威执行、不加隐藏安全余量、GGUF 解析归后端而 planner 归 Core、
  用 worker 自报数据对账、通过 `--list-devices` 枚举设备、按每设备而非聚合预算、
  `--ctx-size` 是总量且并发不是省显存手段
- [ADR 0004 — The scheduler decides as data, and evicts by exiting](docs/decisions/0004-scheduler.md)：
  决策是纯函数、执行才有状态；请求驱动而非后台循环；准入用预测而驻留记账用实测且驻留模型不入预算；
  不设隐藏阈值且驱逐只在能改变结果时发生；忙的 worker 不是驱逐候选而是等它；驱逐顺序是全序；
  一个旋钮都不加；复用逐字段比较且排除 keep-alive；只在用户钉死参数时降一档重试一次；
  卸载即进程退出所以不轮询显存回收；崩溃重启有上限退避
- [ADR 0005 — The OpenAI surface is rendered, not proxied](docs/decisions/0005-openai-surface.md)：
  从规范事件流渲染而非透传 worker 的 SSE；翻译是序列上的函数所以字节可被快照钉死；
  tool-call 参数按片段转发且每个调用带真实 index；tools 必须真的下发且历史要能带 assistant 的 tool_calls；
  兼容性逐条按字面字节断言；用 relaxed JSON 编码器（默认编码器会把中文膨胀三倍）；
  默认只绑 loopback 且暴露时是拒绝而非警告；端口 11922 且不做半个 Ollama 面；daemon 只服务仓库里已有的模型
- [ADR 0006 — A worker's purpose is part of what it is](docs/decisions/0006-embeddings.md)：
  `--embeddings` 是限制而非开关，所以 purpose 进 `ModelLoadOptions` 且同一模型的 chat/embed 是两个驻留；
  `encoding_format: base64` 是必须项（openai-dotnet 每次都发）；批量按 worker 报的 index 排序而非到达顺序；
  token 数组输入拒绝而非近似；错误要带上 worker 自己的解释
- [ADR 0007 — Three protocols, and Ollama is not one of them](docs/decisions/0007-protocol-scope.md)：
  协议面固定为 OpenAI Chat Completions + OpenAI Responses + Anthropic Messages，**Ollama 原生面不是推迟
  而是彻底不做**；ADR 只加 Update 注记不改写历史、`docs/investigation/` 定点快照不动；规范事件流不因此
  简化，但已记下 Anthropic 的 `stop_sequence` 是 `InferenceFinishReason` 待补的一项
- [ADR 0008 — One API, two modes, and the mode is never a secret](docs/decisions/0008-dual-mode-sdk.md)：
  门面独立成包（`Core` 结构上装不下，因为 Embedded 必须构造具体后端），M.E.AI 适配并入同包（net10 上零
  额外依赖，且验收标准就是「一个包」）；Embedded 直接调度器、Client 把 SSE 解析**回规范事件流**，两条路径
  共用唯一翻译器，一致性由构造保证并有等价性测试钉死；端点优先级是一条有序列表且只试第一个候选，不设
  config 层；一条失败规则「显式必须应答、探测才回落」；`/health` 自报身份、daemon 写 discovery 文件且
  该文件从不被单独信任；bind→connect 转换发生在写入时；绝不替用户启动服务；模式可查可打印；
  工具调用参数在译器内按 call id 拼装并在终止事件处完成；门面不暴露加载选项
- [ADR 0009 — A Windows service is viable, and the measurement is the reason](docs/decisions/0009-windows-service.md)：
  **实测推翻了「session 0 够不到 GPU」这一通行说法**（RTX 4090 上 `SYSTEM` 5194 t/s、`LocalService`
  4545 t/s，交互式 5111 t/s），这正是 ollama 与 Foundry Local 都不做真服务的理由；因此以
  `LocalService` 最小权限运行而非 `LocalSystem`，模型库只读、运行时可写（写不进模型库就无法被诱导塞满磁盘）；
  加速器运行时探测并发布在 `/health`（空数组与 null 含义不同），且必须在 `StartAsync` 之后探测否则 1053；
  路径在安装时烧进服务命令行，复用最高优先级层而不新增机器级 config 层，漂移由 `doctor` 报出；
  发现文件移到 `%ProgramData%`（服务的 `%LOCALAPPDATA%` 在 ServiceProfiles 下，客户端根本读不到）；
  只有 `install`/`uninstall` 两个命令，卸载先停再删；`serve` 检查可读而非可写
- [ADR 0010 — An interactive run borrows the service, unless it pinned something](docs/decisions/0010-run-attach.md)：
  `rin run` 在「没钉选项 + 没给 `--local` + 服务通过握手 + 服务确实提供该模型」四条同时成立时 attach，
  否则走私有 worker，且**每种结果都打印原因**；钉了 `--ctx`/`--gpu-layers` 一律私有，因为其余两种做法
  分别是静默忽略（LM Studio #1463）和驱逐别人正在用的模型（ollama #8029/#8903），且**不做**「钉的值与
  驻留值比较」这种只为消歧而存在的规则，也不弹交互式选择；可用性**去问服务**而非比较路径（服务钉死在
  安装时的库上）；实测显存从 `/ps` 读回而非本地伪造（Jan #8517）；更正 ADR 0008 那条「attach 后拿不到
  plan/measured」的 deferred 注记——前两项是本地计算、第三项由 `/ps` 提供；可执行文件引用自家 NuGet 包，
  代价实测为 16.70 → 20.09 MB（+20%），换取不出现第二份读自家 SSE 的实现
- [ADR 0011 — The tray watches the daemon, and never owns it](docs/decisions/0011-tray-ownership.md)：
  托盘是**第二个可执行文件**（`rin.exe` 是 console 子系统，从 Explorer/启动项拉起会闪黑框；改成 WinExe 又会
  毁掉 CLI），实测 5.54 MB，装机 20.09 → 25.63 MB；UI 技术**实测排除** WinForms（`NETSDK1175` 直接构建失败）、
  WPF（`NETSDK1168`）、WinUI 3（没有通知区域 API）、Avalonia（约 15 MB，装机翻倍），落到裸 Win32 `LibraryImport`
  + `[UnmanagedCallersOnly]` WndProc；**托盘只观察和控制，绝不拥有 daemon**——ollama 的托盘拿 `ollama serve` 当
  子进程还会 `taskkill` 掉别人的（#3623/#2710 与 #14761 两个方向都被投诉），而 ADR 0008/0010 的整个立场是「一份
  驻留副本多方共享」，由此「daemon 是不是托盘起的」这条轴**整个消失**，退出从条件变成不变量；决策抽成纯函数
  `TrayStatePolicy`（5×3 全覆盖），图标只跟随 `DaemonPresence`（三值，因为「没人应答」和「有人应答但不是我们」
  解法不同）；启停服务弹一次 UAC（`ShellExecuteExW("runas", sc.exe)`，不新增 CLI 面）；开机启动默认关且读
  `StartupApproved` 让 Windows 有最终决定权（ollama #162 120 reactions、#8783→#14237、LM Studio #303）；图标 5 秒
  轮询、`/ps` 只在开菜单时拉；Shell 命令序列抽成 `ITrayShell` seam 用 recording fake 钉死精确 `NIM_*` 序列
  （借自 Sprout：回调窗口必须是顶层而非 `HWND_MESSAGE`，每次 `NIM_ADD` 后必须重选 `NIM_SETVERSION(4)`，稳定 GUID）；
  **真机验证推翻了一条已写好的规则**——「端口被占就禁用 Start」在服务装在别的端口时会给出自信而错误的解释，已删除
- [ADR 0012 — A backend payload is verified against the index, not against itself](docs/decisions/0012-payload-verification.md)：
  daemon 下载并**执行**上游预编译的 `llama-server.exe`，此前无任何校验；**实测**上游不发 `SHA256SUMS`、不签名
  （本机 `Get-AuthenticodeSignature` 报 `NotSigned`），但 GitHub release API 的 per-asset `digest` 字段**已填充**
  （连四个月前的 b8589 也有），且实测下载字节的 SHA-256 与之完全吻合；因此校验**索引**声明的哈希——归档来自
  CDN、digest 来自 `api.github.com`，是真正的第二信道，这也是 NuGet/pip/npm 的模型，而同 release 里的 checksum
  文件是同信道、价值有限；无 digest 则拒绝安装（沿用 `ModelDownloader` 已有规则，不新发明）；**边写边算哈希**
  而非事后再读一遍（ollama #1736，83 reactions「99% 卡住」）；**短传输与摘要不符是两个不同结论**且短传输优先，
  因为补救相反（ollama #941，46 reactions 且仍 open，整个提示只有一句 "download it again"）；拒绝后不留任何
  文件且校验在解压之前；解压后缺可执行文件归因于杀毒软件而非损坏（llama.cpp #15874、ollama #2519/#2648/#3745）；
  校验结果写入 `rin-payload.json` 并由 `rin doctor` 显示（不可观测的安全检查会静默失效，Foundry Local #906），
  旧 payload 报 `unknown` 而非 `unverified`；**拒绝**把 digest 钉进自己的二进制（Foundry Local 的做法，但上游日更）
- [ADR 0013 — A mirror is configured; a proxy is not](docs/decisions/0013-network-endpoints.md)：
  **代理和镜像是两个问题**——代理转发连接到某主机，镜像换掉主机；**实测** .NET 的裸 `HttpClient` 已经支持
  Windows 系统代理（含 PAC）、`HTTPS_PROXY`/`https_proxy` 两种大小写、`NO_PROXY`，而本仓库离开本机的
  `HttpClient` 都是裸的，**所以不加任何代理配置**（加了就是同一个问题两个答案）；真正缺的是**诊断**，
  `rin doctor` 报告当前生效的代理；**镜像才需要配置**，变量用 `HF_ENDPOINT`——那是 `huggingface_hub` 读的名字、
  用户机器上早就设好了，自创 `RODEL_INFERENCE_*` 等于给已有标准名的东西再起一个名；优先级沿用 `StorePaths` 的
  有序列表（`HF_ENDPOINT` > `config.json` > 官方 hub，每个有序对都测），配置文件层必须有，因为服务以
  `LocalService` 运行、看不到 shell 变量；来源随值一起打印（ollama #14347），且 `doctor` 的延迟**对着实际生效的
  端点**测；坏值在写入时拒绝、读取时跳过；**不给 ModelScope 做镜像设置**（它本就是 hub 不通时的去处）；
  **不提供跳过证书校验的开关**（企业 CA 在 Windows 证书存储里 .NET 自动信任，且下载两层都有摘要校验）；
  **D9 是发布后的更正**：原文写的「loopback 自动 bypass」是错的——.NET **没有**隐式 loopback 豁免，
  `HttpEnvironmentProxy` 只看 `NO_PROXY`；当初的实测设了 `https_proxy` 却去探 `http://` URL，量到的是
  scheme 不匹配而非豁免。设了 `HTTP_PROXY`/`ALL_PROXY` 后 `127.0.0.1` 是 `bypassed=False`，裸 client
  **连不上同机 daemon**、`UseProxy=false` 返回 200（对着真 daemon + 死端口代理实测）。所以本机客户端一律走
  `LoopbackHttp`（`UseProxy=false`），并**按地址判断**——用户显式指定的远端 endpoint 仍然走代理；
  **教训**：探代理行为时变量的 scheme 必须和 URL 的 scheme 一致，否则量到的是不匹配本身

产品规划见 [`docs/roadmap.md`](docs/roadmap.md)（能力分层、体验主张、M1–M6 里程碑）。

**ADR 编号在合并时领取**：开发期用占位符，合并时取当时 `main` 的 max+1，杜绝预留号段留下 gap。
