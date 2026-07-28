# KICKOFF — ONNX / NPU 第二后端（续做）

> **这是一份临时交接文档，不是长期产物。** 它存在的唯一目的，是让你在**带 NPU 的那台机器上**
> clone 完仓库后，把下面「开场白」整段贴进一个全新会话，接着把这块功能做完。
> ONNX 这条线全部合并后，**请删掉本文件**。

---

## 开场白（整段复制粘贴）

继续 Rodel.Inference 的 **ONNX / NPU 第二后端**。这不是从零开始：探测那一层已经做完并开了
PR #37（`richasy/onnx`），但**它只回答「这台机器能用什么跑 ONNX 模型」，一个模型都还没跑起来**。
你要做的是把剩下的做完：模型在 store 里的表示、pull、以及真正的推理路径。

照 `rodel-inference-startup` skill 开局，始终中文回复（术语 English），所有提交物 English；
**先报方案再动手，别跳到写代码**。

### 【这台机器就是关键变量】

之前所有开发都在一台**没有 NPU** 的机器（RTX 4090）上完成，因此整个设计被刻意做成
「所有硬件相关判断都是对一份 capture 的纯函数」。**你现在在的这台机器有 NPU**——这是第一次
能拿到真数据。所以第一件事不是写码，见 ★。

### 【开局】

```powershell
cd C:\Users\<you>\source\repos
git clone https://github.com/Richasy/Rodel.Inference.git
cd Rodel.Inference
git fetch origin --prune
git worktree add ..\Rodel.Inference-onnx richasy/onnx
cd ..\Rodel.Inference-onnx
```

- 主 checkout **永远停在 `main`**，别在上面开分支、别在上面改文件。
- 所有 grep / view / edit / 写文件**一律用 worktree 绝对路径**（`…\Rodel.Inference-onnx\…`）——
  相对路径会静默打到主 checkout 上。
- 先跑绿基线，再碰任何文件：`dotnet build Rodel.Inference.slnx`（0 warnings / 0 errors）+
  `dotnet test Rodel.Inference.slnx`（**872 全绿**，别加 `--nologo`）。之后任何失败就明确是你的。
- 改文档站要先 `cd website; npm install`（每棵 worktree 有自己的 `node_modules`）。
- ADR 用占位符：`docs/decisions/NNNN-onnx-npu-backend.md` 已存在且是占位号，**合并时**取当时
  `main` 的 max+1（现最高 **0021**）。别预留号段。
- **别直接 push 到 `main`**。PR #37 还开着，续做的提交推到同一分支或另开分支都行，先说清楚。

### 【地基（已落地，复用而不是重造）】

| 部件 | 位置 | 说明 |
|---|---|---|
| `Rodel.Inference.Payloads` | `src/Rodel.Inference.Payloads/` | 后端产物的下载 + 摘要校验 + 安装记录，**两个后端共用**。ADR 0012 的规则从这里生效，别再写第二份 |
| `OnnxProbe` / `EpSelector` | `src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/` | capture 数据模型 + **纯函数**的 EP 选择。硬件相关判断都必须走这条路 |
| `NpuDetection` / `NpuRegistry` | 同上 | 从 `ComputeAccelerator` 设备类读神经处理器（含驱动版本） |
| `OnnxPayloadStore` / `OnnxNativeLoader` | 同上 | ORT 产物安装；`AddDllDirectory` 让 AOT 二进制从独立目录加载原生库 |
| `ProbeCommand` | `src/Rodel.Inference.Server/Commands/` | `rin probe`，以及把自己拉起来当探测子进程的 `--onnx-probe-worker` |
| `IInferenceRuntime` / `IInferenceWorker` | `src/Rodel.Inference.Abstractions/` | **本次的核心缝**。ONNX 侧至今**还没有**实现它——这是最大的缺口 |
| `ModelScheduler` / `SchedulerPolicy` | `src/Rodel.Inference.Core/Scheduling/` | 准入、驱逐、keep-alive、复用谓词、崩溃退避。**目前只持有单个 runtime**，要支持两个 |
| `ModelStore` / `ModelManifest` / `SplitModel` | `src/Rodel.Inference.Core/Store/` | 内容寻址存储；`SplitModel` 已经在用 hard link 把 CAS blob「呈现」成 loader 要的文件名 |
| canonical `InferenceEvent` 流 | `src/Rodel.Inference.Abstractions/` | 五个协议面都从它渲染。**ONNX worker 必须产出同一条流**，否则协议面要写第二遍 |

**本次要补的缺口**：`IInferenceRuntime` 的第二个实现（探测已具备，加载/推理/调度尚无），
以及 ONNX 模型在 store 里的表示。

### 【诉求】

1. **★ 先把这台机器的真实 capture 拿到手，再写任何码。**
   ```powershell
   dotnet run --project src\Rodel.Inference.Server -- probe --install
   dotnet run --project src\Rodel.Inference.Server -- probe --json
   ```
   把 JSON 完整贴出来，然后**变成一份测试 fixture**，并据此检查现有断言是否说谎。
   已知这一步大概率会推翻东西——ADR 的 Consequences 段落里预写了预期会暴露什么，**先读它，
   再看真实输出，逐条对照**。凡是与真机不符的，改代码、改测试、改 ADR，不要改成"看起来对"。
   **这条必须落成确定性测试**：给定这份真实 capture，选出的 EP / 给出的结论是什么。

2. **厂商 execution provider 怎么拿到**。现在只装裸 ORT，它**不含任何厂商 EP**，所以这台机器
   多半会报 `NpuPresentButUnusable`。这是 ADR 里明确记着的未决问题，需要你调研后定。

3. **ONNX 模型在 store 里的表示**：它不是一个文件，是一**组**文件。要能被 pull、被校验、
   被 `rin list` / `rin ps` 认出来。

4. **推理路径**：chat（流式 + 非流式）。**embedding / rerank 已决定推迟**（ADR 有理由），别顺手做。

5. **调度共存**：两种 runtime 的设备预算、准入、驱逐要在同一个 scheduler 里说得通。

6. **进程隔离红线不许破**，**AOT 门禁不许破**。

### 【已知坑（别重新踩）】

- **进程隔离对 ONNX 是硬需求**：`OnnxRuntimeGenAI` 是进程内库，原生崩溃会**直接终止 .NET 进程**
  （不可 catch）。`rin probe` 已经用「把自己拉起来当子进程」的方式解决，推理路径照抄这个形状。
- **卸载必须是进程退出**：`Dispose()` 后 NPU 内存有残留，第二次加载翻倍、第三次抛异常。
  与 llama.cpp 那边 `--sleep-idle-seconds` 的结论同形。
- **NPU 会被别人独占**：Windows 自己的 `WorkloadsSessionHost` 闲置几分钟后会占住 NPU。
  GPU 上不会发生这种事，别按 GPU 的心智模型设计。
- **别相信厂商的 steering 选项被真的听进去了**（上游有多个"设了没效果"的 issue）；也别相信
  上下文长度设置在 NPU 上生效。查证，别假设。
- **别为没见过的硬件编造 fixture**。上一轮就是编了一个高通的 ID，测试全绿、真机会挂。
  现在你有真机——**所有 fixture 用真实抓取的值**。
- `dotnet test` 不要加 `--nologo`（会报「零个测试」+ exit 5）。
- `dotnet publish` 别在命令行传 `-p:PublishAot=true`（`-p:` 是全局属性）。
- AOT publish 前把 `vswhere.exe` 放进 PATH，否则只有最后 link 阶段失败。
- daemon 在跑会锁住 `rin.exe`，构建报 `MSB3027`。先停。
- **`win-arm64` 的 AOT publish 从来没跑过**。如果这台是 ARM64 机器，这是必须补的一项。
- 更多见 `.github/instructions/pitfalls.instructions.md` 的
  「A second backend, and hardware nobody testing owns」一节。

### 【调研先行（实现 + issue 两条线，都要）】

**实现侧**：`microsoft/onnxruntime-genai` 的 C# API 面与 `genai_config.json`、
`microsoft/Foundry-Local`（同形产品，当反面教材读）、`qualcomm/GenieX`（高通自家的本地 LLM 运行器）；
本机 `repos\ollama` 看它怎么在一个编排层下面挂多种引擎，`repos\llama.cpp` 看 worker 协议。

**issue 侧（最常被跳过，也最常抓到东西）**：按 reactions 排序搜，**读失败不读功能请求**。
至少覆盖：模型目录/变体下载、NPU 内存与 OOM、EP 注册与版本匹配、长时间推理崩溃、
上下文长度限制。跨 `microsoft/Foundry-Local`、`microsoft/onnxruntime-genai`、
`microsoft/onnxruntime`、`qualcomm/GenieX`。

```powershell
$h = @{ 'User-Agent' = 'ps'; 'Accept' = 'application/vnd.github+json' }
$q = 'repo:microsoft/Foundry-Local <topic> in:title'
$u = "https://api.github.com/search/issues?q=$([uri]::EscapeDataString($q))&sort=reactions&order=desc&per_page=10"
(Invoke-RestMethod $u -Headers $h).items |
  ForEach-Object { '[{0}] {1}+ #{2} {3}' -f $_.state, $_.reactions.total_count, $_.number, $_.title }
```

**综合出我们自己的方案，把分叉逐条列出来给推荐，报告确认后再写码。**
写进 DO/DON'T 的每一条**必须附 issue 链接**，且**编号要自己用 API 核实**（上一轮 sub-agent 报过
存在但描述不符的条目）。

### 【设计落点（候选方向，调研后定）】

`Runtime.OnnxRuntimeGenAI` 加 `IInferenceRuntime` 实现与 worker；`Core` 的 store 与 scheduler 改动
（**倾向改得越少越好**——如果 ONNX 迫使调度器加特例，多半是抽象没对齐）；`Server` 的 worker 承载。
**`Abstractions` 每动一处都要问**：这是两个 runtime 都需要，还是 ONNX 的实现细节泄漏到公共契约上？

### 【分叉（综合调研后报推荐，决定权是你的）】

① **厂商 EP 从哪来**。已知：GitHub release 归档不含厂商 EP；NuGet 的 QNN 包自带完整栈但拿不到
   可校验摘要，ADR 0012 不满足；Windows ML 走 Windows Update 交付（正是 Foundry-Local 头号故障）。
   三条路各有代价，**这是最要紧的一条**，需要实测后定。

② **worker 和控制平面之间说什么**。llama.cpp 那边是现成 HTTP server，ONNX 没有。
   候选：(a) worker 里起最小 HTTP；(b) stdio 上跑私有协议直接产出 canonical `InferenceEvent`。
   **倾向 (b)**，但要权衡可调试性。

③ **模型在 store 里怎么表示**。ONNX 是一个目录，且外部权重文件按相对文件名引用。
   **倾向复用现有 manifest 多 layer + `SplitModel` 那套 hard link 呈现**，不新建第二种存储。

④ **模型引用怎么写**。GGUF 是 `hf:owner/repo:quant`，ONNX 仓库常把多个变体放在不同子目录。
   这是用户可见的命名，**必须先读上游 issue 再定**。

⑤ **scheduler 怎么容纳两个 runtime**。倾向按模型解析到 runtime，设备命名各自加前缀，
   预算仍按每设备记账（ADR 0003 已是这个立场）。

⑥ **拆几个 PR**。倾向：真机 fixture + 修正（小而快，先合）→ 存储与 pull → 推理与调度。

### 【交付 + 门禁】

`src` + tests + `website/` **中英双语**页面 + `.github/instructions/pitfalls.instructions.md` 补充
（每条附 issue 链接）+ ADR 更新。门禁四件套，**每次 commit 前**全绿：
`dotnet format Rodel.Inference.slnx --verify-no-changes`（检查 exit code）→ `dotnet build`
（0 warnings / 0 errors）→ `dotnet test` → 改了站点则 `npm run build`。
可执行文件改了就跑 AOT publish smoke。
文档里每一段 console 输出**必须来自真实运行**——你现在有真机，没有借口编造。

### 【收尾自审】

完成前逐项自问：**删掉它会坏什么？**（答案若是「多打一行字」就删）它是否重复了已有的东西？
是否存在一条只为给它消歧而存在的规则？——该删就删，哪怕是一小时前刚合并的。
上一轮的自审删掉了三样东西、抓出四个真缺陷（其中一个会让高通设备被判成 Unknown），**自审不是走过场**。

---

## 给人看的现状速查（不用贴进会话）

- **PR #37** `richasy/onnx` — 开着，未合并。5 个 commit，53 文件。
- **门禁状态**：format 0 / build 0-0 / **872 tests** / website 构建通过 / AOT 干净。
- **做完了**：共享 payload 层、NPU 探测、EP 选择（纯函数）、`rin probe`（含 `--json` / `--install`）、
  `rin doctor` 的一行摘要、双语 `npu` 文档页、ADR 草稿。
- **没做**：模型存储表示、pull、推理、多 runtime 调度、厂商 EP 获取、`win-arm64` AOT。
- **已由用户拍板**：chat 优先（embedding/rerank 推迟）；llama.cpp 的 OpenVINO 路线不纳入本次。
