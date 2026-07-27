> **临时文件，用完即删。** 这是 OpenAI Responses 协议面的开场白（handoff），只存在于
> `richasy/responses` 分支上，方便跨设备取用。**新会话开工前请先 `git rm KICKOFF.md`** ——
> 它不是仓库产物，绝不能进 `main`。
>
> 内容对应的调研快照在 `docs/investigation/responses-api-调研.md`（那份是正式产物，保留）。

---

继续 Rodel.Inference 未完成的功能：**OpenAI Responses 协议面**（`POST /v1/responses`，流式与非流式，
从规范事件流渲染）—— ADR 0007 钉死的三个协议面里的**最后一个**，区别于已完成的 OpenAI Chat
Completions + Embeddings（M2）和 Anthropic Messages（ADR 0017，PR #31）。做完这个，协议面就齐了。
照 rodel-inference-startup skill 的**收尾部分**走，始终中文回复（术语 English），所有提交物 English；
**先报方案再动手，别跳到写代码**。

【开局 —— 这次是"续"不是"新"】
**别新建 worktree**。续在 `C:\Users\anranzhang\source\repos\Rodel.Inference-responses`，
分支 `richasy/responses`，已推到 origin，当前 HEAD `b8ebee7`（基于 main @ 328661a）。
上面已有一个 commit：`docs/investigation/responses-api-调研.md`，**没有任何生产代码改动**。
所有 grep/view/edit/写文件一律用该 worktree 绝对路径 —— 相对路径会静默改到主 checkout。
主 checkout `C:\…\Rodel.Inference` 永远停在 main，别碰；目前没有并行 worktree。
先 `git fetch origin --prune`，再跑绿基线：build **0 警告 0 错误** + test **741 全绿**，之后再动文件。
本次会改 website，所以在该 worktree 的 `website/` 里单独 `npm install`。
**注意：本机 npm 走 packagefeedproxy.microsoft.io，元数据陈旧**，上一轮 `npm install
--no-package-lock --legacy-peer-deps` 因 `fumadocs-core@16.12.1` 解析不到而失败。再试一次；
仍不行就明确记为「本机无法验证」，**别为了让它过而改 package.json 或 lockfile**。
ADR 用占位 NNNN，合并时取 main 当时 max+1（现最高 **0017**）。

【已经做过的调研 —— 先读它，别从零重查】
`docs/investigation/responses-api-调研.md`（该分支上，中文定点快照）已经记了：官方
`openai/openai-openapi` 里**每种流式事件的 required 字段逐条抽取**、llama.cpp 与 ollama 两个实现的
形状与各自缺陷、按 reactions 排的 issue 失败案例（含链接），以及当时列的六个分叉与倾向。
**它是快照不是圣旨**：动手前抽查复核关键几条（尤其规范字段表和那条 `[DONE]` 的 issue），
发现与现状不符就以现状为准并更新那份快照。若要补搜，重点仍是 `openai/openai-python`、
`openai/openai-node`、`openai/codex`、`BerriAI/litellm`、`vllm-project/vllm`。

【地基（站在它上面，别重造）】
- `Rodel.Inference.Abstractions/InferenceEvent.cs` —— 规范事件流，三个协议面的唯一来源。**本次大概率
  不需要改它**；真要改先说明理由（上一轮就把一条"必须改 Abstractions"的待补项证伪了，见 ADR 0017 D2）。
- `Protocols/AnthropicMessagesTranslator.cs` —— **最近、最贴的形状参照**。它的 `BlockSequencer`
  把块 index 在"真正开块时"由计数器分配、绝不推算，并且流式与非流式**由同一个 sequencer 驱动**以保证
  两种形状不会分歧。Responses 的 `output_index` / `content_index` / `sequence_number` 是同一类问题。
- `Protocols/AnthropicDtos.cs` —— 源生成 JSON + relaxed encoder + `RawJson`/`RawJsonConverter`
  （AOT 下写原样 JSON 的既有解法）。
- `Protocols/ControlPlane.cs` —— `StreamAsync` 上一轮已泛化成"吃一串帧"，新协议面直接复用；
  `IsAuthorized` 已同时认 `x-api-key` 与 bearer；`/health` 的 `protocols` 数组要加一项。
- `Protocols/OpenAiError.cs` —— Responses 的错误就是 OpenAI 形状，**信封可复用**；但流内错误是
  `response.error` / `response.failed` 事件，不是那个 HTTP 信封。

【诉求】
1. `POST /v1/responses`，流式与非流式都要，从规范事件流渲染（**不要**学 llama.cpp 转成 Chat 再转回来）。
2. 完整事件序列：`response.created` → `.in_progress` → 每个 output item 的 `output_item.added` →
   （文本：`content_part.added` → `output_text.delta`* → `output_text.done` → `content_part.done`；
   工具：`function_call_arguments.delta`* → `.done`；推理：`reasoning_text.delta`* → `.done`）
   → `output_item.done` → `response.completed`。
3. **每个事件都要带规范列为 required 的全部字段** —— 包括 `sequence_number`（全程单调自增）、
   `output_index`、`content_index`，以及 `output_text.delta/done` 上的 `logprobs`（空数组也要发）。
   llama.cpp 这四个字段全缺，别照抄。
4. 工具调用：Responses 的 tool 定义是**扁平**的 `{"type":"function","name","parameters"}`，不是 Chat
   的嵌套；输出 item 的 `id` 与 `call_id` 是**两个不同的东西**；结果回传是 `input[]` 里的
   `function_call_output` item，不是 `tool` 角色消息。参数仍按增量下发。
5. `input` 既收纯字符串也收 item 数组（message / function_call / function_call_output / reasoning）；
   `instructions` 是**顶层字段**不是 message。
6. 取消传播：客户端断开后渲染器要停，别继续产帧（llama.cpp 的 Responses 端点就漏了这个，#19173）。
7. `/health` 的 `protocols` 加 `openai-responses`；`rin serve` 的 banner 与 `rin doctor` 跟着更新。
★ **两条最关键、必须各有确定性字面字节测试**：
   ★a **绝不发 `data: [DONE]`**。它在 Responses 流上不是"不规范"而是**致命**：Codex CLI 解析失败后
     静默结束会话、报成功但无输出（litellm#14846，16 reactions）。要有一条测试断言任何输入下的帧序列
     里都不出现 `[DONE]`，且流**必须**以 `response.completed` 结尾。
   ★b **截断必须报 `status: "incomplete"` + `incomplete_details.reason: "max_output_tokens"`**，
     不能报 `completed`（否则 Node SDK 抛 `SyntaxError: Unterminated string in JSON`，
     openai-node#1839→#1852）。把 `InferenceFinishReason` 到 `status` / `incomplete_details` 的映射
     逐条钉死 —— 这是本面版的"stop_reason 映射"。

（已知坑，别再踩一遍 —— 除本条外全部已在 `.github/instructions/pitfalls.instructions.md`）
- 每帧后必须 flush，并设 `X-Accel-Buffering: no`（`StreamAsync` 已经做了，别绕开它另写一份）。
- 序列化用 `JavaScriptEncoder.UnsafeRelaxedJsonEscaping`；别在 `JsonSerializerContext` 自己的 partial
  里声明读 `Default.Options` 的静态成员；minimal-API handler 别写成正好是 `RequestDelegate`。
- AOT：不许 `JsonSerializer.SerializeToElement`，写原样 JSON 用既有的 `RawJson`/`RawJsonConverter`；
  别声明 `JsonElement?` 属性（`SYSLIB1030`）。
- 取消要在渲染器内部检查，async iterator 不会自动观察自己的 `[EnumeratorCancellation]` token。

【调研（实现 + issue 两条线，快照之外的补充）】
读 `C:\Users\anranzhang\source\repos\llama.cpp\tools\server\` 的 `server-chat.cpp`
（`server_chat_convert_responses_to_chatcmpl`）与 `server-task.cpp`（`to_json_oaicompat_resp*`），
以及 `C:\Users\anranzhang\source\repos\ollama\openai\responses.go`（`ResponsesStreamConverter`）
**和它们各自的测试**（`llama.cpp/tools/server/tests/unit/test_compat_oai_responses.py`、
`ollama/openai/responses_test.go`）。issue 那条线快照里已有，**要补的是 vLLM 的有状态实现**
（它是唯一真做了 response store 的）—— 看它为此付出了什么。DO/DON'T 必须附 issue 链接。

【设计落点（候选，调研后自己定）】
`src/Rodel.Inference.Server/Protocols/ResponsesTranslator.cs` + `ResponsesDtos.cs`，与另外两面平级；
错误复用 `OpenAiError` 信封 + 新增流内 `response.error`/`response.failed` 渲染。

【分叉（快照里有当时的倾向，**决定权是你的**，综合后报推荐）】
① **有状态还是无状态**（`store` / `previous_response_id`）—— 快照倾向：无状态 + **显式拒绝**
   `previous_response_id`（400），`store` 照收但恒报 `false`。注意 Agents SDK 自带历史不需要它，
   而静默忽略（ollama 的做法）意味着模型丢掉整段前文却无提示。
② **推理映射** `reasoning_text.*`（写进 item 的 `content[]`）还是 `reasoning_summary_text.*`
   —— 快照倾向前者，因为我们的 `ReasoningDelta` 是原始思考不是摘要。
③ **`text.format` 结构化输出做不做** —— 快照倾向做（已有 `OutputConstraint`；静默忽略正是
   llama.cpp 至今开着的 #26145）。
④ **`/v1/responses/input_tokens` 与 `GET/DELETE /v1/responses/{id}`** —— 快照倾向都不做。
⑤ **`background: true`** —— 快照倾向拒绝。
⑥ **`Cancelled` 怎么收尾** —— 规范的事件联合里**没有** `response.cancelled`，别编一个。

【交付 + 门禁】
src + tests（含 ★a/★b 的字面字节快照、`sequence_number` 单调、必填字段齐全、index 连续、
多轮 `function_call_output` 回传、取消传播）+ website 中英双语页面（新开 `guide/responses`，
并更新 `guide/server`、`reference/cli` 与 `guide/index` 的协议面表述）+ pitfalls 条目（附 issue 链接）
+ ADR NNNN（协议面扩张是地基决策）。
门禁：`dotnet format --verify-no-changes` 退出 0 + build 0/0 + test 全绿 + 改了站点则
`npm run build`（装不上就明确记为未验证，别硬改依赖）+ AOT 冒烟（`dotnet publish` 后跑发布出的
`rin.exe`，并对 AOT 构建再打一次该路由）。
**另外：用官方 `openai` Python SDK 真机验证**（`client.responses.create` / `.stream`，含工具调用与
`get_final_response()`）—— 上一轮正是官方 Anthropic SDK 验证了单元测试看不见的东西。
本机已有模型 `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`，payload 也在。

完成前逐项自问「删掉它会坏什么」「是否重复了已有的东西」「有没有一条规则只为给它消歧而存在」，
该删就删 —— 尤其别为了 Responses 面往规范事件流里塞只有它用得上的字段。
