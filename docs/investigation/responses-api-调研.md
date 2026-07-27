# Responses API 调研（2026-07-27 快照）

> 定点记录，不随代码更新。所有数据均为当日实测：官方 OpenAPI 规范逐字段抽取、两个上游实现源码阅读、
> GitHub issue API 检索。**这份快照是为了让下一次会话不必重查，但结论仍应抽查复核。**
>
> **实现时的复核结论（2026-07-27 同日，写在原文之上、不改原文）**：抽查发现本快照有三条与规范现状
> 不符，已在下面对应位置以「⚠️ 更正」标出。三条都是靠复核抓到的，不是靠想出来的。

本次任务：给 Rodel.Inference 加 `POST /v1/responses`（ADR 0007 三个协议面里的最后一个）。
分支 `richasy/responses`，基线 `main` @ 328661a，绿基线 build 0/0 + test **741**。

---

## 1. 官方规范的必填字段（唯一权威）

来源：`openai/openai-openapi` 仓库 `openapi.yaml`（当日 83,537 行）。逐个事件抽取 `required` 数组：

| 事件 | required |
|---|---|
| `response.created` / `.in_progress` / `.completed` / `.incomplete` / `.failed` / `.queued` | `type`, `response`, `sequence_number` |
| `response.output_item.added` / `.done` | `type`, `output_index`, `item`, `sequence_number` |
| `response.content_part.added` / `.done` | `type`, `item_id`, `output_index`, `content_index`, `part`, `sequence_number` |
| `response.output_text.delta` | `type`, `item_id`, `output_index`, `content_index`, `delta`, `sequence_number`, **`logprobs`** |
| `response.output_text.done` | `type`, `item_id`, `output_index`, `content_index`, `text`, `sequence_number`, `logprobs` |
| `response.function_call_arguments.delta` | `type`, `item_id`, `output_index`, `delta`, `sequence_number` |
| `response.function_call_arguments.done` | `type`, `item_id`, `name`, `output_index`, `arguments`, `sequence_number` |
| `response.reasoning_text.delta` | `type`, `item_id`, `output_index`, `content_index`, `delta`, `sequence_number` |
| `response.reasoning_text.done` | `type`, `item_id`, `output_index`, `content_index`, `text`, `sequence_number` |
| `response.reasoning_summary_part.added` / `.done` | `type`, `item_id`, `output_index`, `summary_index`, `part`, `sequence_number` |
| `response.error` | `type`, `code`, `message`, `param`, `sequence_number` |

> ⚠️ **更正 1**：该事件的 `type` 字面量是 **`"error"`**，不是 `"response.error"`。实测
> `openai/openai-python` 的 `src/openai/types/responses/response_error_event.py`：
> `type: Literal["error"]`，openai-node 的 `ResponseErrorEvent` 同样是 `type: 'error'`。
> 表格里那一列写的是事件名而非 `type` 值，照抄会写错判别字段。

其他要点：

- `Response.status` 枚举：`completed` / `failed` / `in_progress` / `cancelled` / `queued` / `incomplete`。
  **事件联合里没有 `response.cancelled`** —— 取消不能自己编一个事件出来。
- `CreateModelResponseProperties.required` 只有 `input`（**`model` 不在 required 里**，但本地服务必须要）。

> ⚠️ **更正 2**：现在的规范里 `CreateResponse` **一个 required 字段都没有**，`input` 也不再是必填
> （`response_create_params.py` 是 `total=False`，`input` 与 `model` 都没有 `Required[...]` 包裹）。
> 大概是因为 `previous_response_id` / `conversation` / `prompt` 都能替代 `input`。本服务仍然自行要求
> `model` 与 `input`：三种替代品这里一个都不提供。

- `truncation` 在 `CreateResponse` 里已标 **deprecated**。
- `instructions` 是顶层字段，规范原话：与 `previous_response_id` 同用时，上一轮的 instructions **不会**被带过来。
- 流式事件既有 SSE `event:` 名，data 里也有相同的 `type`。

> ⚠️ **更正 3**：`store` **不是 `Response` 对象上的字段**，它只存在于请求侧。所以 §5 分叉 ① 里
> 「`store` 照收但恒报 `false`」这半句无处落地 —— ollama 是自己发明了这个字段。收下并忽略即可，
> 什么都不用回显。
>
> 另有三条快照没覆盖、但实现时必须知道的（详见 ADR）：两个官方 SDK 的累加器都**硬性要求首个事件是
> `response.created`**；`response.completed` 的 `output` 为 `null` 会让 openai-python 的
> `parse_response` 抛 `TypeError`（#3459）；`response.reasoning_text.delta` 之前必须先发一个带
> `reasoning_text` part 的 `content_part.added`，否则 Node 累加器抛
> `OpenAIError("missing content at index 0")`。

---

## 2. llama.cpp 的实现（`tools/server`，PR #18486）

请求侧 `server_chat_convert_responses_to_chatcmpl`（`server-chat.cpp:6`）：转成 Chat Completions 再渲染回来。

- `server-chat.cpp:10` —— **显式拒绝** `previous_response_id`，抛
  `"llama.cpp does not support 'previous_response_id'."`
- `input` 支持 string 与 item 数组；item 类型覆盖 input_message / output_message / function_call /
  function_call_output / reasoning，其余 `throw "Cannot determine type of 'item'"`
- `input_file` 明确拒绝；`input_image` 转成 `image_url`
- `merge_prev` 逻辑：连续 assistant 项会被合并进上一条消息

响应侧 `to_json_oaicompat_resp`（`server-task.cpp:556`）/ `to_json_oaicompat_resp_stream`（`:627`）/
partial 的 `to_json_oaicompat_resp`（`:1194`）：

**实测缺失四个规范必填字段** —— `sequence_number`、`output_index`、`content_index`、`logprobs`
一个都不发；`response.created` 的 payload 只有 `{id, object, status}` 三个字段。
按 openai-python ≥ 1.97.1 的 Pydantic 模型，这条流会直接 `ValidationError`（见 §4）。

id 前缀约定（可参考）：reasoning 用 `rs_`、message 用 `msg_`、function call 用 `fc_`，
而 `call_id` 是 `call_` + 同一个 id。

---

## 3. ollama 的实现（`openai/responses.go`）

比 llama.cpp 完整得多，**是更好的形状参照**：

- `newEvent`（`:916`）给每个事件统一写 `type` + `sequence_number` 并自增 —— 计数器集中在一处
- `output_index` / `content_index` / `summary_index` 都在，状态机字段见 `ResponsesStreamConverter`（`:889`）
- 有 `response.function_call_arguments.done`（llama.cpp 没有）
- 响应里 `store: false`、`previous_response_id: nil`、`max_tool_calls: nil`、`service_tier: "default"`

**但它把 `previous_response_id` 静默忽略**（只在响应里回 null，从不拒绝）。
推理走 `response.reasoning_summary_text.delta` + `summary_index: 0`，即把模型原始思考当作「摘要」。

---

## 4. Issue 检索（读失败案例，不读功能请求）

| # | 反应 | 状态 | 实际坏了什么 |
|---|---|---|---|
| [litellm#14846](https://github.com/BerriAI/litellm/issues/14846) | 16 | closed | **`data: [DONE]` 是致命的**。Codex CLI 报 `Failed to parse SSE event: expected value at line 1 column 2, data: [DONE]`，随后**静默结束会话**，`last_agent_message: None` —— 没报错、没输出、工具一个没跑。同一条 issue 里还有第二个坑：Responses 的 tool 定义是**扁平**的 `{"type":"function","name","parameters"}`，按 Chat 的嵌套形状（`tools[i].function.name`）去读会得到 `Missing required parameter: 'tools[0].name'` |
| [openai-python#2489](https://github.com/openai/openai-python/issues/2489) | 11 | open | SDK 1.97.1 把 `logprobs` 变成 `ResponseTextDeltaEvent` 的**必填**字段，不发它的第三方服务端全部 `ValidationError`。1.96.1 还是好的。错误 dump 里能看到第三方服务端**已经在发** `sequence_number` |
| [openai-node#1839→#1852](https://github.com/openai/openai-node/pull/1852) | — | merged | 截断响应若报 `status:"completed"`，Node SDK 会抛 `SyntaxError: Unterminated string in JSON`。正确形状是 `status:"incomplete"` + `incomplete_details.reason:"max_output_tokens"` |
| [openai-node#1681](https://github.com/openai/openai-node/pull/1681) | — | merged | Node SDK 的 `finalResponse().output_text` 是**从 `response.completed` 的 `output[]` 里重建的**，所以那个终止事件的 payload 必须完整填好，否则拿到 null |
| [openai-python#2561](https://github.com/openai/openai-python/issues/2561) | 6 | open | `reasoning` item 回传时必须紧跟一个非 reasoning item，否则 `Item 'rs_...' of type 'reasoning' was provided without its required following item` |
| [llama.cpp#26145](https://github.com/ggml-org/llama.cpp/pull/26145) | 0 | open | **静默忽略 `text.format`** —— 客户端要结构化输出，拿到的是非结构化文本且毫无提示 |
| [llama.cpp#19173](https://github.com/ggml-org/llama.cpp/issues/19173) | 0 | open | Responses 端点**客户端断开后不取消生成**（Chat 端点会），PR #18486 引入 |
| [litellm#26395](https://github.com/BerriAI/litellm/issues/26395) | 25 | closed | 多轮里把 `reasoning_content` 剥掉导致 400。同理适用：`input[]` 里传进来的 reasoning item 必须原样转给模型 |

**否定结果（同样是结论）**：

- Agents SDK 用 `response.to_input_list()` 自带完整历史，**核心 agent 循环不依赖 `previous_response_id`**
- 没有找到任何 issue 显示 `sequence_number` 乱序会让客户端失败 —— SDK 用它排序而非校验
- 没有找到 issue 显示 SSE `event:` 命名行是必需的 —— 客户端按 data 里的 `type` 工作
- `background: true`、`service_tier`、`prompt_cache_key` 在三个仓库都没搜到失败案例
- LM Studio 无 `/v1/responses` 相关 issue，无法确认它是否实现

---

## 5. 当时的分叉与倾向（未定，等下一轮拍板）

| # | 分叉 | 当时倾向 | 理由 |
|---|---|---|---|
| ① | 有状态 vs 无状态 | **无状态 + 显式拒绝 `previous_response_id`（400）**，`store` 照收但恒报 `false` | 静默忽略 = 模型丢掉整段前文却无提示（ollama 的做法）；有状态要引入会话存储 + `GET/DELETE /v1/responses/{id}` 一整套 CRUD，是另一块功能 |
| ② | 推理映射 | `response.reasoning_text.*` 写进 item 的 `content[]` | 我们的 `ReasoningDelta` 是**原始**思考文本不是摘要；ollama 塞进 `summary[]` 等于声称它是摘要。代价：只读 `summary` 的客户端看不到 |
| ③ | `text.format` 结构化输出 | **做** | 已有 `OutputConstraint`，映射几行；静默忽略正是 llama.cpp 至今开着的 #26145 |
| ④ | `/v1/responses/input_tokens`、`GET/DELETE /v1/responses/{id}` | **都不做** | 前者没有 tokenizer 面（同 Anthropic 的 `count_tokens`）；后者需要 ① 的会话存储 |
| ⑤ | `background: true` | **拒绝** | 它承诺「先返回、后台跑、之后来取」，而我们没有「取」的地方 |
| ⑥ | `Cancelled` 收尾 | 流式：停止渲染、不发终止事件；非流式：`status: "cancelled"` | 规范事件联合里没有 `response.cancelled`，不能编 |

> **拍板结果（实现时）**：六条倾向全部采纳，仅 ① 的后半句按更正 3 调整为「`store` 照收但**不回显**」。
> 另外补了一条快照没列的分叉：`tool_choice` 接受 `auto` 与 `none`（`none` 靠不下发 tools 精确兑现），
> `required` 与指定函数一律 400 拒绝 —— 理由与 ③ 同源。
>
> 关于 ①，本轮补查了 vLLM 这个唯一真做了 response store 的实现，代价是三个无淘汰的进程内字典
> （作者自己标了 `HACK`/`FIXME`/"memory leak"）、一个默认关闭的环境变量、没有 `DELETE` 路由、
> 多进程部署结构性失效，以及 `previous_response_id` 重建上下文时把上一轮**所有 function_call 全丢掉**
> （[vLLM#43244](https://github.com/vllm-project/vllm/issues/43244)）—— 正好丢掉了想要它的唯一理由。

---

## 6. 与本仓库既有代码的关系

- 渲染仍然从规范事件流出发（ADR 0001 D5 / 0005 / 0017），**不要**学 llama.cpp 转成 Chat 再转回来
- `Protocols/AnthropicMessagesTranslator.cs` 的 `BlockSequencer` 是最近的形状参照：
  index 在**真正开块时**由计数器分配，绝不推算 —— Responses 的 `output_index` / `content_index` /
  `sequence_number` 是同一类问题
- `ControlPlane.StreamAsync` 已被泛化成「吃一串帧」，新协议面直接复用
- 错误信封可复用 `OpenAiError`（Responses 用的就是 OpenAI 形状），但**流内**错误要用
  `response.error` / `response.failed` 事件，且**绝不能**发 `[DONE]`
- `/health` 的 `protocols` 数组要加 `openai-responses`
