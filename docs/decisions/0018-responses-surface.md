# ADR 0018 — A protocol is rendered from the stream, and refused where it needs a memory

**Status.** Accepted.
**Date.** 2026-07-27.
**Scope.** `POST /v1/responses`: reading a Responses request, rendering the canonical event stream as
Responses events and as a complete `Response`, and deciding which of the surface's features this
daemon serves.

This is the third and last of the three protocol surfaces ADR 0007 fixed the scope to. With it, the
protocol face is complete: OpenAI Chat Completions and Embeddings (ADR 0005), Anthropic Messages
(ADR 0017), and OpenAI Responses here.

---

## Context

The Responses API differs from Chat Completions in a way that matters to a server rather than to a
client: it is **stateful by design**. `store` defaults to true on the hosted API, `previous_response_id`
continues a conversation the server remembers, `background: true` runs a request the caller comes
back for later, and `GET`/`DELETE /v1/responses/{id}` manage what was kept. A local daemon that keeps
nothing has to decide what to do with each of those.

Its wire shape is also stricter. A Responses stream is a sequence of typed events carrying
`sequence_number`, `output_index` and `content_index`, and the official SDK accumulators use the two
indices as **direct subscripts** into the response they are building. Getting an index wrong does not
degrade a client; it raises inside it.

Two upstream implementations exist and neither is a model to copy:

- **llama.cpp** converts a Responses request into a Chat Completions one
  (`server_chat_convert_responses_to_chatcmpl`, `server-chat.cpp:6`) and renders the Chat result
  back. Four fields the specification marks required — `sequence_number`, `output_index`,
  `content_index` and `logprobs` — therefore have nowhere to come from and are absent.
  `response.created` carries `{id, object, status}` and nothing else.
- **ollama** has a purpose-built converter (`openai/responses.go`) with a central sequence counter
  and the indices present, which is a better shape. But it reports `status: "completed"`
  unconditionally, routes raw thinking through `response.reasoning_summary_text.*` while also
  reporting it as `encrypted_content`, omits `name` from `function_call_arguments.done`, and accepts
  `previous_response_id` while doing nothing with it.

---

## Decisions

### D1. This surface is stateless, and says so out loud

`previous_response_id` is refused with 400. `background: true` is refused with 400. `store` is
accepted and has no effect.

**Rationale.** The alternative to refusing is what ollama does: accept `previous_response_id` and
drop the entire prior conversation with nothing said (ollama
[#9659](https://github.com/ollama/ollama/issues/9659), closed and then reopened when Codex CLI began
requiring real compliance). The model then answers a follow-up question having never seen the
question it follows.

The alternative to being stateless is what vLLM does, and it is worth recording what it cost, since
it is the only open-source server that built it. Three in-process dictionaries —
`response_store`, `msg_store`, `event_store` — with no eviction, no TTL and no external persistence,
annotated by their own authors:

```python
# serving.py:226-241
self.response_store: dict[str, ResponsesResponse] = {}
# HACK(woosuk): ... FIXME: ... may cause a memory leak since we never remove responses
self.msg_store: dict[str, list[ChatCompletionMessageParam]] = {}
# HACK(wuhang): ... FIXME: ... may cause a memory leak since we never remove events
self.event_store: dict[str, tuple[deque[StreamingResponsesResponse], asyncio.Event]] = {}
```

It is gated behind `VLLM_ENABLE_RESPONSES_API_STORE`, off by default, and a `store: true` request —
which is what every OpenAI client sends by default — is silently downgraded when it is off. There is
no `DELETE` route, so entries can only be added. Any multi-process deployment breaks
`previous_response_id` structurally, because the dictionary belongs to one process. And the
reconstruction has a confirmed defect: `construct_input_messages` walks the prior response's output
and processes `ResponseOutputMessage` only, so every `function_call` and `function_call_output` from
the previous turn is dropped (`utils.py:184-198`, vLLM
[#43244](https://github.com/vllm-project/vllm/issues/43244)) — multi-turn tool use, the main reason
anyone wants `previous_response_id`, is exactly what it loses.

The Agents SDK does not need it: `response.to_input_list()` carries the full history in `input`, so
the core agent loop works against a stateless server.

`store` is accepted rather than refused because it is a client default and refusing it would reject
ordinary traffic. It is **not** echoed, because `store` is a request-only field with no place on the
`Response` object — ollama invents the field and reports `false`. The consequence of ignoring it
surfaces where it matters and is legible there: as the refusal of a later `previous_response_id`.

**Trade-offs.** A client written against the hosted API's statefulness gets an error rather than a
degraded answer. That is the intended trade: the error names the remedy, and the degraded answer
would not be recognisable as one.

### D2. Indices are allocated when something is opened, never calculated

One `ItemSequencer` allocates `output_index` when an output item is opened and `content_index` when a
content part is opened, and the same sequencer drives both the streamed events and the `output` array
of the complete response.

**Rationale.** This is ADR 0017 D1 restated for a second protocol, and the reason is the same fact
about clients seen through different SDKs. The Python accumulator does
`snapshot.output[event.output_index]` and raises `IndexError`; the Node accumulator throws
`OpenAIError("missing output at index N")`. The specification defines a streamed index as a position
in the final `output` array, so the two shapes are one fact — computing them twice is how they come
to disagree, which is what happened to llama.cpp between its streaming and final paths in the
Anthropic case (ADR 0017 D1).

Item identifiers are derived from the response id (`msg_<id>_0`, `rs_<id>_0`, `fc_<id>_1`) rather
than randomised as both upstreams do. A random identifier makes the stream impossible to pin as bytes
and impossible to trace back to the response that produced it.

### D3. `response.created` is emitted before the first canonical event, not in reply to one

**Rationale.** Both accumulators refuse to start on anything else — the Python SDK raises
`RuntimeError("Expected to have received 'response.created' before ...")`, the Node SDK throws
`OpenAIError`. A worker that fails before it produces anything would otherwise open the stream with
`response.failed` and take the client's SDK down with it, turning a recoverable server error into a
client crash. By the time the renderer runs, the model is leased and the response id and model name
are known, so there is nothing to wait for.

### D4. Truncation is `incomplete`; cancellation never gets an invented event

`InferenceFinishReason.Length` renders `response.incomplete` with `status: "incomplete"` and
`incomplete_details.reason: "max_output_tokens"`. `Cancelled` renders `response.incomplete` too, with
`status: "cancelled"` and no details. The event name follows the status, not the reason.

**Rationale.** Reporting a truncated response as `completed` — which both upstreams do
unconditionally — makes the Node SDK parse the accumulated text believing the model finished, and it
throws `SyntaxError: Unterminated string in JSON` (openai-node
[#1839](https://github.com/openai/openai-node/issues/1839), fixed by
[#1852](https://github.com/openai/openai-node/pull/1852)).

Cancellation has no event of its own: the specification's union has none, and the Node accumulator
ends its switch in `assertNever` and throws `OpenAIError("Unhandled response stream event: ...")` for
anything unknown. The first draft here answered that by sending **nothing** and ending the stream,
which was wrong for the only case it could fire in — a worker reporting cancellation while the client
is still connected leaves that client waiting for a terminal event forever. `response.incomplete` is
the one lifecycle event whose name does not claim the response finished, and the `status` field
carries the truth. Deleting the special case also removed a branch.

There is a cost here and it was measured rather than reasoned about. The Python SDK's `stream()`
helper cannot settle an incomplete response: `get_final_response()` looks only for
`response.completed` and raises `RuntimeError: Didn't receive a 'response.completed' event.` The word
"incomplete" does not occur anywhere in `openai/lib/streaming/responses/_responses.py`. Reported
against a real daemon:

```
=== 5. truncation reports incomplete ===
status: incomplete
incomplete_details: IncompleteDetails(reason='max_output_tokens')
partial text: 'Rivers are among the most vital natural resources on Earth,'

=== 5b. the SDK's stream helper cannot settle an incomplete response ===
last event: response.incomplete
RuntimeError: Didn't receive a `response.completed` event.
```

The non-streaming path parses it correctly, so this is the helper's limitation and not the wire's.
The alternative — lying with `completed` to keep the helper happy — trades a legible SDK error for a
`SyntaxError` in a different SDK and a truncation nobody can detect. The documentation says which is
which.

### D5. A mid-stream failure is `response.failed`, not the bare `error` event

**Rationale.** Both events exist. `response.failed` carries the whole `Response` with `error`
populated and `status: "failed"`, and both accumulators settle their snapshot on a lifecycle event; a
bare `error` event carries no response to settle. One fact, one event.

Worth recording because the snapshot this work started from had the `error` event's discriminator
wrong: it is `"type": "error"`, not `"type": "response.error"` (verified in
`openai-python/src/openai/types/responses/response_error_event.py`, `type: Literal["error"]`). Not
emitting it means not depending on that.

### D6. What cannot be enforced is refused; what changes nothing is ignored

`tool_choice` accepts `auto` and `none` — `none` is honoured exactly, by withholding the tools from
the request — and refuses `required` and a named function. `text.format` accepts `text`,
`json_object` and `json_schema`, mapping onto the existing `OutputConstraint`, and refuses anything
else. An `input` item of an unknown type is refused, naming the type.

**Rationale.** The line is not "unsupported means refused"; it is **whether ignoring it changes the
output contract in a way the caller cannot detect**. A caller who sends `tool_choice: "required"` and
receives prose has no way to learn why. A caller who asks for `json_schema` and receives
unstructured text has a parser failure and no cause — which is ggml-org/llama.cpp
[#26145](https://github.com/ggml-org/llama.cpp/pull/26145), still open. Fields that do not change
what the model produces (`metadata`, `service_tier`, `prompt_cache_key`) are ignored like any unknown
field, on every surface here.

`reasoning` items sent back in `input` are accepted and dropped. `ChatMessage` has no slot for a
previous turn's raw thinking, and adding one for this surface would put a field in the canonical
contract that only one protocol can produce and only one can consume — the addition ADR 0007's own
note was corrected about. Nothing a local model needs is lost: the assistant's visible turn and its
tool calls are separate items and are carried. The Anthropic surface drops `thinking` blocks for the
same reason (ADR 0017).

### D7. `content_part.added` is emitted for reasoning, which llama.cpp does not do

**Rationale.** `response.reasoning_text.delta` carries a `content_index`, and the Node accumulator
subscripts `output.content[content_index]` on it and throws
`OpenAIError("missing content at index 0")` when nothing announced the part. llama.cpp goes straight
from `output_item.added` to `reasoning_text.delta`. The `part` union of `content_part.added` includes
`ReasoningText` precisely because the part is meant to be announced.

Raw thinking goes into the reasoning item's `content` array as `reasoning_text`, and `summary` is
present and empty. What a local model emits is its raw thinking, not a summary of it; ollama puts it
in `summary` **and** reports it as `encrypted_content`, which asserts two things about the text that
are not true.

---

## Consequences

The protocol face ADR 0007 scoped is complete, and the canonical event stream was not changed to get
there — no `InferenceEvent`, `InferenceRequest` or `InferenceFinishReason` member was added for this
surface. Three protocols now render from it, which is the strongest evidence so far that the seam is
in the right place.

Deferred, after reading both upstream implementations for things they serve and this one does not:
`input_image` and `input_file` items (llama.cpp maps the first and rejects the second; no surface
here serves multimodal input yet, and doing it on one surface only would make the daemon inconsistent
with itself), `reasoning.effort` (llama.cpp forwards it; `SamplingOptions` has no equivalent),
`parallel_tool_calls` as a request field, `include`, and `top_logprobs`. All are accepted and ignored
like any unknown field, because none of them changes the output contract in a way a caller cannot
see — which is the line D6 draws.

Verified against the official `openai` Python SDK 2.48.0 against a real daemon: non-streaming and
streaming, `get_final_response()`, reasoning as `reasoning_text`, a real tool call with `id` and
`call_id` distinct and arguments arriving as a parsed dict, a multi-turn `function_call_output` round
trip the model actually used, `json_schema` output parsed, all three refusals, and no `[DONE]`
anywhere on the wire. The AOT build serves the same route.
