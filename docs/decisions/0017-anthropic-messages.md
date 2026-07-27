# ADR 0017 — The Anthropic surface is rendered too, and it does not guess

- **Status:** Accepted
- **Date:** 2026-07-27
- **Context:** ADR 0007 fixed the protocol set at OpenAI Chat Completions, OpenAI Responses and
  Anthropic Messages. Only the first exists. This adds the second of the three: `POST /v1/messages`,
  streaming and complete. The two upstream projects this repository reads both ship an
  Anthropic-compatible route, and both disagree with the published specification — in opposite
  directions — which is what made the specification, rather than either implementation, the source.

---

## D0 — A second rendering of the canonical stream, not a translation of the OpenAI route

**Decision.** `AnthropicMessagesTranslator` reads an Anthropic request into `InferenceRequest` and
renders `InferenceEvent` into Anthropic SSE. It shares nothing with `OpenAiChatTranslator` except the
canonical types on both sides.

**Rationale.** llama.cpp takes the other road: `server_chat_convert_anthropic_to_oai`
(`tools/server/server-chat.cpp:334`) rewrites the request into an OpenAI Chat Completions request,
and the response is rendered back out of the OpenAI result. That makes every Anthropic behaviour a
function of what survives a round trip through a second wire format — and the losses are visible in
their own code. `tool_choice: {"type":"tool","name":"x"}` becomes `"required"`, which is a different
instruction; `thinking.budget_tokens` becomes a field the OpenAI path does not read.

The canonical stream exists precisely so that a protocol does not have to be expressed in another
protocol's terms (ADR 0001 D5). Using it is cheaper here than the conversion would be, because both
directions are already defined.

**Trade-offs.** Two renderers to keep correct rather than one plus a converter. The mitigation is
that they are fed by the same events, so a behaviour that must be identical — incremental tool
arguments, tool-call finish reasons, cancellation — is identical by construction rather than by
review.

---

## D1 — Block indices are allocated when a block opens, and the streamed index *is* the final index

**Decision.** One `BlockSequencer` assigns `index` from a counter incremented at the moment a block
is actually opened. The streaming path renders its transitions; the non-streaming path reads its
accumulated blocks. Neither computes an index from which kinds of block the response contains.

**Rationale.** The SDKs use `index` as a **direct subscript** into the message they are accumulating
(`anthropic/lib/streaming/_messages.py:465`), so a skipped index is not a cosmetic problem — it
raises `IndexError` inside the client. jundot/omlx [#1353](https://github.com/jundot/omlx/issues/1353)
is exactly that: a server reserved index 1 for a text block, the model went from thinking straight to
a tool call, and the tool block arrived as index 2. anthropics/anthropic-sdk-python
[#1192](https://github.com/anthropics/anthropic-sdk-python/issues/1192) is the same crash filed
against the SDK.

llama.cpp derives the index — `(has_thinking?1:0) + (has_text?1:0) + tool_call_index`
(`server-task.cpp:908`) — and the inputs are not the same in both of its paths: the streaming path
uses `text_started`, the final flush uses `has_text`. A counter cannot express that class of bug.

The specification also states that a streamed block's index "corresponds to its index in the final
Message `content` array". That makes the two shapes one fact, so producing them from two algorithms
is the defect the sentence warns about; a test asserts they agree.

**Trade-offs.** The sequencer is a small state machine rather than a pair of straight-line renderers.
That is the cost of the two shapes being unable to disagree.

---

## D2 — `stop_reason` is total and pinned, and `stop_sequence` is never claimed

**Decision.** Map `Stop → end_turn`, `Length → max_tokens`, `ToolCalls → tool_use`, any reason at all
with a tool block → `tool_use`, and `Cancelled → null`. Always emit `stop_sequence`, always as
`null`. Never emit `stop_reason: "stop_sequence"`. **Leave `InferenceFinishReason` unchanged**, which
supersedes the note in ADR 0007 D2 that said this adapter would need a canonical addition.

**Rationale.** Three measurements decided it.

The backend cannot report it. llama-server's OpenAI chat surface returns `"stop"` for an
end-of-sequence token and for a matched stop string alike (`server-task.cpp:493`), and the `stop`
parameter is documented as "generation stops when one is produced, and the string is **not included
in the output**" (`server-schema.cpp:483`). So neither *which* sequence fired nor *whether* one fired
reaches this process, and it cannot be recovered from the text either. The one channel that carries
`stop_type` and `stopping_word` is `"verbose": true`, which attaches `to_json_non_oaicompat()` to the
response — including the entire detokenized prompt (`server-context.cpp:2096`). Paying a full prompt
echo per request to learn one string is not a trade worth making.

Neither upstream is self-consistent, and their failures are mirror images. llama.cpp fills the
`stop_sequence` field but never emits `"stop_sequence"` as a reason — its own test asserts
`stop_reason in ["end_turn", "max_tokens"]`. ollama emits `"stop_sequence"` from the `default` branch
of `mapStopReason` (`anthropic/anthropic.go:709`), so a **closed connection** is reported as a stop
sequence firing, while the field is never assigned and carries `omitempty`, so the string is absent
rather than null — and its documentation lists three values the code can emit four of.

Nothing is recorded as breaking on an absent `stop_sequence` string. A search of the SDK trackers
found no case of a client failing because the field was empty when the reason was `stop_sequence`.

So the addition ADR 0007 anticipated would have been an enum member and a canonical field that no
backend can populate honestly and no client is known to need — the shape `AGENTS.md` tells us to
delete rather than defend. What is delivered instead is stronger than either upstream: a total map,
pinned byte for byte, with the field always present and never asserting something that did not
happen.

`Cancelled → null` rather than a word. Anthropic has no vocabulary for "the caller went away", every
available value asserts something false, and `stop_reason` is nullable precisely because a message
can lack one. Reporting `end_turn` there would make a cut-off answer look complete, which is the
worst shape a failure can take.

**Trade-offs.** An application that branches on which stop sequence fired cannot use this daemon for
that. It is documented, with the reason and with two alternatives, rather than approximated. If the
backend ever reports it on the OpenAI surface, this becomes a canonical addition with a real source.

---

## D3 — Refuse what cannot be honoured; accept what changes nothing

**Decision.** `max_tokens` is required and a missing or non-positive value is a 400. A `tool_choice`
other than `auto` is refused. Content blocks that are not `text`, `thinking`, `tool_use` or
`tool_result` are refused by name. `thinking` configuration, `metadata` and the `anthropic-version`
header are accepted and ignored. `thinking` blocks replayed in history are accepted and dropped.

**Rationale.** The line is whether accepting it would change what the caller gets. `max_tokens` is
required by the specification and typed as required by every official SDK, so llama.cpp's
permissive default of 4096 (`server-chat.cpp:575`) can only silently cap a response at a budget
nobody chose. A forced `tool_choice` accepted and ignored is LM Studio
[#1463](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463) in a different costume: the
request succeeds and does something else. An image block dropped in silence means answering about a
picture the model never saw, which is indistinguishable from the model ignoring it.

The other direction is just as deliberate. `metadata` is attribution and changes nothing.
Reasoning is a property of the model here rather than a request-time switch, so a `thinking` config
that is honoured by neither acceptance nor rejection is better accepted than used to fail a request
that would otherwise work. Replayed `thinking` blocks are dropped because the canonical conversation
has no slot for a previous turn's reasoning and the OpenAI surface behaves the same way — carrying it
on one face only would make the two disagree about what a replayed turn means.

**Trade-offs.** A client that always sends `tool_choice: {"type":"any"}` gets a 400 where llama.cpp
would have answered. That is the intended direction: a refusal is one error message, a silent
substitution is a bug hunt.

---

## D4 — The error surface is Anthropic's own, including 529

**Decision.** A separate envelope and status map from `OpenAiError`: `{"type":"error","error":{...}}`
with Anthropic's type names, 529 `overloaded_error` for a load failure or an overloaded daemon, 500
`api_error` for a crashed worker. A mid-stream failure is an `error` event and is terminal — no
`message_stop` after it. `InferenceError.Detail` is folded into the message, bounded.

**Rationale.** The two envelopes are nearly identical and the difference is the outer wrapper the
SDKs branch on. A proxy that returned the OpenAI shape delivered `"type":"None"` to Claude Code —
BerriAI/litellm [#16679](https://github.com/BerriAI/litellm/issues/16679).

The statuses are not interchangeable either. Anthropic's published error reference has no 502 and no
503; "temporarily overloaded" is 529, and the official SDKs retry it with exponential backoff. A
model that did not fit right now is exactly that condition, so 529 makes the client do the right
thing while 503 would be an unclassified transport failure to it.

The terminal rule differs from the OpenAI surface on purpose. There, the error frame is followed by
`data: [DONE]`, because that marker is the only terminator the format has. Here the specification
makes the error event itself the end and the SDKs raise on it, so sending `message_stop` afterwards
would be inventing a shape. Two protocols, two terminators — which is the point of rendering rather
than proxying.

**Trade-offs.** Two error maps to keep. They are small, they are each pinned by a test over every
`InferenceErrorKind`, and merging them would mean one of the two surfaces being wrong.

---

## D5 — One key, two spellings, and `/health` says which protocols it serves

**Decision.** Accept `x-api-key` as well as `Authorization: Bearer`, on every route.
`DaemonIdentity` gains a nullable `protocols` list, published on `/health` and printed by
`rin doctor`.

**Rationale.** The Anthropic SDKs authenticate with `x-api-key` and never send an `Authorization`
header, so a daemon reading only the bearer token answers every official client with 401 while the
key is correct. Restricting the new header to `/v1/messages` would be a rule that exists only to be
restrictive: there is one key, and this is what presenting it looks like.

`protocols` earns its place because the version alone does not answer the question a client has,
which is whether this daemon can serve the protocol it speaks. The alternative is probing a route and
reading a 404 as a capability answer, which it is not — a misconfigured reverse proxy returns the
same thing. Null means "a build from before this field", the same distinction `accelerators` already
draws, and `rin doctor` prints it because a fact nobody can see is one that can silently stop being
true.

**Trade-offs.** A field on the handshake that a client may ignore. It is three strings.

---

## D6 — No `ping` events

**Decision.** Do not emit `ping`.

**Rationale.** The specification says a stream "may also include any number of `ping` events" — they
are optional, and the SDKs ignore them. Emitting them would mean a timer inside the renderer, which
makes the frame sequence depend on wall-clock time and therefore impossible to pin as a snapshot.
That trades the project's strongest verification tool for a keepalive that nothing asks for. ollama
sends them; llama.cpp does not; neither has an issue about it in either direction.

**Trade-offs.** An intermediary that closes idle connections could time out a long prefill. Every
frame is flushed, so the gap is bounded by time-to-first-token, and no such report exists upstream.

---

## D7 — Verified against the official SDK, not only against our own renderer

**Decision.** Treat "the unit tests pass" as insufficient for a protocol surface. Run the official
`anthropic` Python SDK against a live daemon before claiming compatibility.

**Rationale.** Every assertion in the test suite is written by the same person who wrote the
renderer, so a shared misunderstanding survives both. The SDK does not share it. `get_final_message()`
runs the accumulator that raises on a bad block index, and a tool call arriving as a parsed `dict`
proves the `input_json_delta` fragments were framed correctly — neither is observable from inside.
Measured with `anthropic` 0.120.0 against this daemon on `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`:
non-streaming, streaming with accumulation, streaming with tools, and typed `NotFoundError` /
`BadRequestError` for the two error paths.

**Trade-offs.** The check is manual and needs a model on disk, so it is not in the commit gate. It is
recorded in the pitfalls file as the thing to do before believing a protocol surface works.

---

## D8 — What is deferred, and why each one is niche

**Decision.** Four gaps against the reference implementations are recorded rather than closed.

**Rationale.**

`/v1/messages/count_tokens` — llama.cpp routes it; ollama does not. It needs a tokenizer surface this
daemon does not have and no route currently wants, and its answer is only ever an estimate a caller
uses to decide whether to send a request it could simply send.

**Image and document blocks** — refused rather than dropped (D3), but the reason they cannot be
served is not in this adapter. `LlamaServerWorker` sends only text parts to the worker, so
multimodal is absent from the whole project rather than from this surface. When it lands, it lands
below the protocol faces and both of them gain it.

**`thinking` budget** — llama.cpp forwards `budget_tokens` to its own `thinking_budget_tokens`;
ollama accepts it and does not enforce it. There is no canonical field for it and no worker argument
behind it, so honouring it would be inventing both.

**`cache_read_input_tokens`** — llama.cpp reports it and this daemon does not, because
`InferenceUsage.CachedPromptTokens` is never populated: `LlamaServerStreamReader` reads
`prompt_tokens` and `completion_tokens` and drops `prompt_tokens_details.cached_tokens`, which
llama-server does send. The canonical field exists and the data is on the wire, so this is a
three-line fix in the backend reader — but it also changes what `input_tokens` should mean on both
protocol faces, so it belongs in its own change rather than smuggled into this one. Until then the
field is omitted rather than reported as a hard zero, because "no cache hits" and "not measured" are
different claims.

**Trade-offs.** Four documented absences instead of four half-implementations. Each is listed on the
website with what happens rather than left for a user to discover.

---

## Note on ADR 0007

ADR 0007 D2 recorded that Anthropic's `stop_sequence` "is a canonical-model addition the Anthropic
adapter will need". D2 above supersedes that: measurement showed the backend cannot report it, so the
addition would have been a permanently empty field. ADR 0007 is left as written — it records what was
known then, and rewriting it would erase the reason this decision was needed.
