# ADR 0005 — The OpenAI surface is rendered, not proxied

- **Status:** Accepted
- **Date:** 2026-07-26
- **Context:** The scheduler landed and `rin serve` was still a placeholder printing one line. M2's
  promise is that "any OpenAI-compatible client can be pointed at it", and this is the change that
  has to make that true rather than approximately true. `AGENTS.md` already carries the bar as a
  hard rule: claiming OpenAI compatibility requires streaming and tool-calling conformance tests,
  not registered routes.

---

## D0 — Render from the canonical stream; never proxy the worker's SSE

**Decision.** Translate `InferenceEvent` into OpenAI frames. Do not forward `llama-server`'s own
`/v1/chat/completions` response to the caller, however similar it looks.

**Rationale.** Proxying is fewer lines today and is the wrong shape permanently. `llama-server`
speaks OpenAI because it happens to; the ONNX Runtime backend that ADR 0001 names as the second
backend does not, and neither will a Responses or Anthropic adapter over the same events. Forwarding
would make the API a property of one backend and would have to be unpicked twice.

It also gives up control of things the control plane owns. The model name in a response is the
reference the caller used, not the file path the worker was launched with. The response id is ours.
Errors from the scheduler — a model that is not in the store, a load that failed, a crash-loop
backoff — have no worker to originate from at all.

**Trade-offs.** Every field has to be produced rather than passed through, so a change upstream can
be missed rather than inherited. That is what the conformance tests are for, and the gap analysis in
this ADR is what keeps them honest.

---

## D1 — The translation is a function over a sequence, so the bytes can be pinned

**Decision.** `OpenAiChatTranslator` takes events and yields frames. It performs no IO, touches no
`HttpContext`, and holds no state beyond the stream it is rendering. The host adapts it to Kestrel.

**Rationale.** Every incompatibility this project can ship is a difference in a byte: a missing
`data: [DONE]`, a buffered argument fragment, an index that is always zero, `\u0022` where clients
expect `\"`. None of them need a socket to reproduce, and a test that asserts on literal frame text
fails on the exact thing a client would have failed on.

This is the same split the scheduler uses — pure decision, thin execution — for the same reason.

**Trade-offs.** The renderer is asynchronous only because its source is, which is a small amount of
ceremony in the tests. Nothing is buffered: one event in, its frames out.

---

## D2 — Tool-call arguments are forwarded as fragments

**Decision.** Emit each `function.arguments` delta as it arrives, with the call's real `index`.
Never accumulate a call and emit it once.

**Rationale.** This is the single most valuable thing the canonical stream already gets right, and
it is where the primary reference is weakest. ollama buffers: its parser waits for the whole tool
call and `ToToolCalls` marshals the arguments in one `json.Marshal`, which is
[#9092](https://github.com/ollama/ollama/issues/9092) — "enabling tools breaks stream=True on the
/v1 endpoint, only returns a single complete response". It also emitted `index: 0` for every call,
[#15457](https://github.com/ollama/ollama/issues/15457), which collapses parallel calls into one on
the client.

`llama-server` does it correctly and we inherit that for free: `common_chat_msg_diff::compute_diffs`
produces per-call deltas and `server_chat_msg_diff_to_json_oaicompat`
(`tools/server/server-chat.cpp:607-635`) writes `tool_call["index"]` alongside a partial
`function.arguments`. `LlamaServerStreamReader` already correlates them by index. The work was
therefore not to build streaming tool calls but to avoid destroying them on the way out.

**Trade-offs.** Requires `--jinja`, which the worker is already launched with.

---

## D3 — Tool definitions have to actually reach the worker

**Decision.** Send `request.Tools` on the wire to `llama-server`, and carry an assistant turn's
earlier tool calls in `ChatMessage.ToolCalls`.

**Rationale.** Two gaps, both invisible until a tool conversation is attempted. `BuildRequest` never
serialized `Tools`, so a caller's tool definitions were accepted by the contract, parsed correctly on
the way back, and silently never offered to the model. And `ChatMessage` could express a tool
*result* but not the assistant turn that *requested* it, so a conversation could not continue past
the first call: the client replays both halves, and the half that says what was called would have
been dropped.

**Trade-offs.** `ChatMessage` gains a field on a contract meant to stay stable. It is additive with a
default, and the alternative is a tool loop that works once.

---

## D4 — Compatibility is asserted on literal bytes, feature by feature

**Decision.** Pin the framing, the terminal `data: [DONE]`, the opening role frame, the separate
reasoning channel, incremental tool arguments, per-call indexes, every finish reason, the usage frame
with its empty `choices`, mid-stream error delivery, and the text encoding. A behaviour the
documentation states has a test asserting it.

**Rationale.** The repository's own history is the argument: a CLI precedence table once claimed the
opposite of what the resolver did, because both were written carefully and nothing checked. A docs
table listing conformance guarantees has exactly that failure mode, so each row is a test.

Live verification against a real worker was also run rather than assumed — streaming, tool calling
with fragmented arguments, non-streaming, unknown model, malformed request, and residency across two
requests.

**Trade-offs.** Some assertions are on JSON substrings rather than a parsed object, which is
deliberate: a parsed comparison would pass on output no client could read.

---

## D5 — The relaxed JSON encoder, not the default

**Decision.** Serialize every frame with `JavaScriptEncoder.UnsafeRelaxedJsonEscaping`.

**Rationale.** .NET's default encoder escapes every non-ASCII character as `\uXXXX`. For this
project that is not cosmetic: a Chinese or Japanese token stream roughly triples on the wire, one
short token at a time, and the frames become unreadable while debugging. It also writes `\u0022`
where llama.cpp, ollama and the specification's examples all write `\"` — valid JSON that no other
implementation produces, on the most quote-dense field there is.

"Unsafe" names the fact that HTML-significant characters are not escaped, which matters when JSON is
interpolated into markup. These frames are read by API clients.

**Trade-offs.** A caller that pastes a frame directly into HTML would need to escape it. Nothing in
this project does.

---

## D6 — Loopback by default, and a refusal rather than a warning

**Decision.** Bind `127.0.0.1` with no token by default. Binding any other address without
`--api-key` exits with an error.

**Rationale.** An inference endpoint reachable from a network with no authentication is somebody
else's GPU and every stored model. A warning printed at startup scrolls past and is never seen
again; a refusal cannot be missed and has an exit code a script can act on.

Configuration is command-line only for now, deliberately. The storage-path work established that an
environment variable alone does not survive a service context and that a configuration file is what
does — but a service context is M4. Adding an environment variable now would create a precedence
tier with only one tier in it, which is exactly the shape that produced this repository's only
precedence defect.

**Trade-offs.** No persisted listen address until the service host arrives, which is when there will
be a second tier and a reason for it.

---

## D7 — Port 11922, and no partial Ollama surface

**Decision.** Default to 11922. Do not implement `/api/chat`, `/api/generate` or an ollama-shaped
`/api/ps`; expose residency on our own `/ps`.

**Rationale.** Answering on 11434 would make a client that discovered this daemon believe it had
found ollama, and the first difference would surface as a parse error with nothing pointing at the
cause. The same reasoning rules out a half-implemented native surface: `AGENTS.md` requires the whole
protocol before claiming one, and `/api/ps` alone is the most inviting possible way to be almost
compatible. The Ollama NDJSON surface is scheduled for M5, whole.

**Trade-offs.** Tools hardcoded to ollama do not work yet. They would not have worked correctly
against a partial surface either.

> **Update.** "Yet" is no longer accurate: the Ollama-native surface has since been dropped from the
> roadmap entirely rather than deferred, so tools hardcoded to ollama are out of scope permanently.
> Everything else this section decides — the port, and the refusal to ship a partial surface — is
> unchanged and is in fact why the daemon was already free of it. See ADR 0007.

---

## D8 — The daemon serves what is in the store, and does not pull

**Decision.** A chat request naming a model that is not in the store returns 404 with the command
that would fetch it. It does not download.

**Rationale.** A mistyped model name would otherwise become a multi-gigabyte transfer inside a chat
request, with no progress visible to the caller and a timeout as the eventual result. Pulling stays
an explicit act with a progress display attached.

**Trade-offs.** A client cannot warm a cold machine through the API alone. `rin run` does that, and
the error message names it.

---

## Gaps against the references, deliberately left open

| Gap | Verdict |
|---|---|
| `/v1/embeddings` | **Next.** Needs an embedding contract in `Abstractions` and a worker launched with `--embeddings`, which restricts a worker to embeddings only and therefore makes chat and embedding two residents of the same model. |
| Ollama-native `/api/*` | **Dropped.** Was "deferred to M5"; the surface is no longer planned at all. See ADR 0007. |
| OpenAI Responses API | **Deferred to M5.** The canonical stream is what makes it an adapter rather than a rewrite. |
| `logprobs`, `n > 1` | **Declined for now.** Neither is expressible in the canonical stream, and adding a field for an unrequested feature is a contract change with no caller. |
| `prompt_tokens_details.cached_tokens` | **Deferred.** `InferenceUsage` carries `CachedPromptTokens` already; surfacing it needs a decision about whether to match llama.cpp's shape or OpenAI's. |
| SSE keep-alive pings | **Declined.** `llama-server` sends them on its own stream every 30s; ours passes events through as they arrive and holds no connection open with nothing to say. |
| `/v1/completions` (legacy text completion) | **Declined.** Deprecated by OpenAI itself; every current client uses Chat Completions. |
| `GET /v1/models/{id}` | **Deferred.** Some SDKs probe it before a request. One line once there is a caller that needs it. |
| CORS (ollama's `OLLAMA_ORIGINS`) | **Deferred.** The default binding is loopback-only, and a browser application talking straight to an inference daemon is a deployment shape M4 should decide on rather than one a default should quietly enable. |



