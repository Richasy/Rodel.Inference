# ADR 0026 — A constraint is served or refused, never dropped

- **Status:** Accepted
- **Date:** 2026-07-30
- **Context:** `OutputConstraint.Grammar` has existed in `Rodel.Inference.Abstractions` since the
  foundation and the worker driver has always handled it correctly, setting `payload.Grammar`. No
  protocol reader ever constructed one, and `ChatCompletionRequestDto` had no `grammar` member at
  all, so a caller's grammar was discarded by `System.Text.Json` before any code saw it and the
  answer came back unconstrained. Found by the code audit (ADR 0024) and deliberately left there,
  because either resolution changes what a client observes.

---

## D0 — The grammar is passed through, because the route below already speaks it

**Decision.** `POST /v1/chat/completions` reads a top-level `grammar` and carries it to the worker.

**Rationale.** It is not in the OpenAI specification, but it is in the protocol this daemon actually
speaks to its own worker. Read from upstream master rather than assumed:

- `tools/server/server-common.cpp`, `oaicompat_chat_params_parse` — the handler for this exact
  route reads `auto grammar = json_value(body, "grammar", std::string())` and hands it to
  `common_chat_templates_apply` as `inputs.grammar`.
- `tools/server/server-schema.cpp` — the sampler field is declared
  `field_json("json_schema")->add_alias("grammar")`, and an explicit user grammar becomes
  `COMMON_GRAMMAR_TYPE_USER`.

So the pipeline below this repository was complete and only the reader was missing. Measured against
a real worker (`ms:Qwen/Qwen2.5-0.5B-Instruct-GGUF:q2_k`, llama.cpp b10182, CPU payload), the same
prompt — *Is the sky blue? Explain in detail.* — produced 64 tokens of prose with no grammar, and
exactly `yes` with `root ::= "yes" | "no"`. Streaming behaves identically, one constrained token at
a time.

**Rejected: refusing it with 400.** The case for refusing was that no standard .NET client can send
the field — verified: `Microsoft.Extensions.AI`'s `ChatOptions.AdditionalProperties` is not
forwarded to the wire, and `OpenAI`'s `ChatCompletionOptions` has no escape hatch short of the
protocol method taking `BinaryContent`. That measures how *many* callers send it, not whether they
are right to. The population that does — `llama-cpp-python`, KoboldCpp, anything built against
`llama-server` — is sending the field this daemon's own worker defines.

**Rejected: deleting the variant.** It is the only vehicle for constraints a JSON Schema cannot
express, and removing it from a shipped package's public API to fix a reader is the wrong direction.

**Rejected: refusing on denial-of-service grounds.** This route already accepts an arbitrary JSON
Schema, and the two open crash reports are in the schema-to-GBNF converter, not the GBNF parser:
[#25283](https://github.com/ggml-org/llama.cpp/issues/25283) is a stack overflow on deep nesting and
[#25284](https://github.com/ggml-org/llama.cpp/issues/25284) a null dereference on a crafted
`pattern`. A rule that refuses the raw grammar while serving the more dangerous input is not a
security rule. The daemon also binds to loopback unless an API key is set (ADR 0005), and a worker
is a separate process this scheduler can restart.

**Not evidence: ollama's refusal.** ollama declined GBNF nine times —
[#1606](https://github.com/ollama/ollama/issues/1606) (72 reactions),
[#565](https://github.com/ollama/ollama/issues/565) (68),
[#6237](https://github.com/ollama/ollama/issues/6237) (64, asking for an official position and
closed with one). That is 200+ reactions of demand for something `llama-server` already implements
and this project already talks to — the same shape as ADR 0021's reranking decision, and it argues
the same way.

---

## D1 — Only Chat Completions gets it, because only Chat Completions has somewhere to put it

**Decision.** The Responses and Anthropic Messages surfaces do not read a grammar.

**Rationale.** OpenAI's Responses API does have a grammar concept — a `custom` tool carrying
`cfg_grammar` — but it is **Lark**, not GBNF, and it arrives inside a tool definition. Accepting a
GBNF string there would mean answering an OpenAI-shaped field with a syntax OpenAI does not use.
The existing `ReadTools` already refuses a non-`function` tool by name, so a `custom` tool is
rejected with a message that says so rather than being silently ignored. Anthropic Messages has no
constrained-decoding concept at all.

A grammar is therefore a property of one surface, not of the canonical request's presentation
everywhere — and inventing a place for it on two protocols that do not define one would be this
repository's own extension to somebody else's specification.

---

## D2 — Two conflicts are refused here, with the worker's own rules

**Decision.** `grammar` alongside a constraining `response_format`, and `grammar` alongside `tools`,
are both 400 before a worker is involved.

**Rationale.** These are not invented rules. `oaicompat_chat_params_parse` enforces both —
`Cannot use both json_schema and grammar` and `Cannot use custom grammar constraints with tools.` —
so the only question is whether the caller hears it from this daemon about its own fields, or from a
process it does not know exists, after paying for a load. `response_format: {"type": "text"}` is the
absence of a constraint rather than a competing one, and is accepted alongside a grammar.

**Rejected: reconciling them.** Compiling a schema and a grammar together, or deciding which wins,
would be this project inventing semantics for a combination the layer below calls an error.

---

## D3 — The neighbouring silent discards go with it

**Decision.** `response_format: {"type": "json_schema"}` with no `schema`, and any unrecognised
`response_format.type`, are refused rather than read as "no constraint".

**Rationale.** They were the same defect in the same `switch`. `ReadConstraint` ended in
`_ => null`, which is indistinguishable from "the caller asked for nothing" — so three different
mistakes all produced ordinary prose with nothing saying a constraint had been requested. The
Responses surface already refused both of these for the same field, citing
[ggml-org/llama.cpp#26145](https://github.com/ggml-org/llama.cpp/issues/26145) where `text.format`
is "accepted and disregarded". The two readers now agree.

---

## D4 — A worker's 400 is the caller's fault, and is reported as one

**Decision.** A worker response of 400 maps to `InferenceErrorKind.InvalidRequest`, and the worker's
error envelope is reduced to its `message` before being carried as `InferenceError.Detail`.

**Rationale.** This became reachable the moment a caller could send a grammar, and it was measured
rather than reasoned about. A grammar that will not parse is answered by `llama-server` with a clean
400 — `server-context.cpp` wraps `common_sampler_init` and calls
`send_error(..., ERROR_TYPE_INVALID_REQUEST)` — and the worker survives, which was confirmed through
`/ps`. This repository rendered it as **500 `api_error`**, telling the caller its request was fine
and this machine was broken, with the worker's JSON nested inside the `message` string of the
envelope this daemon renders:

```
{"error":{"message":"Worker returned 400. {\"error\":{\"code\":400,\"message\":\"Failed to initialize samplers: failed to parse grammar\",\"type\":\"invalid_request_error\"}}","type":"api_error"}}
```

It now reads:

```
{"error":{"message":"Worker returned 400. Failed to initialize samplers: failed to parse grammar","type":"invalid_request_error"}}
```

**Not done: validating GBNF here.** It would need a GBNF parser this project does not have, in order
to restate an answer the worker already gives correctly and cheaply — the sampler is initialized
before any token is generated.

---

## D5 — Client mode puts it on the wire, or the two modes disagree

**Decision.** `ClientSession` serializes a `Grammar` constraint as the same `grammar` field, and a
test drives a real request through the client's serializer into the daemon's own reader.

**Rationale.** ADR 0008's promise is that the mode is transparent. Embedded mode hands the constraint
to the scheduler; before this change client mode dropped it, and the file even carried a comment
explaining that a grammar "is not reachable from this package's own request builder" — true of the
facade's convenience API, and not true of `InferenceRequest`, which is public. The existing
equivalence suite covered the response direction only, so this adds the request direction.

---

## Consequences

- A caller's grammar reaches the sampler, and every constraint this surface accepts is either served
  or refused with a reason.
- Four request shapes that used to be answered with unconstrained prose are now 400s. That is a
  behaviour change for anyone who was sending them, and they were not getting what they asked for.
- The worker's `grammar_lazy` and `grammar_triggers` are not exposed. They exist on the same route
  and are what a lazily-applied grammar needs; nothing here asks for one yet, and a field nothing
  populates is the defect this ADR was written to close.
- `LlamaServerWorker` serializes with the default JSON encoder, so a grammar containing non-ASCII
  characters travels to the worker as `\uXXXX`. Correct but larger, and it is the whole
  worker-facing payload rather than anything about grammars — noted here because a test of these
  bytes is where it became visible.
