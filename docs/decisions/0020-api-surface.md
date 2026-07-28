# ADR 0020 — The surface is completed where a client breaks, and stops where it would lie

**Status.** Accepted.
**Date.** 2026-07-28.
**Scope.** The HTTP routes and response fields that earlier ADRs deferred: `GET /v1/models/{id}`,
`prompt_tokens_details.cached_tokens`, and on-demand model load and unload. Equally: the ones that
stay deferred, and why each is not simply a matter of finding time.

---

## Context

Seven routes were served. Six things had been deferred across ADRs 0004, 0005 and 0006, each with a
reason at the time and none revisited since. This is that revisit, done against client source and
issue trackers rather than against the list.

---

## Decisions

### D1. `GET /v1/models/{id}`, as a catch-all route

**Rationale.** The original note said "some SDKs probe it before a request", and that turned out to be
**wrong**: neither `openai-python` nor `openai-node` calls `models.retrieve()` on any completion path
— both define it as a utility. Searching Continue, Aider, Roo, Cody, LibreChat, Semantic Kernel and
LlamaIndex found no pre-flight retrieve either.

It is built anyway, for two reasons the original note did not have. Application-layer clients probe
model-info endpoints and treat failure as fatal — Cline's model picker refuses to render at all when
its backend answers one with a 404 (cline/cline#7941), and LiteLLM shipped without this route until
August 2025 against the same class of complaint (BerriAI/litellm#13128). And measured here, the route
did not merely 404: it returned a **bare 404 with an empty body**, because nothing was mapped. A
strict client got nothing to parse.

The route is `{*id}`, a catch-all, not `{id}`. A model reference in this project is
`hf:owner/repo:quant` — it contains slashes and colons, so a single-segment parameter would match
only the shortest names and 404 every real one. The response reports the **store's** spelling, so a
client that asked by a short name learns the qualified reference to use from then on.

### D2. `prompt_tokens_details.cached_tokens`, with its source wired

**Rationale.** The deferral was pending "a decision about whether to match llama.cpp's or OpenAI's
meaning". There was no decision to make: they are the same number under two names, and only one of
them is on the wire that clients read.

What the deferral hid is that `InferenceUsage.CachedPromptTokens` was **never populated by anything**.
Exposing the field alone would have added a wire field that could not fire — dead code wearing a
feature's clothes, and only visible because it was checked against a live daemon rather than a test.
`llama-server` does not fill OpenAI's `prompt_tokens_details`; it reports the reused prefix as
`cache_n` inside its own `timings` block on the final chunk. That is now read, and the field is real:

```
1st request: {'prompt_tokens': 421, 'completion_tokens': 8, 'total_tokens': 429}
2nd request: {..., 'prompt_tokens_details': {'cached_tokens': 412}}
```

It is **omitted** rather than reported as zero when nothing was cached. "Nothing was cached" and
"nobody measured" are different statements, and a hard zero makes only the first.

### D3. `POST /models/load` and `POST /models/unload`

**Rationale.** ADR 0004 deferred these to `serve` as "a management API, not scheduling", and that is
still the right classification — they are built now because the gap is real. Verified in the source:
the scheduler exposed `AcquireAsync`, `Residents` and `DisposeAsync`, and **no way to unload
anything**. Short of keep-alive expiring, the only lever to free a resident model's device memory was
stopping the daemon. That is ollama [#4077](https://github.com/ollama/ollama/issues/4077) — 81
reactions, still answered by a chat request carrying `keep_alive: 0` and an empty prompt.

The shape follows llama-server's router mode, because there is no other convention: OpenAI's model
surface is read-only, and ollama, LM Studio and llama.cpp agree on neither verbs nor paths. They sit
at the root beside `GET /ps` rather than under `/v1`, since `/v1` is the OpenAI-compatible surface and
neither of these is in it.

Three rules, each borrowed rather than invented:

- **A busy worker is waited for, never interrupted** — the same rule eviction follows (ADR 0004).
  Unloading is a request to give the memory back, not to abandon a half-written answer.
- **Both purposes of one model go together.** A chat resident and an embedding resident are two
  workers only because `--embeddings` forces them to be (ADR 0006); that is not a distinction to make
  somebody spell out to reclaim their own memory.
- **Unloading something absent is a success reporting `false`**, not an error. The caller asked for
  the memory to be free, and it is.

Load is deliberately a lease taken and immediately released: residency belongs to the scheduler and
keep-alive already governs how long it lasts.

---

## What stays deferred, and why it is not about time

### `dimensions` on `/v1/embeddings`

`llama-server` does not accept it (ggml-org/llama.cpp#25210), so honouring it would mean truncating
and renormalising here. That is only valid for a Matryoshka-trained model, and this project carries no
metadata saying which models those are. The original reason holds, with one correction: the failure
from *not* implementing it is **loud**, not silent — a caller gets a longer vector than asked for and
their vector store rejects the shape. A wrong implementation would be the silent one.

### `POST /v1/completions`

The one candidate with real client demand — `langchain_openai.OpenAI`, the text LLM class, still
routes to it — and the one that would be **actively wrong** to add naively. The endpoint exists to
bypass the chat template. Mapping a raw `prompt` onto `ChatMessage` applies one, which produces
plausible and incorrect output for exactly the instruct models that use this route, with nothing on
screen to say so. Serving it honestly needs a raw-completion concept in the canonical layer, which is
a design question and not a route.

### CORS

The default binding is loopback-only and the remedy is configuration, not a route. If it is ever
added, the default should mirror ollama's — reflect localhost origins — and not llama.cpp's `*`.

### Reranking

The strongest evidence of the six: `llama-server` ships a complete Jina-shaped `/v1/rerank` behind
`--reranking`, and ollama has none at all (ollama/ollama#3368, hundreds of reactions; langgenius/dify
must switch backends for it). It is not in this ADR because it is not an endpoint gap: `--reranking`
implies `--embedding --pooling rank`, which conflicts with plain `--embedding`, so a reranker is a
**third worker purpose** — a change to `WorkerPurpose`, `IInferenceWorker`, the canonical request and
result types, and the scheduler's reuse predicate. That deserves its own ADR, not a paragraph in this
one. *(Discharged by ADR 0021.)*

### `/tokenize`, `/detokenize`, `/props`, `/slots`, `/metrics`, audio, images

No OpenAI-compatible client depends on any of them. They are either server-local diagnostics or a
different product.

---

## Consequences

Ten routes, and the reason for each of the six deferrals is now recorded as a decision rather than as
a to-do. Tests go from 805 to 819.

Verified against a live daemon: retrieve by a reference containing both a slash and a colon,
load (2.3 s) then load again (0.01 s, reused) then unload then unload again, `/ps` agreeing at each
step, and a prefix-cache hit of 412 of 421 prompt tokens appearing in both the streamed and the
complete response.

One thing this work found and fixed elsewhere: verifying the load route was impossible for most of a
day because the daemon could not start any worker at all. The cause was unrelated and severe enough to
ship on its own — see the update note on ADR 0012.
