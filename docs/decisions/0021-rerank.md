# ADR 0021 — A reranker is a third worker, and its score is not a probability

- **Status:** Accepted
- **Date:** 2026-08-02
- **Context:** ADR 0020 deferred `/v1/rerank` on the grounds that it is not an endpoint gap:
  `--reranking` implies `--embedding --pooling rank`, so it changes what a worker *is*, exactly as
  `--embeddings` did in ADR 0006. This is that ADR. The demand is the strongest of the six items
  surveyed there — `llama-server` ships a complete implementation, ollama has none
  ([#3368](https://github.com/ollama/ollama/issues/3368), hundreds of reactions), and Dify's users
  are told to switch backends for it.

---

## D0 — Purpose is a three-valued fact, not a boolean

**Decision.** Add `WorkerPurpose.Rerank` beside `Generate` and `Embed`, pass `--reranking` for it,
and let the existing field-by-field reuse predicate keep the three apart. A reranker, an embedding
worker and a chat worker for the same weights are three residents.

**Rationale.** The generalisation ADR 0006 D0 made is exactly right here and needed no widening.
`--reranking` implies `--embedding --pooling rank` (`arg.cpp`), and rank pooling *replaces* the
pooling an embedding model needs — the two settings are the same knob, so one process cannot hold
both. Without the flag `llama-server` answers 501, "This server does not support reranking. Start it
with `--reranking`" (`server-context.cpp:4935`); with it, the chat endpoints are gone.

The alternative — inferring purpose from the model's capabilities — was rejected for the reason
ADR 0006 D0 gives: capabilities describe the model, purpose describes the process. A reranker model
*can* also be loaded as a plain embedding model, and inferring would silently pick one.

**Trade-offs.** A retrieval pipeline that uses the same weights for both jobs pays for two workers.
That is what is happening; `rin ps` shows both, and the scheduler's admission, eviction and
keep-alive rules apply to each unchanged.

---

## D1 — A reranker is identified by its classification head, because nothing else identifies it

**Decision.** Set `ModelCapabilities.Reranking` when the GGUF tensor list contains
`cls.output.weight`. Refuse a rerank request for a model without it, **before** launching a worker.

**Rationale.** Measured, because the obvious signal turned out not to exist. Dumping metadata and
tensor names for the three models in this store:

| Model | Architecture | `*.pooling_type` key | `cls*` tensors |
|---|---|---|---|
| `embeddinggemma-300M` (embedding) | `gemma-embedding` | present | none |
| `Qwen3-0.6B` (chat) | `qwen3` | absent | none |
| `bge-reranker-v2-m3` (reranker) | `bert` | **absent** | `cls.weight`, `cls.output.weight` (+ biases) |

A reranker declares **no pooling type at all**, so the metadata cannot answer the question. What it
does carry is the head that turns a pooled query-document pair into one number, and llama.cpp creates
the same tensor under the same name with the comment `// output rerank head` (`models/qwen3.cpp`), so
the rule covers both the BERT and the Qwen3 families.

Refusing before the load matters more than it looks. The alternative is several seconds spent loading
a model, a request that fails inside the worker, and device memory now held by a resident that cannot
answer the only kind of request it was loaded for.

**Trade-offs.** One known miss, accepted deliberately. llama.cpp notes that some rerankers project
straight from `cls` with no `cls.output` — `jina-reranker-v1-tiny-en` is its example — and those are
refused. Matching a bare `cls` instead would be worse: that tensor is also the pretraining pooler an
ordinary BERT encoder carries, so every BERT embedding model would be admitted as a reranker and
would answer with confident nonsense rather than with a refusal. A wrong refusal is diagnosable; a
wrong answer is not.

---

## D2 — The score is passed through raw, and never normalised

**Decision.** Return the number the backend produced. No sigmoid, no min-max, no clamping.

**Rationale.** Cohere, Jina and Text Embeddings Inference all present a score in `[0, 1]`;
`llama-server` returns the raw cross-encoder logit, measured here as `+3.47` for a relevant document
and about `-11` for irrelevant ones. Matching the hosted APIs is the tempting choice and it is wrong
twice over.

First, it buys nothing. Ranking is invariant under any monotonic transform, so a sigmoid changes no
ordering; the only thing it affects is a *threshold*, and a threshold is model-specific either way.
jina-reranker-v2's own HF discussion (#11) is the proof: after their sigmoid every score exceeds 0.5,
so the "portable" threshold was useless anyway. Normalising manufactures an appearance of portability
that does not exist.

Second, it would be wrong for half the models. llama.cpp applies `ggml_soft_max` to the rerank head
for `LLM_ARCH_QWEN3` and `LLM_ARCH_QWEN3VL` and for no other architecture, so a Qwen3 reranker already
emits `[0, 1]`. A sigmoid on top would compress it a second time.

The failure that assuming a range causes is recorded:
[open-webui#22298](https://github.com/open-webui/open-webui/issues/22298) is a `0.7` relevance
threshold applied to raw logits, which filtered out every result and returned an empty search with no
error.

**Trade-offs.** A caller migrating from Cohere has to retune its threshold. It had to anyway; this
makes the fact visible instead of hiding it behind a range that means something different.

---

## D3 — Two dialects, decided by the body rather than the route

**Decision.** Answer `documents` with the Jina envelope and `texts` with the bare Text Embeddings
Inference array, on all of `/v1/rerank` and `/rerank`. Never truncate the TEI shape unless `top_n`
was asked for.

**Rationale.** There is no OpenAI rerank specification to render, so "compatible" has to be defined
against real clients. Two shapes are in real use — LangChain and Dify send the Jina shape; ragflow's
HuggingFace provider and LlamaIndex's TEI post-processor send `texts` and read `score` — and
answering either with a 400 is a compatibility gap that no error message could explain.

Selecting on the body rather than the route is llama-server's own rule
(`bool is_tei_format = body.contains("texts")`), and it is the better one: a client sending `texts`
does so on whatever path it was configured with, so a route-based rule would answer correctly only by
coincidence.

The no-truncation clause is not symmetry for its own sake. LlamaIndex's TEI post-processor asserts it
received exactly as many scores as it sent documents, so a truncated response raises inside the client
rather than degrading the ranking — and it never sends `top_n`, so there is never a reason to.

**Trade-offs.** Two response shapes to pin. Both are asserted byte for byte, as every other surface
here is.

---

## D5 — The echoed document is required, and `return_text` is a second name for it

**Decision.** Honour `return_documents` (Jina) and `return_text` (TEI) as the same request, defaulting
to off, and echo the text under the shape each dialect expects — `{"document":{"text":…}}` in the
envelope, a bare `"text"` in the array.

**Rationale.** This element was on the way to being deleted. `llama-server` does not implement it,
every result already carries the `index` a caller needs to map back into the list it sent, and by the
"what breaks if this is removed" test the answer looked like one line of typing in the caller. Ten
clients were read to check, and nine of them do map back through `index`: LangChain's Cohere, Jina and
Infinity compressors, LlamaIndex's Cohere, Jina and TEI post-processors, RAGFlow's four providers, and
Open WebUI's external reranker.

The tenth decided it. Dify's HuggingFace TEI provider sends
`{"query", "texts", "return_text": True}` (`models/huggingface_tei/models/helper.py:198`) and then
reads `result["text"]` with no fallback (`.../rerank/rerank.py:64`); its Cohere provider does the same
with `return_documents=True` and `result.document.text`. Deleting the field would have failed those
integrations with a `KeyError` — and reading only the Jina spelling would have failed the TEI one
identically, which is the defect this review caught in code that already worked.

Defaulting to off is a deliberate divergence from Jina, whose own API defaults it to true. The nine
clients that do not need the echo would pay for it on every request; Dify's Jina provider and Jina's
own demo client both send `false` explicitly; and the callers that need it ask for it. Cohere v1
defaults to false and Cohere v2 dropped the parameter, so the majority position agrees.

**Trade-offs.** Two spellings accepted where one would do. They are not aliases invented here — each
is the name a real client sends — and accepting both on both dialects avoids a rule that would exist
only to decide which name is legal where.

---

## Gaps against the references, deliberately left open

## D4 — Sorting and truncation happen in the surface, not in the request to the backend

**Decision.** Ask the worker to score every document; order and apply `top_n` on the way out. Reject
`top_n <= 0` rather than clamping it.

**Rationale.** Knowing which documents are the best few requires scoring all of them, so forwarding
`top_n` would save no computation — it would only make the canonical result depend on a presentation
choice, and then the `/v1/rerank` and the .NET-facing shapes would disagree about what "the result"
is. Sorting in the surface as well as trusting the backend's order follows ADR 0006 D2: the order is
what this endpoint is *for*, and a caller taking the first result must not depend on the order the
worker's slots happened to finish in.

`top_n: 0` is a caller mistake. Clamping it to one answers a request nobody made; returning an empty
list reads as "nothing was relevant", which is a different and worse answer than "your request was
wrong".

**Trade-offs.** None measured. `return_documents` is honoured even though `llama-server` has no such
parameter — see D5.

---

## Gaps against the references, deliberately left open

| Gap | Verdict |
|---|---|
| Cohere's `/v2/rerank` route and `max_tokens_per_doc` | **Deferred.** The response shape is already compatible on the fields that matter; the route is one alias away if a caller needs it. |
| Reranking in the .NET facade (`Rodel.Inference`) | **Deferred.** `Microsoft.Extensions.AI` has no rerank abstraction, so the shape would be this project's invention. It waits for a caller, or for M.E.AI to define one. |
| A rerank chat template declared by the model | **OK.** `format_prompt_rerank` uses the model's own `rerank` template when it declares one and `[BOS] query [EOS][SEP] doc [EOS]` otherwise, entirely inside the worker. |
| Scoring one query against documents *streamed* in | **Not applicable.** A rerank is one batch; there is no partial answer to stream. |

---

## Update — 2026-08-02

ADR 0006's deferral of `/v1/rerank` and ADR 0020's "deserves its own ADR" are both discharged by this
document. Neither is rewritten: they recorded what was true when they were written.
