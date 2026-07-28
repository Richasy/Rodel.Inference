# ADR 0006 — A worker's purpose is part of what it is

- **Status:** Accepted
- **Date:** 2026-07-26
- **Context:** Embeddings are the second half of M2. They look like one more endpoint over the
  existing scheduler and are not: the backend flag that enables them changes what a worker *is*, and
  the encoding the caller asks for is not optional for this project's primary audience.

---

## D0 — `--embeddings` restricts a worker, so purpose is a load option

**Decision.** Add `ModelLoadOptions.Purpose`, compare it in the reuse predicate, and pass
`--embeddings` only for an embedding worker. One model asked for both jobs is two residents.

**Rationale.** The flag is not a capability switch, it is a restriction. Its own help text reads
"restrict to only support embedding use case", and `server-context.cpp:5199` answers 400 with
"This server does not support embeddings. Start it with `--embeddings`" without it. A single worker
therefore cannot serve both, and pretending otherwise would produce a request that fails after the
model is already loaded.

Putting it in `ModelLoadOptions` rather than inferring it from `ModelCapabilities` follows from the
same fact. Capabilities describe the *model*; this describes the *process*. Inferring it would mean
a worker silently unusable for the other half of what the model can do, discovered at request time.

Because the reuse comparison is explicit and field by field (ADR 0005 D7 / ADR 0004 D7), adding the
field was enough for the scheduler to keep the two apart — including admission, eviction and
keep-alive, which apply to an embedding worker exactly as to any other.

**Trade-offs.** A model used for both is loaded twice and costs twice the memory. That is what is
actually happening; hiding it would not make it cheaper. `rin ps` shows both.

---

## D1 — `encoding_format: base64` is mandatory, not a nicety

**Decision.** Implement both `float` and `base64`, returning little-endian IEEE 754 float32 bytes
for the latter.

**Rationale.** The official `OpenAI` NuGet package sets `EncodingFormat = Base64` on **every**
embedding request — all three input overloads of `EmbeddingClient` do it unconditionally
(`src/Custom/Embeddings/EmbeddingClient.cs`), and its own comment says "the embedding is always
requested as a base64-encoded string". Older releases threw outright when the server answered with an
array of numbers, which is ollama
[#6934](https://github.com/ollama/ollama/issues/6934): "OpenAI client expects embeddings to be base64
encoded string".

For a project whose stated position is "a local model operation layer for the .NET ecosystem", a
server that ignores this parameter is broken for exactly its primary audience. `llama-server` already
supports it; the decision is to not lose it in translation.

**Trade-offs.** Two encodings to test rather than one. Both are pinned, including the byte order and
the length.

---

## D2 — Vectors are ordered by the index the worker reports

**Decision.** Place each returned vector at the index `llama-server` reports, not the order the
responses arrive in.

**Rationale.** A batch is answered by several slots, so arrival order is not request order. A caller
pairs vectors with its own inputs positionally — that is the entire contract of a batch — so
appending in arrival order would silently mismatch text and vector, in a way no test of a
single-input request would catch and no user would notice until retrieval quality degraded.

**Trade-offs.** An out-of-range index from the worker is treated as a failure rather than ignored,
which is a hard error for something that should not happen.

---

## D3 — Token-array input is refused, not approximated

**Decision.** Accept a string or an array of strings. Refuse `[[1,2,3]]` with a 400.

**Rationale.** Pre-tokenized input is part of the specification and would need the caller's tokenizer
to match the model's. Accepting it and treating the numbers as text would embed something the caller
did not ask for and return a plausible vector, which is worse than a refusal. ollama has the same gap
and records it as a TODO rather than guessing.

**Trade-offs.** A caller with token arrays must detokenize. Rare, and the error says so.

---

## D4 — An error carries the worker's own explanation

**Decision.** Fold `InferenceError.Detail` into the message the client sees, bounded to 400
characters.

**Rationale.** Found by asking an embedding model to chat, which is the obvious mistake this feature
makes possible. The client got `{"message":"Worker returned 500."}` while the worker had said "the
current context does not logits computation" — the answer was already in hand and thrown away one
layer before the client. Bounding it matters because a worker's detail can be a log, and an error
body is not a place to put one.

**Trade-offs.** Error messages become less uniform. They also become useful.

---

## Gaps against the references, deliberately left open

| Gap | Verdict |
|---|---|
| `/v1/rerank` | **Done in ADR 0021.** `llama-server` supports it with `--reranking` and `--pooling rank`, which is a third worker purpose. `ModelCapabilities.Reranking` already exists; the endpoint waited for a caller and now has one. |
| `dimensions` (Matryoshka truncation) | **Deferred.** Meaningful only for models trained for it, and the parameter without model knowledge would silently truncate a vector that must not be truncated. |
| Ollama's `/api/embed` | **Deferred to M5** with the rest of the native surface. |
| Multimodal embeddings | **Deferred.** ollama [#5304](https://github.com/ollama/ollama/issues/5304) and [#4296](https://github.com/ollama/ollama/issues/4296) are the demand; it needs a projector and a content-parts request shape. |
| `-ub` sizing for long inputs | **Known.** `llama-server` forces `n_batch` down to `n_ubatch` in embedding mode and an input longer than one ubatch fails with `exceed_context_size`. The error is passed through with its detail rather than pre-empted, because pre-empting it needs the model's tokenizer. |

