# ADR 0007 — Three protocols, and Ollama is not one of them

- **Status:** Accepted
- **Date:** 2026-07-26
- **Context:** The protocol set has been carried since ADR 0001 D5 as "OpenAI Chat Completions,
  OpenAI Responses, Ollama NDJSON, Anthropic Messages". OpenAI Chat Completions shipped in M2 and
  the rest sat in M5. Before any of them is built, the set itself is worth deciding rather than
  inheriting.

---

## D0 — The surface is OpenAI Chat Completions, OpenAI Responses and Anthropic Messages

**Decision.** Ship exactly three wire protocols. Drop the Ollama-native `/api/*` surface from the
roadmap; it is not deferred, it is not planned.

**Rationale.** Two of the three are the same vendor's, and the third is the only other one clients
actually target. What Ollama's surface would add is compatibility with tools written against
Ollama specifically — and those tools overwhelmingly speak OpenAI as well, because Ollama itself
ships an OpenAI-compatible layer for exactly that reason.

The cost side is not small. Ollama's native API is NDJSON rather than SSE, its request and response
shapes are its own, and `AGENTS.md` requires a protocol to be implemented whole before it is claimed
— streaming, tool calls, cancellation, usage. That is a full adapter and a full conformance suite,
permanently maintained, to reach clients that a surface we already have reaches.

It also sits badly with what this project is. `AGENTS.md` opens with "not another Ollama"; carrying
its wire format would make this a re-implementation of the thing the positioning explicitly rejects,
and would invite the comparison on the axis where there is nothing to win.

**Trade-offs.** Tools that hardcode `/api/chat` will not work, ever, rather than eventually. That is
the honest version of a state that already existed — the surface was never built, and calling it
"deferred" cost a line in every gap table and a rule in the pitfalls file for a route nobody was
going to write.

---

## D1 — What this changes, and what it does not

**Decision.** Update the roadmap, the source-tree rule, the canonical stream's own documentation and
the website. Delete the pitfalls entry about NDJSON framing. Do not touch ADR 0001 or ADR 0005
without preserving the rationale for the current protocol scope.

**Rationale.** The distinction is between records and live statements.

ADRs record what was decided and why *at the time*; rewriting one to match a later decision destroys
the reason the later decision was needed. Both get a forward-pointing note instead. Investigation
notes are explicitly point-in-time snapshots (`AGENTS.md`), so they stay as written.

The roadmap, `docs/source-tree.md`, the `InferenceEvent` remark and the website are live statements
of intent, and a live statement that is no longer true is worse than no statement.

The pitfalls entry — "DON'T return OpenAI SSE from an Ollama-native route" — is now a rule about a
route that will never exist. This file's own standing instruction is to delete an assertion the
moment it stops being true, so it goes rather than being kept as trivia.

**Trade-offs.** None. This is bookkeeping that the "documentation must match" rule requires.

---

## D2 — Nothing about the canonical stream changes

**Decision.** Keep `InferenceEvent` exactly as it is. Do not simplify it now that one protocol is
gone.

**Rationale.** The seam exists because there is more than one protocol, and three is still more than
one. Two of the three are also the ones it was hardest to design for: Anthropic Messages has a
distinct thinking channel and `input_json_delta` for tool arguments, and OpenAI Responses has
reasoning items and its own event vocabulary — which is precisely why reasoning was kept as a
separate channel rather than merged into the text (ADR 0001 D5) and why tool arguments stream as
fragments (ADR 0005 D2).

One gap is worth recording now rather than discovering later: Anthropic reports `stop_sequence` as a
distinct stop reason and names which sequence matched, while `InferenceFinishReason` has only
`Stop`, `Length`, `ToolCalls` and `Cancelled`. That is a canonical-model addition the Anthropic
adapter will need, and ADR 0001 D5 already says a protocol feature with no canonical representation
must be added to the canonical model first.

> **Update (ADR 0017 D2).** It turned out not to be. When the adapter was built, the backend was
> measured to report one finish reason for an end-of-sequence token and for a matched stop string
> alike, and to remove the matched string from the output — so the addition would have been an enum
> member and a field nothing could ever populate. The canonical model is unchanged and the surface
> reports `stop_sequence` as an explicit null instead. Left here as written, because it records what
> was known before the measurement.

**Trade-offs.** None today. The note above is the whole point of writing this down before the
adapter is built rather than during it.

