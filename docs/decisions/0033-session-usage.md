# ADR 0033 — What a conversation cost is a measurement, not a stopwatch

- **Status:** Accepted
- **Date:** 2026-07-31
- **Context:** `llama-server` reports token counts *and* durations on the final chunk of every
  response, and this repository already parsed one field out of that block — `cache_n` — while
  discarding the rest. The counts reached the canonical event stream, the three protocol surfaces
  and the `Microsoft.Extensions.AI` adapter, and then `rin run` dropped them: neither
  `RunCommand.StreamAsync` nor `AttachedRun.Exchange` had a case for `UsageReported`, `Completed` or
  `UsageContent`. A user finishing a conversation was told nothing about what it cost, and nothing
  about how fast the machine had been, while every number needed to say both had already been
  measured and delivered.

---

## D0 — The canonical measurement carries durations, and the rates are derived

**Decision.** `InferenceUsage` gains `PromptTokensProcessed`, `PromptMilliseconds` and
`CompletionMilliseconds`. Throughput is a computed property, never a stored one.

**Rationale.** A rate cannot be aggregated. The speed of a conversation is every token it produced
over every millisecond it spent producing them; the mean of the per-turn rates weights a two-token
turn the same as a thousand-token one and is a different, wrong number. Durations are the quantity
that sums, so they are what the canonical shape carries — and a session total and a single turn are
then the same arithmetic performed over different sets, rather than two formulas that can disagree.

**One type, not two.** A separate `InferenceTimings` beside `InferenceUsage` would have to be
threaded through `UsageReported`, `Completed`, three protocol surfaces and the adapter, all of which
already carry `InferenceUsage` and would carry the new fields for free. There is no question
answered by "the tokens without the time".

**Every added field is nullable.** A backend that reported nothing and a backend that measured zero
are different statements, and this repository already holds that rule for `CachedPromptTokens`.

---

## D1 — Only what upstream states is read; nothing is reconstructed by subtraction

**Decision.** `prompt_n` is read from the backend rather than derived as `prompt_tokens` minus
`cache_n`. `predicted_n` is *not* read, because it is the same variable as `completion_tokens`.

**Rationale.** The two cases look symmetric and are not. Upstream computes `predicted_n` and
`completion_tokens` from one variable, `n_decoded` (`server-context.cpp:2051`,
`server-task.cpp:391`), so carrying both would be storing one fact twice. The prompt side is three
separate counters — `n_prompt_tokens` is the task's token count, `n_prompt_tokens_cache` is the
reused prefix length, and `n_prompt_tokens_processed` is incremented as chunks are processed — and
truncation and context shifting are not guaranteed to keep the subtraction true. Measured against a
real worker on a second request sharing a prefix, they happened to agree: `prompt_tokens: 32`,
`cache_n: 15`, `prompt_n: 17`. Agreeing in the ordinary case is not the same as being derivable.

**It is also the honest denominator.** A prefill rate over billed tokens rather than computed ones
would report a conversation getting faster and faster as more of its prompt came from cache.

---

## D2 — The rate is divided once, at the source, and can never be non-finite

**Decision.** `InferenceUsage.PromptTokensPerSecond` and `CompletionTokensPerSecond` return null
when the token count or the duration is zero or absent. No renderer divides.

**Rationale.** Upstream computes `1e3 / t_prompt_processing * n_prompt_tokens_processed` with no
guard, so a zero-length measurement yields an infinity or a NaN. The C++ JSON writer turns those
into `null` on the way out; `System.Text.Json` **throws** rather than writing one. A guard at each
of the three or four places a rate is rendered is a guard that will be forgotten at the fourth; a
guard at the single point of division cannot be.

---

## D3 — The OpenAI surface publishes `timings` under upstream's names, minus the reciprocals

**Decision.** The trailing usage frame and the non-streamed response carry a `timings` object with
`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms` and
`predicted_per_second`. Upstream's `prompt_per_token_ms` and `predicted_per_token_ms` are not
published.

**Rationale.** There is no other channel for throughput on this surface — the specification has no
field for it — and this daemon renders rather than proxies (ADR 0005), so the block has to be
written deliberately or not exist. Under upstream's names, a client already written against
`llama-server` finds what it looks for instead of a second spelling of the same fact.

**The omitted two are reciprocals nobody reads.** Measured across llama.cpp's own tree,
`per_token_ms` appears only in the producer and its documentation — not in its web UI, its tests or
its benchmark script, all of which read `per_second`. A field this surface emits is a field it has
to keep correct forever.

**Streamed and complete are one fact.** Both shapes are built by the same function, because
answering them separately is how they come to disagree.

**Anthropic and Responses are deferred.** llama.cpp added timings to its Responses stream in
[#25348](https://github.com/ggml-org/llama.cpp/pull/25348) and this repository can follow, but
neither surface has a consumer here yet, and an unused wire field is a claim with nothing checking
it.

---

## D4 — The measurement crosses `Microsoft.Extensions.AI` in `AdditionalCounts`, with one reader

**Decision.** `UsageDetails.AdditionalCounts` carries the reused prefix and the two durations under
the wire's own key names. The writer is internal; `ToInferenceUsage` is public.

**Rationale.** `UsageDetails` models three token counts and nothing else, and `AdditionalCounts` is
exactly what it offers for a provider measurement that is not one of them. The facade exposes only
`IChatClient`, so this is the only route an attached `rin run` has to the durations — and a package
consumer holding an `IChatClient` against this daemon has the same need, which is why the reader is
public and the writer is not.

**They live in one file and are pinned by a round trip.** Two spellings of one fact drift; a test
asserting `Record` then `ToInferenceUsage` returns the original value is what stops it.

**Sub-millisecond measurements round up, not down.** The dictionary holds integers, and rounding a
fast turn to zero would be read back as "measured, and it took no time" — which D2's guard then
rejects, turning a fast turn into an unreported one.

---

## D5 — The summary is a session total, printed once, and never in a pipe

**Decision.** `rin run` prints one summary as the conversation ends. `rin run <model> "<prompt>"`
prints none. Nothing is printed when standard output is redirected.

**Rationale.** ollama prints per-response statistics behind `--verbose`; that is a different
feature, and printing them every turn puts six lines between a question and its answer. A total is
the thing a person wants once, at the end, and it is the only shape that says anything a single
turn could not.

**A single prompt is not a conversation.** There is nothing to accumulate over, and its output is
routinely the input to something else.

**No wall clock.** ollama's per-response metrics include `total_duration` and `load_duration`. The
first does not survive being made per-session — a conversation's wall clock is mostly a measurement
of how long the person took to type — and the second is already reported by `rin run`'s own
`ready in 1.5s`. Everything else it prints (`prompt_eval_count`, `prompt_eval_duration` and its
rate, `eval_count`, `eval_duration` and its rate) is here, plus the reused-prefix count it has no
field for and has an open request to add
([#16138](https://github.com/ollama/ollama/issues/16138)).

**A transcript is the answer.** `rin run model "p" > a.md` wants the answer, not a report appended
to it. ollama writes decoration into redirected output —
[#16785](https://github.com/ollama/ollama/issues/16785),
[#16840](https://github.com/ollama/ollama/issues/16840), both open — and this repository's answer
renderer already reads `Console.IsOutputRedirected` for the same reason, so the summary reads the
same flag rather than introducing a second rule.

---

## D6 — Leaving by Ctrl+C is leaving, and the summary survives it

**Decision.** The chat loop catches `OperationCanceledException` from a turn, records it as a turn
that reported nothing, and falls out of the loop to print the summary.

**Rationale.** Without it the exception unwinds past every remaining statement to `Main`'s exit
code, so the one thing the feature exists to print would never appear for the users who stop a run
part-way — which is llama.cpp [#1021](https://github.com/ggml-org/llama.cpp/issues/1021), "the
timing stats do not print when you use CTRL+C to exit interactive mode", fixed there for the same
reason. `/exit`, a closed standard input and Ctrl+C are three ways of ending one conversation and
now leave through one place.

---

## D7 — A turn that reported nothing is counted and named, not omitted

**Decision.** `SessionUsage` keeps a count of turns that ended without counts, and the summary says
the total is short.

**Rationale.** A cancelled stream never delivers the trailing frame that carries the counts, and a
turn that failed mid-answer may have produced tokens too. Silently dropping them makes the total
wrong in the direction nobody would suspect — a number that is quietly low is worse than a number
with a caveat, because only one of them can be checked.

**Failed and interrupted are one case.** Both are "ended before reporting", the remedy is the same
(nothing), and a rule distinguishing them would exist only to word two sentences differently.

---

## D9 — A severed connection is a fourth way out, and it was crashing the run

**Decision.** `RunCommand.StreamAsync` catches `IOException` and `HttpRequestException`, ends the
turn and lets the conversation continue — the behaviour the attached path has always had.

**Rationale.** Found by killing a worker part-way through an answer on a real terminal: the socket
carrying the stream is severed rather than closed, nothing turns that into a canonical
`InferenceEvent.Failed`, and the exception escaped the chat loop as an **unhandled exception with a
stack trace**. It predates this change — the private path never had the catch its attached twin
did — but it is the same defect D6 addresses: a way of ending a conversation that skips everything
printed on the way out. A feature whose claim is "the summary appears however the run ends" has to
own every way it can end.

**The turn ends, not the session.** The scheduler can restart a worker, and the attached path
already decided this for the same reason; two placements disagreeing about it is what keeping one
chat loop is meant to prevent.

---

## D8 — Billing totals and timing totals accumulate separately

**Decision.** A turn's tokens count towards a rate only when that turn was also timed.

**Rationale.** A backend that reports counts and no durations — a future second backend, or a daemon
older than this change — still adds to what the conversation cost. Adding its tokens to a numerator
whose denominator excludes them inflates every rate the session reports, and the error grows with
the proportion of untimed turns, so it would look like a plausible number rather than a broken one.
