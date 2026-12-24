# ADR 0034 — A profile is how a model is loaded, and the prompt comes with it

- **Status:** Accepted
- **Date:** 2026-07-31
- **Context:** ollama has Modelfiles; the SillyTavern ecosystem has character cards. The question was
  whether this project needs an aggregate configuration of its own — something a user can name, run
  directly, and hold a conversation with immediately. The research said yes, but for a reason
  neither upstream states: **no wire protocol can express how a model is loaded**, and this project
  had no other channel for it.

## The gap, measured in this repository

Every daemon path called `new ModelLoadOptions()` — all five inference routes and `POST /models/load`
alike. Context length, layer offload, cache width, concurrency and keep-alive were therefore fixed
at their defaults for every API client, every .NET consumer in Client mode, and every preload. The
three protocols this project serves have no field for any of them, so no amount of protocol work
could have fixed it.

There was also no system prompt anywhere in the codebase, and `rin run` had no `--system`.

ADR 0008 D11 declined to put load options on the facade, reasoning that "a setting honoured in one
mode and ignored in the other is worse than not having it", and pointed at `rin run` and `rin serve`
as where those decisions are made. `rin serve` could not make them. That hole is what this closes,
and the reasoning survives intact: a **named** binding both sides resolve is the one shape that
cannot be honoured in one mode and ignored in the other.

## What upstream has

`llama-server`'s router mode already accepts `--models-preset`, an INI file with a `[*]` global
section and one section per model whose keys are CLI argument names (`tools/server/README.md`,
`docs/preset.md`). Precedence is router CLI arguments, then the model's section, then the global
section — and that global section is presently broken:
[#17948](https://github.com/ggml-org/llama.cpp/issues/17948) open,
[#17959](https://github.com/ggml-org/llama.cpp/pull/17959) a partial fix,
[#18169](https://github.com/ggml-org/llama.cpp/issues/18169) still open.

It **cannot carry a system prompt**: `-sys` / `--system-prompt` is excluded from the server example
(`common/arg.cpp:1651-1660`). ollama's Modelfile can, but only by creating a derived model, and its
`SYSTEM` is replaced wholesale by any request that sends one (`server/routes.go:520-532`).

## D1 — A profile carries load options, a system prompt, a message prefix and sampling defaults

**Decision.** Those four, and nothing else.

**Rationale.** Load options are the gap no protocol can express. A system prompt is what no upstream
preset can carry. Sampling defaults fill in what a request left unset — and are reachable here only
because `OpenAiChatTranslator` passes nulls through rather than substituting, which is precisely
what makes ollama's Modelfile `temperature` unreachable for OpenAI clients: `openai/openai.go:594`
hard-codes `1.0` when the request omits it, overriding the model's stored `0.8`.

The message prefix was initially rejected as "conversation content" and that was wrong. A fixed
user/assistant pair is exactly as stateless as a system prompt, ollama applies its `MESSAGE` blocks
at the same layer (`server/routes.go:~532`), and role-tagged examples teach an output format in a
way a system message cannot — which is what a small local model needs most. Its cost is also lower
than it looks: a fixed prefix is what `llama-server`'s prefix cache reuses, so it is paid once.

## D2 — Rejected: templates, adapters, and everything a character card is for

**Decision.** No `TEMPLATE` override, no `ADAPTER`/`DRAFT`, and none of the character-card surface —
greetings, alternate greetings, personas, scenarios, example-dialogue blocks, assets, `{{char}}`
macros or lorebooks.

**Rationale.** A template override is a whole failure class imported to fix somebody else's bug:
ollama now silently prefers a GGUF's embedded Jinja template over the user's hand-written `TEMPLATE`
(`server/images.go`, `shouldPreferChatTemplate`), and getting one's own template back requires a
global environment variable.

Character cards were researched directly against the V2 and V3 specifications. Roughly 55–60% of a
card is roleplay-specific and needs a session to mean anything; the specification's own language
addresses "frontends"; and **every** current consumer is a chat UI (SillyTavern, RisuAI, Agnai) —
no infrastructure layer anywhere consumes one. Decisively, a character card has **no sampling or
load parameters at all**, so it cannot answer the question this feature exists to answer. The two
are complementary, not competing.

A lorebook is a keyword-triggered retrieval system with a token budget. That is a product, not a
configuration field, and it is SillyTavern's single largest source of user confusion.

## D3 — The document is Markdown with front matter

**Decision.** `<name>.profile.md`: a front matter block of `key: value` settings, then prose. The
system prompt is the body before the first `## user` or `## assistant` heading; each such heading
starts a message.

**Rationale.** The document is overwhelmingly prose, and every alternative makes prose the awkward
part. JSON has no multi-line string, so a prompt becomes one escaped line no diff can read. YAML
puts the prose under a key, so it must be indented — and pasting in text carrying its own
indentation is a hazard. TOML quotes each block and scopes top-level keys under whichever table
precedes them. Markdown puts the prose at column zero, makes code samples ordinary fenced blocks,
and is already rendered by every editor. It is also what this repository itself uses for
`.github/instructions/*.instructions.md` and `website/`, and what the ecosystem converged on:
Google's dotprompt, VS Code's `.prompt.md`, Cursor's `.mdc`, `AGENTS.md`.

**Rejected: Handlebars-style `{{role "user"}}` markers.** They do not remove the collision — a
prompt discussing templating contains `{{` — and Handlebars' escapes are more obscure than
Markdown's. More seriously, adopting the syntax of a template engine while shipping no variable
substitution documents a behaviour the code cannot deliver, which is the `MarkdownParseOptions.Emoji`
mistake this repository already made and deleted. Variable substitution is the `{{char}}`/`{{user}}`
macro layer D2 deliberately excluded.

**Rejected: referencing `Rodel.Inference.Markdown`.** It is `IsPackable=false` and `Core` is
packable, so the reference would ship a package missing an assembly. The parser is a line scanner
instead — which preserves the property that matters, because fenced content stays opaque.

## D4 — A fence is opaque, and only `user` and `assistant` separate

**Decision.** A heading inside a fenced code block is content. An indented heading is content. Only
a level-two heading whose text is exactly `user` or `assistant` separates; `\## user` escapes one,
and the backslash does not reach the model. A level-two `system` or `tool` heading is **refused**.

**Rationale.** The realistic way somebody writes `## user` into a prompt is by showing what the
format looks like, which puts it in a fence — so the one case that matters cannot misfire. A `##
system` heading is what somebody who knows the three roles will write, and reading it as prose would
silently append its content to whichever message preceded it; refusing names the mistake. Every
other heading, `## Rules` included, is ordinary text.

The residual risk — a genuine `## user` heading in prose — is accepted because it is visible:
`rin profile show` prints the parsed structure, so the message count is wrong the first time it is
looked at. A format whose parse could not be inspected would not have been worth the risk, which is
why `show` is not optional.

## D5 — System prompts are joined, into exactly one message

**Decision.** The profile's prompt, then the caller's leading system message(s), joined by a blank
line into a single system message. A caller's system message that is not at the front is left where
it is.

**Rationale.** Replacement is ollama's rule, and it means any client that sends a boilerplate system
message of its own — many do, unasked — silently erases the instruction the profile exists to carry.
The character card specification reached the same conclusion from the other direction, inventing an
`{{original}}` placeholder so a card could augment rather than replace.

One message rather than two, because that is the only shape all three protocols can express:
Anthropic's `system` is a single top-level field and the Responses API's is `instructions`. It is
also what chat templates expect — Gemma's has no system role at all and folds the content into the
first user turn.

Verified against a running daemon by prompt-token count, which is model-independent: a bare model
answered "hi" at 9 prompt tokens; with a caller system message, 19 — the message costs 10 including
its role wrapper. Through the profile: 166, and 172 with the same caller system message. The
caller's text cost **6** rather than 10, which is the signature of being folded into an existing
message. Replacement would have lowered the count; a second system message would have added 10.

## D6 — Sampling merges field by field; load options are one ordered list

**Decision.** Sampling: the caller's value wins per field, and a caller's non-empty stop list
replaces the profile's. Load: command line, then profile, then the backend's default.

**Rationale.** Taking whichever object is non-null whole would make a caller who set only
`temperature` lose everything else the profile carried. The load list is one ordered list rather
than nested fallbacks for the reason `StorePaths` is: a fallback passed in as another setting's
default silently lands below every earlier tier, and that is the only precedence defect this
repository has had.

## D7 — A profile does not force a private worker

**Decision.** `rin run <profile>` may attach to a service. Only a **command-line** `--ctx` or
`--gpu-layers` forces a private worker, as ADR 0010 D1 already says.

**Rationale.** ADR 0010 refuses to compare a pinned value against a resident one, because that rule
exists only to disambiguate the optimisation that created it. A profile needs no comparison: the
service resolves the same document from the same directory, so its worker was built the same way.
The identity is the name.

**No revision comparison is recorded either.** `SchedulerPolicy` already compares `ModelLoadOptions`
field by field, so an edited profile simply fails the reuse predicate and the worker is rebuilt —
a revision check would restate a decision the scheduler already makes.

An `InferenceProfile.Revision` digest was written, and then **deleted during the closing review**.
It had been added for the attach rule above; once that rule was correctly dropped, nothing compared
it and it survived on inertia, displayed in one place where `rin profile show` already prints the
file path — which answers "is this the document the daemon read" more directly. A `required`
property on a packable assembly that nothing reads is the shape this repository already hunts in
`ModelCapabilities.Speculation` and `ModelLayerRole.Draft`.

## D8 — A profile carrying a prompt is refused on the embedding and rerank routes

**Decision.** A profile whose settings are load options only works everywhere. One with a system
prompt or a message prefix is refused on `/v1/embeddings` and `/v1/rerank`.

**Rationale.** Those routes have no conversation to apply a prompt to. Loading the model the profile
names while quietly dropping the rest of it is the "setting silently ignored" failure this whole
feature is shaped around — LM Studio
[#1389](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1389) (a preset applying only its
structured-output fields over the API) and
[#1463](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463) (JIT loading ignoring saved
per-model settings) are that failure shipped.

## D9 — Unknown settings are refused, not warned about

**Decision.** An unrecognised front matter key fails the parse, naming the line and listing the
valid keys. So does a malformed value, a duplicate key and a name that is not filesystem-safe.

**Rationale.** ollama's `Options.FromMap` (`api/types.go:1017-1098`) logs `invalid option provided`
and continues, so `num-ctx` for `num_ctx` is discarded with only a server-side warning. A refusal at
the moment the document is read is the cheapest possible place to catch it.

A front matter line with **no colon at all** is reported as an unclosed front matter block rather
than as a malformed setting: a real typo still carries its colon, so a colon-free line is the body,
and naming the setting syntax would point at prose and complain about the wrong thing. Found by a
test that expected the other message.

## D10 — Profiles live beside the models, and are listed as themselves

**Decision.** `<models-dir>\profiles\<name>.profile.md`. They appear in `/v1/models` marked
`owned_by: rodel-inference-profile`, and answer `GET /v1/models/{id}` under their own name.

**Rationale.** Not `%LOCALAPPDATA%\config.json`: a service runs as `LocalService` and cannot see the
user's, which is the trap ADR 0009 already sprang once with the discovery file. The model store is
granted read to the service account at install, and profiles then move as a unit when
`RODEL_INFERENCE_MODELS` moves.

Marked rather than merged in unmarked, because ollama's derived models are indistinguishable from
pulled ones in `ollama list`, and a client rendering a picker has no way to explain what it is
offering. A profile answers under its own name because that name is what carries the settings —
resolving it to the model underneath would hand back an id that loses them.

`rin profile new` refuses a name that is already a stored model, which is the write-time half; the
read-time rule is total and unambiguous — a profile is looked for first, and every surface that
resolves a name says which answered.

## Consequences

Ten routes and `rin run` can be told how to load a model, which nothing could do before. Tests go
from 1200 to 1236. The command surface pin gained a `(required)` rendering, because `--model` on
`rin profile new` is the first required option in this CLI and the pin could not previously see the
difference between required and optional — a breaking change it would have missed.
