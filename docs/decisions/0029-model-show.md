# ADR 0029 — A model's own account of itself is a separate question from what it costs

- **Status:** Accepted
- **Date:** 2026-07-30
- **Context:** This repository parses a GGUF header on every `fit` and every load, reads
  `tokenizer.chat_template` from it to decide capabilities, and then shows none of it. A user
  debugging "why doesn't tool calling work with this model" had nothing to look at. Worse, the
  capability derivation read one template where upstream reads two, so it could be wrong in exactly
  the case somebody would be debugging.

---

## D0 — `show` is a sibling of `fit`, not a flag on it

**Decision.** A new command, `rin show <model>`, reporting identity, context, templates and
tokenizer facts.

**Rationale.** "Does this fit on this machine" and "what is this" are different questions with
different answers, and one command answering both would need to be told which was being asked.
`fit` already mentions the architecture and capabilities on the way past its arithmetic; that is
incidental to its job, and growing it into an inspector would make every fit print a tokenizer.

**It reads the file, not a running worker.** `llama-server` does publish some of this over HTTP —
`GET /props` carries the active chat template and the loaded context, `GET /v1/models` carries
`n_ctx_train`, `n_embd` and `n_params` — but not the named templates, the token ids, the
architecture or any identity field. And a model that has never been loaded has no server to ask,
which is the state a model is in when somebody is deciding whether to run it.

---

## D1 — Every template is listed, and each is marked with whether anything applies it

**Decision.** `rin show` lists every `tokenizer.chat_template*` key the file carries, names them as
upstream does, and says which are applied.

**Rationale.** This is the finding the command was written for. Upstream reads **two** templates,
not one:

- `tokenizer.chat_template`, the plain one, and
- `tokenizer.chat_template.tool_use`, which `common_chat_templates_init` asks for by name —
  `llama_model_chat_template(model, "tool_use")` — and applies **instead** of the plain one whenever
  a request carries tools.

Reading only the plain one is ollama
[#11621](https://github.com/ollama/ollama/issues/11621), 79 reactions: Qwen3-Coder published its
tool-call syntax in the named template, ollama ingested only the default, and tool calling silently
returned nothing. Nothing in any tool's output would have revealed it.

**Names that nothing applies are still listed, marked "carried, never applied."** A `fim` template
is a fact about the file. Hiding it would leave somebody who knows it is in there wondering whether
this reader saw it, and showing it as active would be a lie.

---

## D2 — The capability derivation reads every template that can be applied

**Decision.** `Tools` and `Reasoning` are derived from the plain template **and** from `tool_use`,
and a file carrying only a named template is still a chat model.

**Rationale.** This is a defect fix, not a display change. Before, `ReadCapabilities` inspected
`tokenizer.chat_template` alone, so a model whose tool syntax lives in the named template was
reported by `rin fit` as having no tools — while the worker, which reads both, served tool calls
from it perfectly well. The product disagreed with itself about the same model.

The consequence here was milder than ollama's because nothing in this repository *gates* on the
`Tools` capability — it is displayed, not enforced — so the effect was a wrong line of output rather
than a broken feature. That is worth stating precisely rather than overclaiming.

Verified by re-introducing the defect: narrowing the derivation back to the plain template fails
`Capabilities_FindToolsInTheNamedTemplateToo` and
`Capabilities_AreChatCapableWhenOnlyANamedTemplateExists`.

---

## D3 — What is shown is what a failure needed

**Decision.** Identity and provenance, trained context with its extension, the templates, and the
tokens that frame a turn. Not the vocabulary, not the tensor list, not `general.description`.

**Rationale.** Each section has a citation behind it:

- **Templates** — ollama#11621, above.
- **Context** — ollama [#1005](https://github.com/ollama/ollama/issues/1005), 87 reactions, where a
  model trained at 128K silently ran at 2048. A stored file can answer half of that question, and
  saying which half is the point: this is what it was *trained* at, and `rin ps` reports what a
  running copy was *loaded* at.
- **RoPE extension** — "trained for 8K and stretched to 128K" and "trained for 128K" are different
  facts about one number, and only one explains quality falling off before the limit.
- **Tokens** — ollama [#16892](https://github.com/ollama/ollama/issues/16892), generation that never
  stops because the declared end-of-sequence token is not the one the template emits. Nothing else
  on screen distinguishes that from a verbose model.
- **Provenance** — source, revision, digest, base model and licence, which the manifest has and a
  model file does not. It is the half of "what do I actually have" that ollama's own `show` cannot
  answer at all.

**Excluded on purpose.** The vocabulary is 150,000 rows. The tensor list is several hundred and
answers nothing a person asks. `general.description` is measured absent far more often than
present. `ollama show --verbose` prints the second and third; that is a dump, and `gguf_dump.py`
already exists for people who want one.

---

## D4 — A template is written raw

**Decision.** `--template [name]` writes the Jinja source to standard output with no framing, and
with no truncation.

**Rationale.** A template is what people compare when a prompt comes out wrong, so it has to be
redirectable into a file and diffable against another model's. A rendering of one is not comparable.
Truncating it would defeat the only use it has — these are 2–4 KB and the interesting part is rarely
at the top.

`--template` with no name reads the applied one, because naming a template you have not seen listed
is the harder half and the summary lists them. An absent name is refused with the list of what the
file does carry, rather than with an empty output.

---

## Consequences

- `rin fit` now reports tools for a model whose tool syntax lives only in the named template. That
  is a changed line of output, and the previous one was wrong.
- Two more presentation rules earned their place by being got wrong first and caught by running the
  command: a 71-character digest printed whole wraps to a line of its own leaving the indent
  dangling, so it is shortened through the middle; and a token id is a name rather than a quantity,
  so `151,645` was replaced with `151645` — a string that can be pasted back into a tokenizer.
- Nothing here needs a worker, a network, or a loaded model, so the command works on a machine with
  no backend installed.
