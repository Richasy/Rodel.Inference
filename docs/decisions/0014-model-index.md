# ADR 0014 — A short name is a model, and the tag is always a quantization

- **Status:** Accepted
- **Date:** 2026-07-27
- **Context:** Until now every model had to be named in full — `hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M`.
  `ModelResolver` refused anything shorter with a message saying the index had not shipped yet.
  This is that index: what it contains, how a name resolves against it, and what happens when it
  cannot be reached.

---

## D0 — The tag means one thing everywhere

**Decision.** An alias is the model's whole name (`qwen3.6-27b`), and whatever follows a colon is a
**quantization**, exactly as it is on a qualified reference.

```
rin run qwen3.6-27b                                   the model, default quantization
rin run qwen3.6-27b:Q5_K_M                            the model, a chosen quantization
rin run hf:unsloth/Qwen3.6-27B-GGUF:Q5_K_M            the same thing, said in full
```

**Rationale.** The alternative, and the shape the roadmap sketched, was ollama's `family:size` —
`qwen3.6:27b`. It reads well and then has nowhere to put the quantization: either a third segment
(`qwen3.6:27b:Q4_K_M`), or a separate `--quant` option that says what a colon already says
elsewhere. One symbol would mean a size here and a quantization there, and `ModelReference` would
need a rule to tell them apart.

That conflation is a documented cost upstream rather than a hypothetical one. ollama's `:4b` denotes
a size variant whose quantization its library team chose, so a user cannot see what they are about
to download; llama.cpp's `-hf owner/repo` silently selects `Q4_K_M`, then `Q8_0`, then whatever
sorts first (`common/download.cpp`, `find_best_model`), and says so only at debug verbosity.

Deriving `family` and `size` mechanically is also messier than it looks. Measured on the hub,
`google/gemma-4-E4B-it` has a size token of `E4B`, `deepseek-ai/DeepSeek-V4-Flash` has none at all,
and role suffixes (`-it`, `-Instruct`) would need their own vocabulary to strip. The whole-name
alias needs none of that: lowercase the base model's own name.

**Trade-offs.** `qwen3.6-27b` is four characters longer than `qwen3.6:27b` and less familiar to
somebody arriving from ollama. In exchange there is no third segment, no extra option, no naming
vocabulary to maintain, and no change to the reference parser.

---

## D1 — The base test is first-party, not terminal

**Decision.** A candidate is admitted when its declared base's chain reaches its root **without the
owner changing**. Replaces ADR 0002 D1's requirement that the declared base be *terminal*.

**Rationale.** Measured against the live hub, the terminal rule rejects almost everything anybody
runs, because publishers derive their own instruction-tuned releases from their own pre-training
checkpoints. Five of twelve popular bases were not terminal:

```
Qwen/Qwen3.5-4B              -> base_model:finetune:Qwen/Qwen3.5-4B-Base
google/gemma-4-12B-it        -> base_model:finetune:google/gemma-4-12B
google/gemma-4-26B-A4B-it    -> base_model:finetune:google/gemma-4-26B-A4B
google/gemma-4-31B-it        -> base_model:finetune:google/gemma-4-31B
Qwen/Qwen-AgentWorld-35B-A3B -> base_model:finetune:Qwen/Qwen3.5-35B-A3B-Base
```

The rule as written would have excluded `unsloth/Qwen3.5-4B-GGUF` and every GGUF Gemma 4.

Following the chain and requiring one owner keeps every rejection the terminal test was for.
Verified against nine chains read from the hub: the first-party tunes above are admitted, while
`prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v1` (owner changes to `Qwen`),
`Jackrong/Qwopus3.6-35B-A3B-v1` (through `unsloth` to `Qwen`) and `rinna/llama-3-youko-8b` (to
`meta-llama`) are all rejected. The **whole** chain is needed, not one hop: an organisation's own
tune of its own tune of somebody else's model looks first-party until the second hop.

ADR 0002 D1's other three tests survive unchanged, and test 4 still earns its place — the hub's
seventh most downloaded GGUF repository is `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`
at 1,927,138 downloads, which declares a genuine first-party base and is rejected only because
`Uncensored` is not quantization vocabulary.

---

## D2 — The alias names the model, and the plain repository wins

**Decision.** The alias is the base model's own name, lowercased. Several repositories quantize one
model, so they are ranked: the model's own publisher first, then a short list of quantizers, then
**the name that adds least**, then downloads, then the repository name.

**Rationale.** Naming the model rather than the quantizer is what makes the alias stable when a
different quantizer wins tomorrow. The ranking is a tie-break between quantizations of the *same*
weights, so a wrong pick yields noise rather than a different model — which is what keeps it cheap.

"Adds least" comes from running it. The first real crawl resolved `qwen3.6-27b` to
`unsloth/Qwen3.6-27B-MTP-GGUF` — a multi-token-prediction build with 3,012,575 downloads against
750,162 for the plain `unsloth/Qwen3.6-27B-GGUF`. Both are admitted and both are the same weights,
but somebody typing a model's name means the model, not a variant of it. Preferring the shortest
extension is the rule admission already applies, used to choose instead of to reject.

The final key is the repository name, so the index is a total order and therefore reproducible.
ollama's eviction victim came from Go's map iteration order and "varied across runs and platforms"
([#10185](https://github.com/ollama/ollama/pull/10185)); an index that cannot be diffed cannot be
reviewed.

**Rejected.** Ranking by downloads alone. Measured while writing ADR 0002 and again here, popularity
puts modified derivatives at the top.

---

## D3 — Discovery degrades; it never fails

**Decision.** Three tiers, in order: a copy cached on disk, refreshed on a twelve-hour interval with
a conditional request; the snapshot embedded in the release; and an empty index. A failed refresh is
reported and the previous answer is used. **The age is always printed.**

**Rationale.** Coupling execution to a live index is the most expensive failure in this space.
ollama [#8873](https://github.com/ollama/ollama/issues/8873) — 78 reactions, 191 comments — is a
registry incident during which users could not run models **already on their disks**, because every
run re-validated a manifest over the network. Foundry Local
[#341](https://github.com/microsoft/Foundry-Local/issues/341) is the same shape on an aeroplane, and
LM Studio [#1315](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1315) is a discovery
pane that shows "0 models" when its live query returns nothing, which is indistinguishable from
there being nothing to find.

**A qualified reference never touches the index at all.** That is the property that keeps the index
from becoming a single point of failure, and it is why `CommandContext.ResolveAsync` consults it
only for a name that needs it.

**Staleness is disclosed, never hidden.** `rin doctor` prints the index's age and where it came
from, and `rin run` prints it whenever an alias was resolved.

---

## D4 — The index is published by CI and reproducible by anyone

**Decision.** A scheduled job runs `rin index build` and attaches the result to a rolling GitHub
release. The same command ships in the CLI.

**Rationale.** The crawl belongs in CI because clients must not be coupled to registry API shapes or
rate limits (ADR 0002 D3). It ships in the CLI because an index nobody outside CI can rebuild is the
curated list this project declines to maintain, wearing a different hat — anybody can run the same
command and diff the result against what was published.

A release asset carries an entity tag, so an unchanged index costs a round trip and no body. The job
refuses to publish an implausibly small index: replacing every client's working copy with an empty
one is the one failure a refresh must not be able to cause.

**The snapshot is not committed.** It is generated at release time and embedded then. A daily-changing
generated artifact in version control is churn, and `rin doctor` reports its absence rather than
hiding it.

---

## D5 — The endpoint is configurable in the file only

**Decision.** `config.json` may name a different index endpoint (`rin config set --index`). There is
no environment variable.

**Rationale.** The default is served from GitHub, which is unreachable on exactly the networks that
need ModelScope — the same reason ADR 0013 makes the hub endpoint configurable. But ADR 0013 chose
`HF_ENDPOINT` because users already had it set; there is no standard variable for this, so a new one
would be a name that has to be discovered before it can be used. The configuration file is the tier
that matters anyway: a service runs as `LocalService` and never sees a shell variable.

---

## D6 — A quantization is matched, not searched for

**Decision.** `SelectFile` compares the requested quantization against the one the file name
declares. It no longer matches a substring of the path. When nothing matches, the error names what
the repository does publish.

**Rationale.** A substring match means `Q4_K` silently selects `Q4_K_M`, and a caller who asked for
one quantization and received another has no way to tell. llama.cpp is stricter than a substring for
the same reason — its pattern requires a separator — and when nothing matches it lists the
repository's GGUF files rather than substituting something.

---

## D7 — Once stored, an alias is pinned

**Decision.** Nothing re-resolves an alias that the store already holds. `rin run qwen3.6-27b` reads
the manifest recorded under that name and never consults the index again.

**Rationale.** This falls out of the store being keyed by the reference as written, and it is worth
recording because the alternative is a real upstream gap: ollama's ETag-based staleness detection
([PR #2179](https://github.com/ollama/ollama/pull/2179), 32 reactions) has been open since January
2024 and never shipped, so a repointed tag silently changes what a name means. Here the index can
recommend a different repository tomorrow without changing what is already on disk.

---

## D8 — A GGUF in a repository is not necessarily a model

**Decision.** A file is a model only when its name, after any directory, contains none of `mmproj`,
`imatrix`, `mtp-`, `eagle3-` or `dflash-` — upstream's rule, from `gguf_filename_is_model` in
`common/download.cpp`.

**Rationale.** Found by running the crawl. `unsloth/gemma-4-12b-it-GGUF` ships
`MTP/mtp-gemma-4-12b-it-Q8_0.gguf`, 465 MB of multi-token-prediction draft weights. The previous
rule excluded only names *starting* with `mmproj`, so this was read as the repository's `Q8_0` — it
became the smallest quantization in the index and hid the real 13 GB file. `rin run
gemma-4-12b-it:Q8_0` would have downloaded something that is not the model, and nothing would have
said so.

Two details matter and both come from upstream: match the **file name** rather than the path,
because publishers use subdirectories; and match a *contains* rather than a prefix, because they
prefix inconsistently. The same change also excludes `imatrix` calibration data, which was being
indexed as a model too.

---

## Consequences

- `IModelSource` gains `ListAsync` and `GetBaseModelAsync`. The second exists because walking a base
  chain needs the declaration and nothing else: reading full artifacts made a crawl of three hundred
  repositories take over twelve minutes.
- `ModelScopeSource` now reads `BaseModelRelation` instead of assuming that a repository declaring a
  base is a quantization. The field was there all along, using Hugging Face's vocabulary, which is
  what makes the structural filter registry-neutral as ADR 0002 D4 claims. A record that declares no
  relation is now `Unknown` and therefore not admitted: admission needs evidence.
- A crawl of 60 candidates admitted 27 models in 2m28s and produced 54 KB. A daily job at
  `--top 500` is on the order of twenty minutes and a few hundred kilobytes.

## Deferred

- **Fit facts in the index.** `rin doctor` cannot yet say what this machine can comfortably run,
  because predicting that needs GGUF hyperparameters and the index carries none. The schema is
  versioned and the fields are additive; reading GGUF headers over HTTP range requests belongs with
  that feature, not with this one.
- **An exception table with entries in it.** `ModelAdmissionFilter` accepts one and nothing populates
  it. The first legitimate model excluded by the structural rules will be the reason to.
