# ADR 0027 — Speculation is a relation between two models, so it is not a flag on one

> **2026-11-15 update:** the removal of unimplemented model capability/layer claims remains valid.
> The universal two-model characterization below is superseded for draftless n-gram algorithms
> and built-in MTP heads. Speculation is a worker load configuration, not a single-model capability.
> Supported modes are explicitly selected `ngram-simple`, `draft-simple`, `draft-eagle3`,
> `draft-dflash`, `draft-dspark` and `draft-mtp`; independent draft models remain a separate relation
> rather than model layers. The ngram history-dependent lookup allocation is
> unknown before execution, so the memory plan is a known lower bound (`IsComplete=false`), never
> a fit verdict or an eviction budget. A successful `/health` does not prove speculation enabled:
> every `/slots` entry must report `speculative=true` within the same startup deadline, or the
> worker is terminated. See upstream [#20039](https://github.com/ggml-org/llama.cpp/issues/20039)
> for the failure this prevents. `draft_n` and `draft_n_accepted` remain raw nullable counters;
> ratios are derived only from valid pairs and performance is measured separately.
>
> Validation on 2026-11-15 used the digest-verified b12359 CUDA 13.5 payload, an RTX 4090
> (driver 610.88), and Qwen3-0.6B Q4_0 at context 2048. Native startup logs reported F16 KV
> 224.00 MiB and F8_E4M3 KV 112.00 MiB. A repeated-code ngram run reported 32 drafted and 15
> accepted tokens; this small sample is not a speedup claim. An injected hanging `/slots`
> response timed out at five seconds and left no new worker process. The fixture-based wire
> test covers the same raw counters through worker parsing, daemon rendering, Client parsing,
> and Microsoft.Extensions.AI usage conversion.
>
> The independent-draft implementation binds a qualified stored reference or caller-owned absolute
> files before scheduler reuse. All local shards contribute to identity; supplied digest pins cannot
> silently follow moving tags. Exact `--draft-file` acquisition uses a separate draft-only tag while
> retaining source digest verification, provenance and complete shards. Such entries remain in store
> inventory and GC but are excluded from chat discovery. Their complete split identity also owns
> presentation directories, so shared first shards do not leak removed presentations.
>
> Advanced draft/MTP plans are incomplete and have unknown placement. Known separate weights and
> simple-draft F16 KV at target context are counted; shared built-in MTP weights are not counted
> twice. No guessed device split spends the same free VRAM twice. MoE cache capacity is an upper
> bound, not a lower-bound allocation; expert placement is explicit and a nonzero final target cache
> must be observed after startup. Unknown placement renders numbers without a GPU-capacity chart.
>
> Additional b12359 CUDA validation used verified Qwen3.5-0.8B-MTP Q4_K_M at context 2048: built-in
> MTP generated 128 tokens with 126 drafted / 84 accepted. A deliberately identical Qwen3-0.6B
> target/draft pair verified two allocations (1,199,508,026 device bytes) and counter propagation;
> it is not a performance recommendation. The verified tiny-random-granite-moe Q4_K_M allocation
> fixture requested 1 MiB cache and reported 0.08 MiB, with 26,707,230 total device bytes. Random
> model output establishes neither quality nor throughput. Every owned worker exited without a
> leaked process. EAGLE3, DFlash, DSpark and separate MTP are argument/contract tested; trained
> target/head combinations have not been benchmarked here. Other ngram algorithms remain deferred
> pending their distinct memory and tuning contracts; native TTS remains a separate speech feature.

- **Status:** Accepted
- **Date:** 2026-07-30
- **Context:** `ModelCapabilities.Speculation` and `ModelLayerRole.Draft` were both declared at the
  foundation and neither can be produced. `GgufModelInspector` is the only capability producer and
  raises eight flags, never that one; `ModelAcquisition` writes `Model` and `Projector` layers,
  never a draft. Nothing reads either. The code audit (ADR 0024) found them and left them,
  recording that both are "public API of shipped packages". That premise was wrong, which is what
  made this decidable.

---

## D0 — They are removed, because nothing has shipped

**Decision.** Both values are deleted.

**Rationale.** ADR 0024 D1 classifies a package contract as Class 3 — "never removable from
in-repository reference evidence" — because a public member with no local caller may be the entire
point of the package. That reasoning holds for a member a consumer could *use*. It does not hold
here, and two facts settle it:

- **Nothing has shipped.** `PublicAPI.Shipped.txt` is `#nullable enable` and nothing else in all
  three consumer-facing packages; every member sits in `Unshipped`.
  `api.nuget.org/v3-flatcontainer/rodel.inference/index.json` returns **404**, and the only GitHub
  release is the model index. There is no consumer to break.
- **A consumer could not observe either value anyway.** The package never emits them. The only way
  to hold a `ModelCapabilities.Speculation` or a `ModelLayer(Draft, …)` is to construct one, and
  the store would then ignore it — `ModelLayers` filters for `Model`, `GetModelLayer` looks for
  `Model`. So the values are not a contract that anyone is party to; they are a claim about a
  feature that does not exist.

The removal is free now and is not free later. Keeping them costs a permanent, published claim
that this project supports speculative decoding.

**No manifest is affected.** `ManifestJsonContext` sets `UseStringEnumConverter = true`, so a layer
persists as `"Model"` or `"Projector"`. `"Draft"` has never been written by anything, so no file on
any disk can contain it.

---

## D1 — Speculation cannot be a capability, because it is not a property of a model

**Decision.** `ModelCapabilities.Speculation` is deleted rather than deferred, because there is no
future in which `GgufModelInspector` could raise it.

**Rationale.** Upstream decides whether speculation is possible with this signature:

```cpp
// common/speculative.cpp:65
static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft);
```

Two **loaded** models. It compares the vocabulary type, the `add_bos`/`add_eos` flags and the BOS
and EOS token ids, requires the vocabulary sizes to differ by at most
`SPEC_VOCAB_MAX_SIZE_DIFFERENCE = 128`, and then compares the **text of every token** from id 5 up
to the smaller vocabulary. None of that is answerable from one GGUF header, and
`GgufModelInspector` reads exactly one GGUF.

The capability enum's own documentation says these are consulted "before admitting a request, so an
unsupported feature fails fast" — a per-model admission test. "Can this model be sped up" has no
answer without naming the other model, so it is not that kind of question.

Nor does the metadata help. An EAGLE3 draft declares `llama.target_layer_ids`, which says which
layers of *a* target it extracts from and never which target. A plain small model drafting for a
large one — the common case, and what upstream's own `--fim-qwen-7b-spec` preset does with
Qwen2.5-Coder 7B and a 0.5B draft — carries nothing at all.

Every comparable product agrees, and none of them infers the pairing:

| Product | Who chooses the draft | Validated |
|---|---|---|
| `llama-server` | the user, via `--spec-draft-model` | at load, by throwing |
| LM Studio | the user, from a dropdown | at load, with a warning |
| vLLM | the user, by model name in `speculative_config` | at startup |
| ollama | not exposed at all | — |

---

## D2 — A draft is not a layer of the model it drafts for

**Decision.** `ModelLayerRole.Draft` is deleted too, rather than kept for the one case it fits.

**Rationale.** A projector is a layer because it is loaded by the same process, from the same
repository, for that model and no other. A draft is not that. The three schemes upstream supports —
`draft-simple`, `draft-eagle3`, `draft-dflash` — are separate models with their own repositories
(`z-lab/Qwen3-8B-DFlash` is not inside `Qwen/Qwen3-8B`), and one draft can serve several targets.
MTP sidecars *are* published beside their target, so the layer shape approximately fits them alone.

That is not enough to keep it, for two reasons.

**It is unreachable by construction.** `ModelArtifact.AuxiliaryMarkers` is
`["mmproj", "imatrix", "mtp-", "eagle3-", "dflash-"]`, taken from upstream's
`gguf_filename_is_model`, so every artifact of every speculative scheme is already rejected at
acquisition — deliberately, with a measured reason: `unsloth/gemma-4-12b-it-GGUF` ships
`MTP/mtp-gemma-4-12b-it-Q8_0.gguf`, and reading it as a model would hide the real weights.

**Kept, it is worse than absent.** A `Draft` layer would be summed into `TotalSizeBytes` and
required to exist by `ModelLocator`'s completeness check, while `GetModelLayer` never looks at it —
a layer that must be present and is never loaded. Re-adding an enum value is one line; the
right shape for a standalone draft is a reference from one manifest to another, and that is a
decision to make when the feature is built rather than one to leave a half-answer to.

---

## D3 — What a real implementation needs, so the next reader does not start from nothing

Recorded because the demand is real — ollama
[#5800](https://github.com/ollama/ollama/issues/5800) is 65 reactions and still open, and its one
serious attempt, [#8134](https://github.com/ollama/ollama/pull/8134), was closed unmerged after the
author found that "only the estimates of the target model are considered and hence VRAM usage is
underreported".

What this project would have to build:

- **Acquisition** of a second model, and a manifest field referencing it. Today `rin pull` excludes
  every draft artifact by name.
- **Worker arguments**: `--spec-type`, `--spec-draft-model`, `--spec-draft-n-max`,
  `--spec-draft-ngl`. `LlamaServerArgumentsTests` asserts the complete command line, so this is a
  visible change to every worker launch.
- **Memory budgeting** for a second set of weights and a second KV cache, per device. This is the
  part ollama's attempt foundered on, and ADR 0003's per-device budget is where it would land.
- **Admission** for architectures that cannot support it. A hybrid or recurrent model fails with
  "the target context does not support partial sequence removal" — llama.cpp
  [#20039](https://github.com/ggml-org/llama.cpp/issues/20039), 91 reactions.
- **Acceptance-rate reporting**, because speculation is not always a speedup. `llama-server`
  reports `draft_n` and `draft_n_accepted` in `timings`, and the DFlash benchmarks in
  [#22105](https://github.com/ggml-org/llama.cpp/pull/22105) measure gpt-oss-20b at **0.61×** — a
  39% slowdown — on one prompt and 1.27× on another, while dense Qwen3-8B reaches 8.08×. A feature
  that silently makes a machine slower on a MoE model needs the number on screen.

Note also that speculation needs no draft model at all in its n-gram forms
(`--spec-type ngram-simple` and its variants, `--lookup-cache-static`), which measured 181 → 445
tokens per second on code translation in
[#18471](https://github.com/ggml-org/llama.cpp/pull/18471). That is a smaller feature with no
second model, no pairing question and no extra memory, and it is probably where this should start.

---

## D4 — The sets are held closed by a test

**Decision.** Three assertions: every declared capability is named by the command that reports
capabilities, every declared capability is one `GgufModelInspector` can raise, and the layer roles
are exactly `Model` and `Projector`.

**Rationale.** Nothing failed when these two values were added, and nothing would fail when the
next one is. `FitCommand.Describe` is now internal so the first can be asserted; it counts the
names rather than matching their wording, because the phrases are prose and may be improved while
one phrase per flag is a fact.

Each assertion was checked by re-adding the value it guards and watching it fail — which is how the
first version of the capability test was found to be wrong: it compared `Describe`'s output with
the enum's `ToString`, and for a single-word capability those are the same string.

---

## Consequences

- The two packages no longer declare support for a feature that does not exist.
- Adding a capability now requires stating what raises it, in the test, next to the eight that have
  a producer.
- If speculative decoding is built, both values come back — with a producer, and with the memory
  accounting and acceptance reporting D3 names. Neither shape is prejudged: a standalone draft is
  more likely a manifest reference than a layer.
