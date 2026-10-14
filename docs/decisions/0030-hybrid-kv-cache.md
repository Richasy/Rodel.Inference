# ADR 0030 — A cache belongs to the blocks that have one

*Status: accepted.*

## Context

`rin run hf:unsloth/Qwen3.5-9B-GGUF:latest` on a machine with 22.5 GB of free device memory reported
a total of **38.3 GB**, warned that 18 of 32 layers fit and 16.7 GB would spill to host memory, and
offered three remedies. The worker then loaded the model whole, in 5.4 seconds, holding 13.5 GB —
and `llama-server`'s own fitting pass, in the same run, had already concluded `projected to use
13598 MiB of device memory vs 22834 MiB of free device memory ... no changes needed`.

The estimator was charging a KV cache to every one of the model's 32 blocks. Qwen3.5 is a **hybrid**
architecture: it declares `qwen35.full_attention_interval = 4`, so every fourth block attends and the
other three hold a fixed gated-delta-net state instead. Eight blocks cache, not thirty-two, and the
real allocation is `llama_kv_cache: CUDA0 KV buffer size = 8192.00 MiB` — a quarter of the 32.0 GB
predicted.

This is not a novel discovery. ollama shipped the same defect and fixed it in
[#12186](https://github.com/ollama/ollama/pull/12186), whose own description is "the default logic
assumes full attention for all layers" and which measured a granite4 model going from 37 GB to
8.0 GB at 131072 context. [#12692](https://github.com/ollama/ollama/issues/12692) is the same bug
still open against a different family, where the symptom is not a bad number but a **refusal**:
`model requires more system memory (5.5 GiB) than is available (3.4 GiB)` for a model that runs.

## Decisions

**D1. A model's block count and its cache-holding block count are two facts, and both are carried.**
`ModelInfo` gains `AttentionLayerCount` and `RecurrentStateBytes`; `BlockCount`'s documentation no
longer claims that every block holds a cache, because it never did. For an ordinary transformer the
two counts are equal and the state is zero, so nothing about a dense model changes — the 1124 tests
that existed before this went green unmodified.

**D2. The split is read per architecture, because upstream decides it per architecture.** There is
no general rule, and pretending otherwise is what produces a wrong answer. llama.cpp's families are:
an explicit `attention.recurrent_layers` map; an interval (`full_attention_interval`, Qwen3.5 and
relatives); zeros in a per-block `attention.head_count_kv` array (Granite Hybrid, Jamba, Nemotron-H,
PLaMo 2, LFM2, Kimi Linear); and whole architectures that are recurrent throughout (Mamba, RWKV,
Falcon-H1). The first three are read, in that order.

**D3. ollama's rule is not copied, because it is a rule about ollama's own converter.** It treats a
zero per-layer KV head count as recurrent (`fs/ggml/ggml.go`) and its converter writes the array
that makes that true. The GGUFs this project consumes come from Hugging Face and are written for
llama.cpp: unsloth's Qwen3.5 declares a **scalar** `head_count_kv = 4` beside
`full_attention_interval = 4`, and ollama's rule reads it as dense.

**D4. An architecture whose rule is not implemented degrades to the previous behaviour, never to a
new one.** A model matching none of the three tiers is read as an ordinary transformer where every
block caches — which over-estimates exactly as this project always did. The tempting alternative,
reading silence as "no cache and no state", would turn a refusal into an out-of-memory failure on
hardware nobody here owns. A computed count of zero is refused for the same reason.

**D5. A per-architecture rule that cannot be checked against a real artifact is deferred, not
guessed.** Nemotron-H additionally requires `n_ff(il) == 0` for a block to be recurrent, Falcon-H1
holds both a cache and a state in every block, LFM2 sizes its state from `shortconv.l_cache` and
RWKV from `token_shift_count`. All are visible in llama.cpp's source and none is reachable from a
model on this machine, so implementing them would mean asserting against fixtures invented to match
the implementation. This repository has shipped that twice — a numeric Qualcomm vendor id that no
device uses, and a `gemma3.vision.block_count` key that no model writes — and both tests were green
while the code was wrong. Each deferred family currently errs in the safe direction: Nemotron-H
over-charges a small state to its FFN-only blocks, Falcon-H1 and LFM2 under-charge a state measured
in tens of megabytes, and all three have their cache read correctly.

**D6. The interval's default is read from upstream's source, not from the file.** `models/qwen35.cpp`
initializes `full_attn_interval` to 4 and *then* reads the key as optional, so a Qwen hybrid that
omits it is still hybrid. Reading absence as "ordinary transformer" would put such a file back at
four times its real cache — the defect this ADR exists to remove, reintroduced through a door.

**D7. Multi-token-prediction blocks attend.** GGUF's `block_count` is `n_layer_all` and includes
appended NextN blocks, while upstream guards the recurrent test with `i < n_layer()`, which is
`n_layer_all - n_layer_nextn`. An MTP block is dense attention; missing that loses one attention
block's cache, a gigabyte on this model at its trained context — and `unsloth/Qwen3.6-27B-MTP-GGUF`
is what this project's own index recommends first for a 24 GB card.

**D8. The recurrent state is folded into the cache figure rather than becoming a fourth band.** It
is what the worker does — `LlamaServerMemoryReport` already buckets the `RS` buffer into the same
device total — so a separate band would be a permanent public field and a fourth colour explaining a
term that is 201 MB of 14.5 GB here. It is the one term that scales with **concurrency** rather than
with context, because the recurrent memory allocates a cell per sequence where the cache allocates
one per token.

**D9. The predicted sequence count is the one the worker will use, not the one that was requested.**
`llama-server` defaults `--parallel` to auto (`common/arg.cpp`: `params.n_parallel = -1`), and auto
is four slots with a unified cache. The worker passes the flag only when a caller asked for more
than one, so a request for one runs four. `rin fit` printed `parallel 1` beside a state sized for
four until its header was made to print the resolved value through the same function the estimate
uses. **Deferred:** a caller still cannot ask for exactly one sequence, because `ParallelSequences`
is an `int` whose default is 1 and the flag is omitted at that value. Making it nullable is the
honest fix and belongs with the worker's argument construction, not here.

**2026-10-14 correction:** the worker now always passes the existing `ParallelSequences` value,
including its default of one. No nullable API is needed: Rodel already states one as its default.
The estimator and `rin fit` use that same count, so one sequence costs one recurrent cell. The
four-sequence measurements above remain historical evidence; tests now select four explicitly.

**D10. Placement still shares the cache uniformly across blocks.** `PlaceLayers` divides both the
weights and the cache by the block count when deciding how many layers a device can take, which for
a hybrid concentrates in every fourth block is an approximation — a contiguous split at interval
granularity averages out, but a boundary can be off by one attention block's share. It affects only
partial offload, which is already the remedy of last resort, and correcting it means carrying
per-block masks through `MemoryEstimate`, the index and the placement loop. That is a larger change
than this one and it is recorded rather than made.

**D11. The published index carries the split, and its absence means "not recorded".**
`MachineFitPlanner` prices `rin doctor`'s "runs on this machine" list from `IndexedFit`, so leaving
it out would keep excluding hybrid models that fit — the same defect in a second place.
`AttentionLayerCount` is `int?` rather than a zero-defaulted `int` because zero is a statement (no
cache at all, which would under-price every model in the index) and absence is not: an index written
before the field existed is read as "every block", which is what that build predicted anyway. No
schema bump — the format's own rule is that unknown fields are ignored and added fields do not
strand clients.

**D12. A prediction is not painted in the failure colour.** The plan `rin run` prints is advice that
is never enforced; the run proceeds and `llama-server` fits the parameters itself. A red total
claimed an outcome that had not happened and left nothing to distinguish it from a load that really
did not start. The total is yellow, `rin fit`'s verdict stays red because that command's answer *is*
the verdict and it exits non-zero, and an over-budget band is not recoloured at all — its bar is
already full while its neighbours are not, and overwriting the band's identity colour would make the
KV cache band look unchanged in the case it most often causes.

**D13. Both predicted quantities are named where a measurement is reported.** `Measured` compared
against `MemoryEstimate.DeviceBytes` under the bare word "predicted" while the plan above printed
`TotalBytes` — two quantities, one word. They differ exactly when the plan predicted a spill, which
is also when `DeviceBytes` is clamped to the device budget and can therefore never report more error
than the card is worth: the true 182% over-estimate here displayed as "37% less than predicted". The
heading now names both, and `ShowMeasured` takes the whole estimate rather than one `ulong` — the
lossy argument being what made the ambiguity unfixable at the display layer.

## Consequences

Measured on an RTX 4090 with 22.5 GB free, `unsloth/Qwen3.5-9B-GGUF` Q4_K_M at its trained 262144
context:

| | before | after | worker |
|---|---|---|---|
| KV cache | 32.0 GB | 8.2 GB | 8192 MiB + 201 MiB `RS` |
| total | 38.3 GB | 14.5 GB | — |
| verdict | does not fit, 3 remedies | fits, 32/32 on device | loaded whole |
| reconciliation | −8.1 GB, 37% less | −963 MB, 7% less | 13.5 GB held |

The residual 7% is the token embedding table, which stays in host memory at full offload and which
this repository already documents as the expected direction of disagreement.

`rin fit` and `rin run` now print `32 layers, 8 with a KV cache` for a hybrid, from one shared
function, because a block count beside a cache size is actively misleading for these models: 32
blocks and a cache sized for 8 reads as an arithmetic error until the second number is on screen.

## Update — 2026-08-01: fully recurrent models are no longer treated as malformed transformers

D2 named fully recurrent architectures, but the implementation stopped before them and D5 deferred
their state formulas because no real artifact had been examined. That safe over-estimation did not
survive the inspector's validation: the llama.cpp converters deliberately write
`attention.head_count = 0`, and the inspector rejected zero before it could over-estimate anything.
Mamba, Mamba2 and RWKV were therefore refused before a worker was launched.

Two published artifacts now pin the shapes rather than a synthetic fixture:

- `QuantFactory/mamba-130m-hf-GGUF` Q4_K_M declares 24 blocks, embedding width 768,
  `head_count = 0`, `ssm.conv_kernel = 4`, `ssm.inner_size = 1536` and
  `ssm.state_size = 16`.
- `Mungert/rwkv7-0.1B-g1-GGUF` Q4_0 declares 12 blocks, embedding width 768,
  `head_count = 0` and `wkv.head_size = 64`; it omits `token_shift_count`, so llama.cpp uses its
  source default of two.

The closed set in `llm_arch_is_recurrent` — Mamba, Mamba2, RWKV6, RWKV6-Qwen2, RWKV7 and ARWKV7 —
now has zero attention layers. Attention head and width validation applies only when at least one
attention layer exists. Their state is priced from llama.cpp's own two formulas, in F32 per
sequence: the SSM form already used for hybrids, and RWKV's
`R = token_shift_count * n_embd`, `S = n_embd * wkv_head_size`.

This changes no unknown architecture's fallback. A zero attention count remains invalid unless the
architecture is in that closed upstream set, and missing recurrent geometry is rejected rather than
silently priced as zero. The support is worth making reachable: Codestral Mamba alone drew 98
reactions in [llama.cpp #8519](https://github.com/ggml-org/llama.cpp/issues/8519), while
[llama.cpp #10351](https://github.com/ggml-org/llama.cpp/issues/10351) demonstrates that both Mamba
and RWKV already run through the same backend paths this project launches.
