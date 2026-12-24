# ADR 0032 — A layer that looks at a window is not charged for the context

*Status: accepted.*

## Context

ADR 0030 fixed one half of the KV cache formula: hybrid models whose blocks hold a recurrent state
instead of a cache. Reviewing it, the rubber-duck agent raised sliding-window attention as the other
half — "a second reason a naive `n_layer * n_ctx` formula overestimates" — and it was deferred.

Two hours later `rin fit` on a real `gemma-4-12B` reported **KV 192.0 GB, total 199.0 GB, 5/48
layers fit** for a model that loads whole on a 24 GB card and needs about 12 GB. The deferral was
wrong, and it was wrong in the direction that matters: a refusal to run something that runs.

Measured ground truth, `llama-server --log-verbosity 4 --ctx-size 32768`:

```
gemma4.block_count                      = 48
gemma4.attention.head_count_kv          arr[i32,48]  = [8, 8, 8, 8, 8, 1, 8, 8, 8, 8, 8, 1, ...]
gemma4.attention.sliding_window         = 1024
gemma4.attention.sliding_window_pattern arr[bool,48] = [true, true, true, true, true, false, ...]
gemma4.attention.key_length     = 512   value_length     = 512
gemma4.attention.key_length_swa = 256   value_length_swa = 256

llama_kv_cache_iswa: creating non-SWA KV cache, size = 32768 cells -> CUDA0 KV buffer =  512.00 MiB
llama_kv_cache_iswa: creating     SWA KV cache, size =  4608 cells -> CUDA0 KV buffer = 1440.00 MiB
```

Both reproduce to the byte — `8 x 1 x (512+512) x 32768 x 2` and `40 x 8 x (256+256) x 4608 x 2` —
and each factor in them was wrong here: the cell count, the head count and the head width.

## Decisions

**D1. A sliding block is charged the window, not the context.** `llama_kv_cache_iswa` allocates two
caches, and the second is
`PAD(min(n_ctx_seq, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)` cells
(`src/llama-kv-cache-iswa.cpp:69-73`). The whole expression is mirrored, not the bare window: it
gives 4608 cells where the window alone gives 1024, and 4608 is what the worker printed. ollama's
open fix for the same defect uses the window alone — close enough for a warning, not for a
reconciliation.

**D2. The per-token cost is summed block by block.** `gemma-4-12B` gives its full-attention blocks
**one** KV head and its sliding blocks eight, so no single head count describes it and
`GetInt64OrMax` charges the expensive blocks eightfold. `ModelInfo` now carries
`KvElementsPerToken` and `SwaKvElementsPerToken` — two sums — in place of the head count and widths
it carried before, which nothing displayed and only the estimator read.

**D3. Sliding blocks may be narrower.** `attention.key_length_swa` / `value_length_swa` are read and
applied per block, matching `llama_hparams::n_embd_head_k(il)`. On this model they are 256 against
512.

**D4. llama.cpp's compiled-in periods are mirrored, because the file usually does not carry one.**
This contradicts ADR 0030 D5 ("a rule that cannot be checked against a real artifact is deferred"),
and the measurement is why. Fetching the first 16 MB of the published GGUFs,
`ggml-org/gemma-3-4b-it-GGUF` and `bartowski/gemma-2-2b-it-GGUF` both carry
`attention.sliding_window` and **no pattern key at all**: their layout exists only as
`swa_period = 6` and `= 2` in `src/models/gemma3.cpp` and `gemma2.cpp`. Reading only what the file
states would have left the entire Gemma family — the most common sliding-window models there are —
over-estimated, which is the defect this ADR exists to remove.

Every constant in the table was read from its own loader in this session and is cited beside it.

**D5. The mechanism is measured even though the constants are mirrored.** `set_swa_pattern`
(`src/llama-hparams.cpp:8`) computes `is_swa[il] = period == 0 || (il % period < period - 1)`, and
`gemma4` publishes its layout as an explicit array that *is* that formula at period 6. The
`dense_first` variant is honoured too — `smallthinker`, `laguna` and `cohere2moe` use it and are off
by one group without it.

**D6. An architecture the table does not know has no sliding blocks.** It then over-estimates
exactly as this project did before, rather than under-estimating into an out-of-memory failure. Same
rule as ADR 0030 D4, and the reason a stale table is survivable: a new architecture is missing, not
wrong.

**D7. A file that declares a window its loader ignores is not believed.** `phi3.cpp` forces
`swa_type = NONE` and `n_swa = 0` above a comment saying the conversion scripts populate the key
wrongly. Trusting the file there would under-estimate a model that really does hold a full cache on
every block.

**D8. Each KV cache gets its own key in the measurement.** A sliding model allocates two and the
worker announces both under an identical prefix, so keying by (component, backend, kind) let the
second silently overwrite the first and the *measured* total lost a whole cache. That is ollama
[#17037](https://github.com/ollama/ollama/issues/17037), under-reporting a gemma3 load by 2.4 GiB at
128k. ollama detects pass boundaries to decide when to sum; llama.cpp names each cache on the line
before, so the name goes in the key and the existing last-writer-wins rule keeps discarding the
fitting pass unchanged. It covers `llama-kv-cache-dsa` and `dsv4` for free.

**D9. `kv_unified` is derived, not assumed.** Leaving `--parallel` unset makes `llama-server` take
its auto branch and share one allocation across four sequences; passing a count explicitly leaves
`kv_unified` false (`common/common.h:574`) and gives each stream `PAD(n_ctx / N, 256)` cells. The
full-context total is `n_ctx` either way — which is why the existing "concurrency is not a memory
lever" measurement held — but the sliding total is not, because the window is then held per stream.

**2026-10-14 correction:** the worker now sends `--parallel 1` for the default configuration, so
the estimator uses one split stream and one sliding window plus the physical batch. Historical
automatic-mode measurements remain pinned with an explicit `ParallelSequences = -1`; they no
longer define the default. Worker-argument/estimator agreement is asserted for one, four and eight.

**D10. The geometry line says how many blocks slide.** `48 layers, 40 sliding over 1024`. A block
count beside a cache size is actively misleading otherwise: 48 layers and 5.4 GB at a 262144 context
reads as an arithmetic error until the reader knows most of them hold a window.

**D11. The published index carries the sums.** `rin doctor`'s "runs on this machine" list is priced
from `IndexedFit`, so leaving them out would keep the same defect in a second place — the lesson
ADR 0030 D11 already recorded. `KvElementsPerToken` is nullable there: absent means an index written
before it existed, and the reader then falls back to the uniform geometry that build recorded, which
reproduces that build's answer instead of inventing a new one.

## Consequences

Measured on an RTX 4090 with 22.5 GB free, `gemma-4-12B` Q4_K_M:

| | before | after | worker |
|---|---|---|---|
| KV at 262144 | 192.0 GB | **5.4 GB** | — |
| total at 262144 | 199.0 GB | **12.4 GB** | — |
| verdict | does not fit, 5/48 layers | **fits, 48/48 on device** | — |
| KV at 32768 | 48.0 GB | **1.9 GB** | 512 MiB + 1440 MiB |
| reconciliation at 32768 | — | **+31 MB, 0%** | 8.9 GB held |

The 0 % agreement is the load-bearing number: it holds only if the estimate counts both caches *and*
the measurement does, so it demonstrates D1–D3 and D8 at once.

An ordinary transformer is unchanged — Qwen3-0.6B still prices at 4.4 GB — and the 1152 tests that
existed before this went green unmodified.

## Deferred

- **Architectures absent from the table**, which keep today's over-estimate. Adding one is a row and
  a citation.
- **`--swa-full`**, which makes the sliding cache full-sized. We never pass it, and modelling a flag
  this project does not send would be a branch nothing can reach.
- **Gemma 4's shared KV cache** (llama.cpp
  [#21468](https://github.com/ggml-org/llama.cpp/issues/21468)), where late layers reuse an earlier
  layer's K/V. The measured load allocated all 48, so either this model does not use it or
  llama.cpp does not yet implement it; the measurement is the authority and it says no reduction.
