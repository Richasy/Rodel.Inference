# Reasoning replay and request fidelity

Date: 2026-10-14 (Asia/Hong_Kong). Base: `12f2f236f7f1d57a17094c90c1d12c312dbd56a0`.
Worktree: `Rodel.Inference-reasoning-history`, branch `richasy/reasoning-history`.
This is a generic inference correction; it contains no caller-specific tools or model policy.
The fixes are on this branch, not in the unchanged primary `main` checkout. The private 27B
integration is intended to build both SDK and service from this exact feature commit. The separate
`tool_choice` PR #76 is not included; neither PR is merged as part of this verification.

## Evidence and scope

The preceding response already separated reasoning from visible text, but request replay discarded
it. `ChatRequestTranslator` ignored `TextReasoningContent`; the canonical message, client request,
server input and worker request had no reasoning field. Responses and Anthropic explicitly dropped
their equivalent history items. A caller could faithfully save its previous response and still
lose its reasoning before the next inference.

The canonical message now has an optional non-positional `ReasoningContent` property: its existing
constructor and deconstruction signatures are unchanged. MEAI, Client HTTP, OpenAI input and
llama.cpp request serialization carry it separately from answer text and tool calls. Anthropic
`thinking` blocks and Responses `reasoning_text` content use the same field. Opaque/encrypted
provider state and empty summaries remain compatible but cannot reconstruct raw reasoning. ONNX
template-message JSON carries the field too; using it is the model template's responsibility.

The same inspection found that `TopK` was dropped by Client HTTP and `RepeatPenalty` was dropped
before llama.cpp. Both now reach the worker. MEAI `FrequencyPenalty` formerly mapped to
`RepeatPenalty`, even though additive frequency and multiplicative repetition penalties differ.
They now have distinct canonical fields and distinct llama.cpp wire keys. Nulls remain omitted and
profile/default merging remains field-by-field. ONNX GenAI does not implement additive frequency
penalties; this change does not claim otherwise.

The worker also omitted `--parallel` when the configured value was one. Upstream now defaults to
automatic slots, so that omission divided the intended context and changed recurrent allocations.
The worker now always sends the configured count, including Rodel's existing default of one. The
estimator and `rin fit` use the same count and split-cache geometry, including one recurrent cell
and one sliding window at the default. Historical automatic-mode measurements remain explicitly
marked and selected as such in tests; changing the worker flag without its estimator would still
overprice single-sequence hybrid models.

## Upstream investigation

- [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B): historical reasoning matters
  to agent continuity. The card's recommended settings are not a compatibility gate; this fix
  preserves supplied history and does not impose Qwen-specific settings.
- [Ollama #18534](https://github.com/ollama/ollama/issues/18534): measured loss of replayed
  `reasoning_content` at a compatibility endpoint despite successful requests. The issue's field
  distinction is the failure this regression suite tests.
- [llama.cpp #20260](https://github.com/ggml-org/llama.cpp/issues/20260): mixed thinking, visible
  text and tool calls exposed parsing failures. Keep the protocol fields separate rather than
  injecting synthetic thinking tags into visible answers.
- Local llama.cpp reference `555881ebc8b0fc0402b30e09258a32a7bfd13c52`, `common/chat.cpp` reads
  `reasoning_content` into messages; `tools/server/tests/unit/test_compat_anthropic.py` explicitly
  verifies two interleaved tool turns' reasoning in the rendered template. `common/arg.cpp` sets
  the server's default parallelism to `-1`; positive counts retain split-cache geometry.
- Local Ollama reference `132e0ca25d356129533ba41d9ee5215544dd03fa`, `api/types.go` preserves
  `Thinking`; `openai/openai.go` maps its own `reasoning` spelling. Its tests separate reasoning,
  visible content and tools. We retain this server's existing `reasoning_content` spelling.

## Verification

- Baseline: build 0 warnings / 0 errors; 1443 tests passed.
- Final: `dotnet format --verify-no-changes` exit 0; build 0 warnings / 0 errors; 1455/1455 tests
  passed (baseline 1443 plus 12 new cases); NativeAOT win-x64 publish succeeded and native
  `rin.exe --help` returned 0. Format emits the pre-existing generic workspace-load warning while
  exiting 0; it reports no formatting violations.
  Native executable SHA-256: `29D6C54E9AF86900E6BAF6867EDEA03A01808C846139660E1067BC515481D490`.
- `ReasoningHistoryTests` exercises MEAI reasoning-only/mixed-media/mixed-tool history; serializes
  through the actual SDK Client request, parses with the daemon's real reader and serializes the
  llama.cpp payload. It checks exact reasoning, call IDs/arguments, separate answer text and all
  transmitted sampler fields. An omitted-field case asserts no new backend defaults are invented.
- Anthropic thinking and Responses reasoning/text/parallel-tool/results replay are covered,
  including separate assistant turns and opaque history compatibility. The ONNX template JSON is
  checked as data, not represented as a live ONNX model run.
- Worker command-line tests pin the new default `--parallel 1`; estimator tests compare that
  actual argument to the priced sequence count for one, four and eight, and assert single-sequence
  sliding/recurrent allocations. Earlier four-sequence load measurements remain unchanged.
- Website: both languages updated for SDK, Chat Completions, Responses, Anthropic, profiles and
  memory behavior. A real in-app browser opened the SDK page and switched from English to Chinese;
  the new text remained visible and the browser error log was empty. The final English and Chinese
  memory pages also showed the corrected default and historical-measurement explanation. All 12
  affected pages returned HTTP 200. `npm run build` succeeded with 143 generated pages. The existing
  Next.js `metadataBase` warning is unrelated to this change. The temporary browser tab and owned
  documentation server were closed after verification.

An actual metadata-only fit against the retained private Qwen3-8B Q4_K_M store printed the corrected
default below. It did not load a model or start a service:

```text
  Memory                                       ctx 32768 · parallel 1 · KV f16
    weights   4.7 GB  ██████························
    KV cache  4.5 GB  ▓▓▓▓▓▓························
    compute   120 MB  ▒·····························
    total     9.3 GB  of 22.5 GB free
```

## Design review and remaining gaps

- **MISSING-COMMON, fixed:** replaying model output without losing reasoning; request-side
  Client/Embedded sampler equivalence; matching worker slot configuration and memory estimates.
- **OK:** optional fields keep old constructor APIs, text-only requests and default sampling
  behavior; no hidden model choice, tool execution, worker restart or profile rewriting.
- **MISSING-NICHE, deferred here:** explicit template kwargs/reasoning-effort controls, `min_p`,
  provider-encrypted thinking, ONNX frequency penalties. They require their own supported runtime
  contract. Absence is documented, not treated as a reason to refuse otherwise runnable models.
- This suite verifies protocol fidelity and process-free arithmetic. It does not claim a model
  follows every instruction, that a template honors every reasoning field, or that historical
  four-slot memory numbers are measurements of the new one-slot default. The caller's real 27B
  experiment is a separate result.
