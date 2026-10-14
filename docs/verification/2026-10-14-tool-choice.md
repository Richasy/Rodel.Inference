# Explicit tool choice verification

Date: 2026-10-14. Base: `12f2f236f7f1d57a17094c90c1d12c312dbd56a0`.

## Observed defect

The SDK's `ChatRequestTranslator` ignored `ChatOptions.ToolMode`, and the Chat Completions DTO had
no `tool_choice` field. Both silently treated an explicit choice as the default. Responses already
handled `auto` and `none` and refused choices it could not enforce.

A controlled, generic widget-list history was sent to an existing isolated real service and its
verification-owned llama.cpp worker (`b10181-caa596ab3`). The model was
`yuxinlu1/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-GGUF:latest`, with a 32,768-token profile
and no profile system prompt. Requests used temperature 0, seed 42 and a 512-token output limit.
The tool history was an explicit fixture; no tool was executed in this comparison.

| Request | Direct worker | Service before this fix |
|---|---|---|
| A successful list result was already present; choice omitted | `stop`, count and name, no call | Same |
| Same history, `auto` | `stop`, count and name, no call | Same |
| Same history, `none` | `stop`, count and name, no call | Same |
| Ask to read widgets, `none` | No structured call; raw call syntax appeared as text | Structured `list_widgets` call |
| Ask for `READY`, `required` | `length`, no structured call | `stop`, `READY` |

This establishes that omitting the choice does not inherently force a tool call in this setup.
It does **not** establish that a model will reliably finish a longer agent task. The separate
long-task repetition that led to this investigation is not claimed to be fixed here.

## Change and coverage

- SDK `None` withholds new definitions while preserving earlier calls and results. `Auto` and the
  omitted default are unchanged. Required-any and required-specific modes fail explicitly before
  reaching the session, including when no definitions were supplied.
- Chat Completions reads the field and shares Responses' existing policy. Unsupported values
  return an ordinary 400 error before model lookup, for streaming and non-streaming requests.
- Tests inspect the canonical request seen by the session, deserialize real request JSON, retain
  call/result IDs, exercise an explicit `none` alongside a grammar, and invoke the registered HTTP
  handler against an empty isolated store. No GPU is needed for these regression assertions.
- No canonical request ABI, worker protocol, model profile, running service, or downstream package
  pin changed. Forced tool execution remains unsupported; it is now observable rather than ignored.

The approach follows the same failure reported in
[Ollama #17921](https://github.com/ollama/ollama/issues/17921). Merely forwarding `required` would
not demonstrate backend enforcement; [llama.cpp #27217](https://github.com/ggml-org/llama.cpp/issues/27217)
records a concrete failure. The existing Responses behavior is reused instead of adding another
policy or a model-specific termination workaround.

## Validation

- Green baseline: build with zero warnings/errors, 1,443 tests passed.
- Updated build: zero warnings/errors; `dotnet format --verify-no-changes --no-restore` passed.
- Updated full suite: 1,462 tests passed, none skipped.
- NativeAOT `win-x64` server publish succeeded; published `rin.exe --help` exited 0.
- Bilingual website production build succeeded. Both server and SDK pages returned HTTP 200 in
  both languages and contained the updated guidance.
- Interactive browser verification was unavailable: the browser tool exposed no connected browser
  (`iab` unavailable, browser inventory empty). No browser-interaction pass is claimed. The local
  documentation server was stopped after checking the production HTML.

The website build emitted its existing `metadataBase` warning. The format command emitted a
workspace-loading warning but exited 0; the ordinary compiler build emitted no warnings.

## Integrated closing verification

After PR #77 was squash-merged as `9d01675c6a98c7877d00713fd598e16cce39b555`, this branch
was rebased onto that main commit. The only conflict was the two independent additions to the
pitfalls checklist; both were retained. The reasoning-history and sampler fields merged without
changes, and an independent read-only review found no blocking code issues.

- Combined full suite: **1474 passed, 0 failed, 0 skipped** (1455 from the reasoning-history base
  plus 19 tool-choice cases).
- Combined build: **0 warnings / 0 errors**; format verification exited 0.
- Combined NativeAOT win-x64 publish and native `rin.exe --help` both exited 0.
  Executable SHA-256: `40FE1654B6D07C1F4CD30E76BE5F20C65CD2D118CD77DFE72C09044498F1350C`.
- The bilingual production website build passed. All four changed SDK/server pages returned
  HTTP 200 and contained the tool-choice guidance. Existing build warnings were unchanged.
- This sub-agent initially had no browser connection, so the parent session completed the real
  browser check against the production server. It opened the English SDK page, verified Auto,
  None and required-mode guidance, then clicked **Choose a language** and **Simplified Chinese**.
  The final URL was `/zh/docs/guide/dotnet`, its title was `.NET package` in Chinese, and the full
  Chinese tool-mode guidance and reasoning-history section were visible. Browser errors were
  empty. The temporary tab was closed after verification; HTTP checks alone are not the basis for
  this interaction pass.

The design review keeps one policy for both HTTP protocols and uses the existing SDK tool mode;
there is no new option hierarchy or backend flag. Removing the policy would restore silent loss of
caller intent. Withholding definitions prevents structured new calls while preserving previous
call/result history, including the newly preserved reasoning. It does not prevent a model from
emitting ordinary text resembling a tool call. Required/named execution remains a separate runtime
capability rather than an unchecked promise made by forwarding a field.

Gap classification: **MISSING-COMMON, fixed** for honoring explicit none and reporting unsupported
constraints; **OK** for auto, omitted choices and prior history; **MISSING-NICHE, deferred** for
enforced required/named generation across every supported runtime. No model-specific workaround
or restrictive default was introduced.
