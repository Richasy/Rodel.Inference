# Pitfalls & gotchas (Rodel.Inference) — DO / DON'T

A living checklist of hard-won, easy-to-repeat mistakes, written as terse assertions. The point is
to **not step on the same pit twice**. Whenever a gotcha costs real time, add a **DO** or **DON'T**
plus a one-line *why* (and a file citation if it lives in the code). Promote a real design rule to
an ADR (`docs/decisions/`), and leave the verification loop in `verification.instructions.md`.

## Build & tooling

- **DO** validate Host and browser Origin before parsing local HTTP requests. Loopback binding and
  CORS response headers alone do not prevent simple cross-site POSTs or DNS rebinding
  ([upstream failure and fix](https://github.com/ggml-org/llama.cpp/pull/32098)).
- **DO** coordinate final model publication and reachability collection under the same cross-process
  store lease. Recheck blobs and draft-tag identity inside it; a cache hit before the lease does not
  reserve content. Related pruning/download lifecycle failures are recorded in
  [ollama #19337](https://github.com/ollama/ollama/issues/19337); the local race is covered by
  `ModelStoreTests.CommitAndRemove_SerializeSharedBlobReachability`.

- **DON'T** reset target/draft buffer ownership on a generic `loading model` substring. Real
  `load_tensors: loading model tensors` lines appear after the draft boundary and otherwise replace
  the target's allocations. Keep target and draft buffers distinct, including SWA caches, and replay
  complete native logs ([ollama draft VRAM fix](https://github.com/ollama/ollama/pull/8134)).
- **DON'T** treat `--moe-cache-mib` as allocated bytes or compare unknown CPU/GPU placement against
  one device's capacity. Verify the final nonzero target cache after startup, ignoring fitting
  previews; requested capacity is only an upper bound
  ([upstream cache implementation](https://github.com/ggml-org/llama.cpp/pull/30966),
  [backend failure example](https://github.com/ggml-org/llama.cpp/issues/30697)).
- **DO** bind a draft's immutable identity and every shard before scheduler reuse. Dedicated draft
  tags stay separate from chat discovery, and split cleanup uses the complete presentation identity,
  not only the first shard ([ollama split import failure](https://github.com/ollama/ollama/issues/5245)).

- **DO** verify speculative initialization through `/slots` under the startup deadline. A worker
  can answer healthy after disabling an unsupported configuration; readiness alone does not prove
  the requested mode ran ([llama.cpp #20039](https://github.com/ggml-org/llama.cpp/issues/20039)).
- **DON'T** compare KV precision enum ordinals when searching fit remedies. FP8 was appended after
  Q4 but costs more memory; compare actual cache estimates. FP8 elements are one byte, not Q8_0's
  block-plus-scale geometry ([upstream FP8 implementation](https://github.com/ggml-org/llama.cpp/pull/28392)).

- **DO** read a semantic llama.cpp version's explicit build field, never its major version.
  The verified v1.0.0 binary prints `version: 1.0.0-dev (build 12359, commit b1b770d90)`;
  the old numeric regex silently returned `b1`. Retain legacy numeric output support.
  ([upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0))
- **DO** discover versioned accelerator assets from installed inventory before consulting a release.
  A hard-coded CUDA or HIP spelling becomes stale; discovering it online on every load would
  reintroduce the registry-outage coupling in
  [ollama #8873](https://github.com/ollama/ollama/issues/8873). Explicit variants stay exact.

- **DO** replay the assistant's raw reasoning separately from its visible answer and tool calls.
  Ollama [#18534](https://github.com/ollama/ollama/issues/18534) measured a compatibility endpoint
  accepting and silently dropping `reasoning_content`; a successful HTTP response does not prove
  the model received its history. Assert SDK-to-daemon-to-worker serialized messages, not only an
  in-memory canonical request. Keep reasoning at the model/template boundary rather than inserting
  synthetic thinking tags into visible text: llama.cpp
  [#20260](https://github.com/ggml-org/llama.cpp/issues/20260) records thinking-plus-tool-call parser
  failures when those boundaries are confused.
- **DON'T** confuse additive `frequency_penalty` with multiplicative `repeat_penalty`. They are
  separate llama.cpp sampler parameters; forwarding one under the other's name silently changes
  generation. Preserve null/default values and assert both wire keys independently.
- **DO** honor `tool_choice: "none"` / `ChatToolMode.None` by withholding new tool definitions,
  while preserving completed call/result history. **DON'T** silently downgrade a required or named
  choice to `auto`; refuse an unsupported constraint before inference. Ollama
  [#17921](https://github.com/ollama/ollama/issues/17921) records both directions failing, and
  llama.cpp [#27217](https://github.com/ggml-org/llama.cpp/issues/27217) shows why merely forwarding
  `required` is not proof that a backend enforces it.

- **DON'T** pass `--nologo` to `dotnet test`. On the .NET 10 SDK with Microsoft.Testing.Platform the
  flag is **forwarded to the test application**, which does not accept it; the run then reports
  "zero tests" with exit code 5 while the same assembly run directly discovers everything. The
  symptom looks like a discovery failure and sends you hunting in the wrong place. Use a bare
  `dotnet test Rodel.Inference.slnx`.
- **DO** opt into the MTP runner in **`global.json`** (`"test": { "runner": "Microsoft.Testing.Platform" }`),
  not in `dotnet.config`. Without it the .NET 10 SDK fails with "Testing with VSTest target is no
  longer supported"; a `dotnet.config` `[dotnet.test.runner]` section is silently ignored.
- **DON'T** pass `-p:BaseOutputPath=…` / `-p:BaseIntermediateOutputPath=…` on the command line to
  experiment with output layout. A command-line `-p:` is a **global** property applied to every
  project in the graph, so it creates a nested `<project>\<relative-path>\obj` in *each* project and
  the next build fails with `CS0579` duplicate-assembly-attribute errors. Clean up with
  `Remove-Item -Recurse` before rebuilding.
- **DON'T** write `--` inside an XML comment in an MSBuild file (`.props`/`.targets`/`.csproj`).
  XML forbids it, and the failure surfaces as `MSB4024: An XML comment cannot contain '--'` while
  loading the file, which reads like a corruption rather than a typo. Rephrase the prose.
- **DON'T** pass `-p:PublishAot=true` on the `dotnet publish` command line — same global-property
  problem. Keep `<PublishAot>true</PublishAot>` in the executable's csproj and publish without it.
- **DO** ensure `vswhere.exe` is reachable before an AOT publish on Windows. NativeAOT shells out to
  the MSVC linker through it; without it the IL compilation succeeds and only the final link fails
  with `MSB3073 ... exited with code 123`, which misleadingly looks like a code problem. Prepend
  `C:\Program Files (x86)\Microsoft Visual Studio\Installer` to `PATH`.
- **DON'T** edit multi-line C# with `(Get-Content -Raw).Replace(…)`. The file is CRLF and a
  PowerShell here-string or a `"…`n…"` literal is LF, so the match silently finds nothing —
  `.Replace` returns the original string, the file is rewritten identically, and **nothing reports a
  failure**. It cost a full debugging cycle here: `--reranking` never reached the worker and the
  symptom was a 501 from `llama-server`, which reads as a backend problem. Use the `edit` tool;
  reserve PowerShell for single-token renames via `-replace`.
- **DON'T** pass a relative path to `[IO.File]::ReadAllText` / `WriteAllText` from PowerShell.
  `[IO.File]` resolves against the **process** working directory, which `Set-Location` does not
  change, so the write lands wherever the shell was started. With several worktrees checked out that
  is not a missing-file error — the same relative path **exists in the primary checkout**, so the
  edit silently succeeds in the wrong tree while the intended file stays untouched. That happened
  three times in one session here and dirtied `main`. Use absolute paths, and check
  `git -C <primary> status` if a `-replace` appears not to have taken.

## C# language

- **DON'T** give a nested record a positional parameter whose name equals the record's own type
  name (`record Text(string Text)`, `record Grammar(string Grammar)`). It fails with `CS8866`
  because the generated property collides with the type. Name the parameter for its role
  (`Value`, `Gbnf`). (`src/Rodel.Inference.Abstractions/InferenceRequest.cs`)

## Analyzers

- **DO** scope analyzer relaxations with a folder-level `.editorconfig` rather than a project
  property. `CA1707` (no underscores in member names) fights the `Method_Scenario` test-naming
  convention, so it is disabled in `tests/.editorconfig` only — production code keeps the rule.
- **DON'T** probe extra analyzer rules with `-p:AnalysisMode=All`. `Directory.Build.props` sets
  `AnalysisLevel=latest-Recommended`, and the level's mode suffix **overrides** `AnalysisMode`
  entirely, so the probe reports 0 warnings and reads as a clean bill of health. The working knob is
  `-p:AnalysisLevel=latest-All` (add `-p:TreatWarningsAsErrors=false`), which reports 1570 warnings
  here — of which exactly one is a dead conditional.
- **DON'T** delete a branch because `CA1508` says its condition is always true; read why first. The
  single CA1508 in this repository is `OnnxProbeRunner.RunInWorker`, and it fires because a bare
  `null` in one arm of a nullable **value tuple** makes Roslyn track the whole struct as null while
  a sibling arm writes `(string?)shared.Package` explicitly. Deleting the `else` would disable every
  ONNX probe on every machine; the fix is one token, `(string?)null`.
- **DO** wire an analyzer that depends on `IsPackable` from `Directory.Build.targets`, never from
  `Directory.Build.props`. Props is imported before the project body, so `'$(IsPackable)' == 'true'`
  is never true there and the analyzer silently applies to nothing.
- **DON'T** expect `dotnet format analyzers` to fix a diagnostic in a project whose build is failing;
  it is a fixed point that never converges. Populate the first API baseline while the tree still
  builds, then hand-edit the handful of entries that follow a real API change.

## Pinning a contract

- **DO** read the raw bytes before believing a rendered string is a defect. `rin serve --help`
  displays `****** callers must present.` through the agent's own output channel, and the source
  reads `"Bearer token callers must present."` — a secret-redaction layer masked the words. Running
  the published binary "to verify" reproduced the artifact rather than the code, because the output
  travelled the same channel; `[IO.File]::ReadAllLines` and a character-code dump settled it in one
  command. Same family as the `$_.ErrorDetails.Message` entry below, where PowerShell rendered `'`
  as `\u0027` and it looked exactly like a JSON encoder leaking.
- **DO** subtract the four invisible roots before believing a reference graph. A member is reached
  with no `call` naming it when it is a `const` or enum member (a literal load — no `ldsfld` is ever
  emitted), a static constructor, an implementation of an interface or an override of a base type
  declared **outside** the repository's own assemblies (DI, `Microsoft.Extensions.Logging`, ASP.NET
  and `System.Text.Json` dispatch those), or a delegate's `Invoke`/`BeginInvoke`. Measured here:
  1123 "unreferenced" members became **103** once those four were excluded.
- **DO** assert a complete argument list, never a substring. `LlamaServerArgumentsTests` asserted
  `--jinja` and `--log-verbosity 4` were present, which cannot see a flag that was **added** — and a
  new default changes how every worker on every machine starts.
- **DO** enumerate a closed set by reflection when pinning a catalogue. The log events and the
  canonical `InferenceEvent` variants are asserted as complete sets, so adding one fails until it has
  been considered — which is the only reason three `[LoggerMessage]` events that no code ever called
  are visible at all.
- **DON'T** pin prose. Event message templates, option descriptions and help text can be improved
  without breaking anyone; the event number, level, structured field names, option names, aliases and
  defaults cannot.
- **DO** expect the first run of a new pin to fail, and treat that as the point. Three of the pins
  added here failed against reasonable assumptions: the OpenAI unauthorized envelope reports
  `authentication_error` rather than `invalid_request_error`, the worker command line passes
  `--model` rather than a positional argument and places `--mmproj` **before** `--ctx-size`, and
  `rin config` has one subcommand rather than three.
- **DO** normalize a `RootCommand`'s name when snapshotting a command tree. It takes its name from
  the executable, so the same assertion reads `rin` in production and `Rodel.Inference.Tests` under
  the test host.
- **DO** verify a new pin by re-introducing the defect it guards and watching it fail. The first
  version of the capability pin here compared `FitCommand.Describe`'s output with the enum's
  `ToString` to detect an unnamed flag — and for a single-word capability those are the same string,
  so it reported eight false positives and would have caught nothing. Counting the names it produced
  was the assertion that worked. A pin nobody has seen fail is a pin nobody has tested.
- **DON'T** pin a set by asserting the wording of what it produces. Phrases are prose and get
  improved; **one phrase per declared member** is a fact, and it fails for exactly the reason the
  pin exists.
- **DON'T** declare a member on a closed set without stating in the same change what produces it.
  `ModelCapabilities.Speculation` and `ModelLayerRole.Draft` were both declared at the foundation,
  neither could ever be produced, and nothing failed for two years of commits — a package
  advertising a feature the product does not have. The set now asserts its own producers.

## Deleting from a public API

- **DO** check `PublicAPI.Shipped.txt` and the package feed before accepting "it is public, so it
  cannot be removed". Measured here: all three consumer-facing packages have nothing but
  `#nullable enable` in `Shipped`, everything is in `Unshipped`, and
  `api.nuget.org/v3-flatcontainer/rodel.inference/index.json` returns **404**. ADR 0024's Class 3
  rule is about a member a consumer might *use*; it does not cover one the package can never emit,
  and the audit deferred two dead values on a premise that was checkable in one request.
- **DO** ask whether a consumer could observe the value at all, not merely whether it is public. A
  capability flag nothing raises and a manifest role nothing writes cannot arrive from this library,
  so no caller can be relying on receiving one.
- **DO** check how a persisted enum is serialized before worrying about existing files.
  `UseStringEnumConverter = true` means manifests hold `"Model"` and `"Projector"`; a value never
  written cannot appear in a file, so removing it cannot break a read.
- **DON'T** keep a half-fitting shape because one case fits it. `ModelLayerRole.Draft` is roughly
  right for an MTP sidecar and wrong for the standalone drafts upstream mostly uses — and kept, it
  would have been summed into `TotalSizeBytes` and required to exist by `ModelLocator`'s
  completeness check while `GetModelLayer` never looked at it: a layer that must be present and is
  never loaded. Re-adding an enum value is one line.
- **DON'T** run `git checkout -- <file>` to undo a temporary mutation in an uncommitted worktree.
  It reverts to `HEAD`, which throws away the real change alongside the experiment — it cost a redo
  of both edits here. Undo the mutation with the inverse edit, or commit first.

## Native worker supervision

- **DON'T** load a native inference library into the control-plane process. This is an architectural
  red line, not a preference: an access violation, a native assertion or a driver fault in the
  inference kernel terminates the whole service. See ADR 0001 D2.
- **DO** kill a worker as a whole **process tree**. `llama-server` can spawn helpers, and terminating
  only the direct child leaves orphans holding VRAM.
- **DO** report it when a worker could not be enrolled in its job object. `ProcessJob.Create()` and
  `Assign()` used to return a null and a bool that both call sites discarded, so a worker with no job
  holding it was indistinguishable from a protected one — the failure mode ADR 0012 records for the
  payload digest, in a second place. ollama has no job object on its inference path at all
  (`llm/llama_server.go` is a bare `cmd.Start()` and `cmd.Process.Kill()`, while
  `agent/tools/bash_windows.go` uses one correctly), and the symptom is
  [#7927](https://github.com/ollama/ollama/issues/7927): ghost `ollama_llama_server` processes
  holding full VRAM allocations after the parent died.
- **DON'T** add `JOB_OBJECT_LIMIT_BREAKAWAY_OK` just because .NET's own kill-on-parent-exit job sets
  it. That job supervises whatever a caller chose to start; this one supervises a single known
  executable that never requests breakaway, so the flag only weakens the guarantee.
- **DO** remember the enrolment race and the .NET 11 replacement. The child is enrolled after
  `Process.Start` returns, so a grandchild spawned in that window escapes the job;
  `PROC_THREAD_ATTRIBUTE_JOB_LIST` closes it but needs a raw `CreateProcess`. .NET 11's
  `ProcessStartInfo.KillOnParentExit` does both and would delete `ProcessJob` entirely — this project
  targets `net10.0`, so not yet.

## Diagnostics and logging

- **DO** check what is already wired before adding a logging stack. Measured here: the console
  provider comes with `WebApplication.CreateSlimBuilder`, and `AddWindowsService()` calls
  `logging.AddEventLog()` on its own whenever `WindowsServiceHelpers.IsWindowsService()` — see
  `dotnet/runtime`'s `WindowsServiceLifetimeHostBuilderExtensions`. Both channels existed; the
  minimum level was `Warning` and **nothing in the repository ever logged**, so both were wired to a
  silent source.
- **DON'T** believe that `Microsoft.Extensions.Logging.EventLog` is NativeAOT-fatal. Measured on
  .NET 10: `AddEventLog()` publishes with zero IL warnings, adds **0 bytes** (it is already pulled in
  by `AddWindowsService`), and at run time the entry really appears in the Windows Application log.
- **DO** expect an unregistered event source to be attributed to `.NET Runtime`. The entries are
  written and readable, so this is cosmetic — but it makes filtering by source impossible, and the
  fix is a single `HKLM` key written during the one elevated moment the product has.
- **DO** guard `AddEventLog()` with `OperatingSystem.IsWindows()`. Without it the build fails on
  CA1416, which reads as a platform-support error rather than a missing guard.
- **DO** write every log site as a `[LoggerMessage]` source-generated partial. CA1848 is enforced as
  an **error** in this repository, and the generated delegates are also the allocation-free,
  reflection-free path under NativeAOT. CA1873 additionally rejects a non-trivial expression as a log
  argument — hoist it to a local.
- **DO** get ETW from `AddEventSourceLogger()` rather than a custom `EventSource`. Measured at
  **+42.5 KB**, not the megabyte the received wisdom predicts, and verified with `dotnet-trace`
  against the published NativeAOT binary. A bespoke `EventSource` would be a second name for the same
  events under a GUID nobody knows.
- **DO** send a service's log to `%ProgramData%` and a foreground run's to `%LOCALAPPDATA%`, and have
  `doctor` print both. A service's own `%LOCALAPPDATA%` is under `C:\Windows\ServiceProfiles`
  (ADR 0009), and one shared file is LM Studio
  [#69](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/69): the first account to start
  owns it and every later account's writes fail silently. A `doctor` that printed only its own path
  would point at the wrong file exactly when the service is what needs diagnosing.
- **DO** cap the log by size and by generation. ollama rolls only when the server restarts and admits
  it in its own source (`// TODO consider rotation based on size or time, not just every server
  invocation`), so a long-lived daemon has one arbitrarily large file; llama.cpp opens with `"w"` at
  every start (`common/log.cpp`) and throws away the run that just crashed.
- **DO** write log lines synchronously and flush them. A background drain is faster and loses the
  last lines before a crash, which is the one moment the file exists for.
- **DON'T** let a logging failure reach the caller. ollama
  [#2147](https://github.com/ollama/ollama/issues/2147) is a service that crash-looped 151 times over
  a directory it could not create; a daemon that will not run because it cannot keep a diary is worse
  than one that runs and says so.
- **DON'T** log prompts, completions or request bodies, and don't add a switch that would. ollama's
  `OLLAMA_DEBUG_LOG_REQUESTS` writes full request bodies to temp files; the artefact outlives the
  debugging session that wanted it.
- **DO** put the launch-failure log around the *whole* of a worker start, not just readiness. A load
  that failed while resolving the payload produced nothing at all from the backend, because the only
  failure event sat after `Process.Start`.
- **DO** pass the whole `InferenceError` to an error writer, never `(error.Kind, error.Message)`. Four
  call sites took the two-argument overload and rebuilt the error without its `Detail`, so a real
  failure told the client `'…' failed to start.` while the backend had already said which release
  asset was missing. This repository already had a pitfall entry for exactly this on the embeddings
  surface; the overload let it recur.
- **DO** read the raw response bytes before "fixing" an encoder. PowerShell's
  `$_.ErrorDetails.Message` renders `'` as `\u0027`, which looks exactly like the default JSON
  encoder leaking through; the wire was correct.

## Scheduling

- **DON'T** compare a worker's load options with record equality to decide whether it can be reused.
  `ModelLoadOptions` holds `IReadOnlyList<string> DeviceIds`, which record equality compares **by
  reference**, so two independently built option sets naming the same devices silently force a
  reload. It also includes `KeepAlive`, which no worker ever sees — a second caller asking to hold
  the model for longer would tear down and relaunch it, which is ollama
  [#8903](https://github.com/ollama/ollama/issues/8903). Compare field by field, sequence-compare the
  devices, and exclude keep-alive.
  (`src/Rodel.Inference.Core/Scheduling/SchedulerPolicy.cs`)
- **DO** exclude a busy worker from the eviction candidates, rather than ranking it last. Ranking it
  last still selects it when nothing else is available, which interrupts the request it is serving —
  llama.cpp [#21678](https://github.com/ggml-org/llama.cpp/issues/21678) and its fix
  [#23640](https://github.com/ggml-org/llama.cpp/pull/23640), whose stated desired behaviour is
  "router waits because Model A is loading/running". Wait for it instead.
- **DO** give the eviction order a final total-ordering key. With equal keep-alives ollama's victim
  came from Go's map iteration order and "varied across runs and platforms"
  ([#10185](https://github.com/ollama/ollama/pull/10185)); a scheduler whose choice is not
  reproducible cannot be tested or explained.
- **DON'T** evict anything when evicting everything would still not be enough. Unloading one model at
  a time and re-checking discovers this only after the damage, so compute the minimal sufficient
  prefix up front and evict nothing when no prefix qualifies.
- **DON'T** add resident models into the memory budget. A freshly probed `HardwareProfile` already
  reports free memory net of everything loaded, so adding them back double-counts. A resident's
  measured footprint answers one question only — how much unloading it would give back — and it is
  credited to the device that held it, clamped to that device's total so a stale reading cannot
  invent capacity.
- **DON'T** apply a percentage threshold to free memory at admission. ollama refuses a load above
  80 % of free (`sched.go:551`); that is the hidden margin ADR 0003 D1 forbids, wearing a different
  name, and over-estimating is what cost 33.8 -> 4.7 tokens per second in ollama
  [#17099](https://github.com/ollama/ollama/issues/17099).
- **DON'T** poll device memory for recovery after an eviction. ollama samples free memory for five
  seconds and its timeout message is the entire user-facing error in
  [#4427](https://github.com/ollama/ollama/issues/4427) plus four duplicates
  ([#9160](https://github.com/ollama/ollama/issues/9160),
  [#9016](https://github.com/ollama/ollama/issues/9016),
  [#7654](https://github.com/ollama/ollama/issues/7654),
  [#7745](https://github.com/ollama/ollama/issues/7745)). Killing the process tree and awaiting exit
  is the event itself, not a proxy for it, and needs no timeout.
- **DON'T** rely on `--sleep-idle-seconds` to return device memory. It releases the model inside a
  living process, which keeps its device context — roughly 600 MB per idle worker (llama.cpp
  [#19379](https://github.com/ggml-org/llama.cpp/issues/19379),
  [#25570](https://github.com/ggml-org/llama.cpp/issues/25570)). Only process exit returns
  everything.
- **DO** reap a worker whose process has exited before planning. Left in the table it is offered for
  reuse and, worse, credits an eviction with memory the machine already has back.
- **DON'T** retry a failed load with reduced settings when the caller pinned nothing. `llama-server`
  runs `--fit` by default but reduces context only when `--ctx-size` was left unset
  (`fit.cpp:287-368`) and aborts fitting entirely on an explicit `n_gpu_layers` (`fit.cpp:375`), so a
  retry is the only fitting there is when something *was* pinned — and a worse-informed second guess
  when nothing was.
- **DO** bound worker restarts with a capped backoff. ollama's scheduler has none, and a daemon
  crash-looped 151 times in [#2147](https://github.com/ollama/ollama/issues/2147). The cap matters
  more than the curve: an uncapped ladder eventually refuses a model that has since been fixed.
- **DON'T** assume exceeding VRAM fails on Windows. Measured on an RTX 4090: `--ctx 262144
  --gpu-layers 28` on Qwen3-0.6B reports `CUDA0 holds 28.6 GB` on a 24 GB card and loads
  successfully, taking 41s instead of 14.5s, because the display driver spills the allocation into
  system memory. Nothing errors and nothing announces it, so the degraded-retry path is exercised far
  less often here than the estimate suggests — print the measurement next to the prediction instead
  of trusting either.

## Protocol compatibility

- **DON'T** let a `switch` on a request field end in a `_ => null` that means "no constraint".
  `OpenAiChatTranslator.ReadConstraint` did, and it swallowed three different things: a caller's
  GBNF grammar, a `json_schema` with no `schema`, and an unrecognised `response_format.type`. All
  three were answered with ordinary prose and nothing in the response said a constraint had been
  asked for, so the caller sees only a parser failing on valid text. The Responses surface got this
  right for the same field and cited the reason — ggml-org/llama.cpp#26145, `text.format` "accepted
  and disregarded" — while the Chat surface next to it did not.
  (`src/Rodel.Inference.Server/Protocols/OpenAiChatTranslator.cs`)
- **DO** read a top-level `grammar` on `/v1/chat/completions`. It is not in the OpenAI
  specification, but `llama-server` reads that exact field on that exact route
  (`server-common.cpp`, `oaicompat_chat_params_parse`: `auto grammar = json_value(body, "grammar",
  std::string())`, forwarded to `params.sampling.grammar` as `COMMON_GRAMMAR_TYPE_USER` by
  `server-schema.cpp`'s `field_json("json_schema")->add_alias("grammar")`), so a client already
  pointed at one works unchanged. Measured against a real worker: the same prompt answered with 64
  tokens of prose unconstrained, and exactly `yes` (2 tokens) with `root ::= "yes" | "no"`.
- **DON'T** decline it on the grounds that a caller-supplied grammar is a denial-of-service surface.
  This route already accepts an arbitrary **JSON Schema**, and the two open crash reports are in
  the schema-to-GBNF converter, not the GBNF parser — [#25283](https://github.com/ggml-org/llama.cpp/issues/25283)
  (stack overflow on deep nesting) and [#25284](https://github.com/ggml-org/llama.cpp/issues/25284)
  (null dereference on a crafted `pattern`). A rule that refuses the raw grammar while serving the
  more dangerous input is not a security rule.
- **DON'T** treat "ollama refused this nine times" as evidence to refuse it. ollama declined GBNF in
  [#1606](https://github.com/ollama/ollama/issues/1606) (72 reactions),
  [#565](https://github.com/ollama/ollama/issues/565) (68) and
  [#6237](https://github.com/ollama/ollama/issues/6237) (64) — that is 200+ reactions of *demand*,
  and it is exactly the shape ADR 0021 already acted on for reranking.
- **DO** move a worker's own conflict rules in front of the worker. `llama-server` refuses
  `grammar` + `json_schema` ("Cannot use both json_schema and grammar") and `grammar` + tools
  ("Cannot use custom grammar constraints with tools."), both in `oaicompat_chat_params_parse`.
  Refusing locally means the caller is told which of *its own* fields conflict, rather than being
  handed a failure from a process it does not know exists — and it costs no worker load.
- **DO** map a worker's 400 onto `InvalidRequest`, not `Internal`. Measured: a grammar that will not
  parse is answered by the worker with a clean 400 (`server-context.cpp` wraps
  `common_sampler_init` and calls `send_error(..., ERROR_TYPE_INVALID_REQUEST)`), and this
  repository rendered it as **500 `api_error`** — telling the caller their request was fine and this
  machine was broken. The worker survives, so there is no crash to report either.
- **DO** reduce a worker's error envelope to its `message` before folding it into an
  `InferenceError.Detail`. Passing it through whole lands a second JSON document inside the
  `message` string of the one this daemon renders, so the caller has to unescape a nested object to
  read one sentence: `{"message":"Worker returned 400. {\"error\":{\"code\":400,\"message\":\"…\"}}"}`.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerWorker.cs`)
- **DO** treat an empty string as "not asked for" rather than as a value. `grammar: ""` is how a
  client that always sends the field spells no grammar, and it is what the worker treats as absent;
  refusing it would reject a request that asked for nothing unusual.
- **DO** stream tool-call arguments as incremental fragments. OpenAI-compatible clients expect
  successive `function.arguments` deltas; buffering the whole call and emitting it once is a common
  source of silent incompatibility. ollama does exactly this — its parser waits for the complete
  call and `ToToolCalls` marshals the arguments in one go — which is
  [#9092](https://github.com/ollama/ollama/issues/9092), "enabling tools breaks stream=True".
  `llama-server` streams them correctly via `common_chat_msg_diff::compute_diffs`, so the work is to
  avoid destroying that on the way out.
  (`src/Rodel.Inference.Server/Protocols/OpenAiChatTranslator.cs`)
- **DO** give every tool call its real `index`. ollama emitted `0` for all of them
  ([#15457](https://github.com/ollama/ollama/issues/15457)), which collapses parallel calls into one
  on the client and silently loses all but the last.
- **DO** report `tool_calls` as the finish reason whenever the turn produced a call, whatever
  stopped generation. Clients branch on it to decide whether to run the tool, so `stop` makes the
  call silently ignored.
- **DO** send the caller's tool definitions to the worker. They were accepted by the contract and
  parsed correctly on the way back while never being serialized onto the wire, so tools were
  silently unavailable to the model with nothing reporting it.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerWorker.cs`)
- **DO** carry an assistant turn's own tool calls in conversation history, not just the tool result.
  A client replays both halves; dropping the half that says what was called stops every tool
  conversation after the first call. (`src/Rodel.Inference.Abstractions/InferenceRequest.cs`)
- **DO** serialize wire frames with `JavaScriptEncoder.UnsafeRelaxedJsonEscaping`. .NET's default
  escapes every non-ASCII character as `\uXXXX`, which roughly triples a Chinese or Japanese token
  stream one short token at a time, and writes `\u0022` where llama.cpp, ollama and the
  specification all write `\"`. "Unsafe" only means HTML-significant characters are not escaped,
  which matters when JSON is interpolated into markup and not when it is read by an API client.
  (`src/Rodel.Inference.Server/Protocols/OpenAiDtos.cs`)
- **DON'T** declare static members that read `Default.Options` inside a `JsonSerializerContext`'s
  own partial. They initialize before the generated `Default` does, and the failure is a
  `TypeInitializationException` wrapping a `NullReferenceException`, which reads like a serializer
  fault rather than an ordering mistake. Put them in a separate static type.
- **DON'T** give a minimal-API handler a signature that is exactly `RequestDelegate`
  (`async (HttpContext) => Task`). The route source generator cannot intercept it and the build
  fails with `CS9144` pointing at generated code, which looks unrelated to the handler. Take a
  `CancellationToken` as well.
- **DO** flush the response after every SSE frame and set `X-Accel-Buffering: no`. Without both, a
  proxy or the framework buffers the stream and it arrives in one delivery at the end, which is
  indistinguishable from the server not streaming.
- **DO** support `encoding_format: base64` on `/v1/embeddings`. The official `OpenAI` NuGet package
  sets it on **every** embedding request — all three input overloads of `EmbeddingClient` do it
  unconditionally — and older releases threw outright on an array of numbers, which is ollama
  [#6934](https://github.com/ollama/ollama/issues/6934). For a .NET-first project this is mandatory.
  The payload is little-endian IEEE 754 float32.
  (`src/Rodel.Inference.Server/Protocols/OpenAiEmbeddings.cs`)
- **DO** treat `--embeddings` as changing what a worker *is*, not what it can do. The flag
  *restricts* `llama-server` to the embedding endpoints, so one model asked for chat and embeddings
  is two workers, and the reuse predicate has to compare purpose or an embedding request gets handed
  a chat worker that cannot answer it.
  (`src/Rodel.Inference.Abstractions/IInferenceWorker.cs`)
- **DO** order a batch of embeddings by the index the worker reports, not by arrival. A batch is
  answered by several slots, so arrival order is not request order, and a caller pairing vectors
  with its own inputs positionally would silently get the wrong text for the wrong vector.
- **DON'T** normalise a rerank score. `llama-server` returns the raw cross-encoder logit — measured
  on `bge-reranker-v2-m3` as **+3.47** for a relevant document and about **−11** for the rest — while
  Cohere, Jina and TEI all present `[0, 1]`. Matching them buys nothing, because ranking is invariant
  under any monotonic transform, so a sigmoid changes no ordering and affects only a threshold, which
  is model-specific either way (jina-reranker-v2's own HF discussion #11: after their sigmoid every
  score exceeds 0.5). It is also wrong for half the models: llama.cpp applies `ggml_soft_max` to the
  rerank head for `LLM_ARCH_QWEN3`/`QWEN3VL` and no other, so those already emit `[0, 1]`. Assuming a
  range is [open-webui#22298](https://github.com/open-webui/open-webui/issues/22298), a 0.7 threshold
  on raw logits that filtered out every result and returned an empty search with no error.
  (`src/Rodel.Inference.Server/Protocols/OpenAiRerank.cs`)
- **DO** detect a reranker from `cls.output.weight` in the tensor list, not from metadata. Measured
  across this store's three models, a reranker declares **no `*.pooling_type` key at all** —
  `bge-reranker-v2-m3` has none, while the *embedding* model has one — so the metadata cannot answer
  the question and the only evidence is the classification head. llama.cpp creates the same tensor
  with the comment `// output rerank head` (`models/qwen3.cpp`), so one rule covers BERT and Qwen3
  rerankers alike. **DON'T** widen it to a bare `cls`: that is also the pretraining pooler an ordinary
  BERT encoder carries, and admitting every BERT embedding model as a reranker trades a diagnosable
  refusal for confident nonsense.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgufMetadata.cs`)
- **DO** decide the rerank response shape from the **body**, not the route. `texts` is the Text
  Embeddings Inference dialect and is answered with a bare array whose score field is `score`;
  `documents` is the Jina dialect and gets the envelope with `relevance_score`. This is
  `llama-server`'s own rule (`bool is_tei_format = body.contains("texts")`), and it is the better one
  because a client sending `texts` does so on whatever path it was configured with. **DON'T**
  truncate the TEI shape unasked — LlamaIndex's TEI post-processor asserts it received exactly as many
  scores as it sent documents, so returning fewer raises inside the client rather than degrading the
  ranking.
- **DO** refuse a rerank request for a non-reranker *before* launching a worker. The alternative is
  several seconds of loading, a failure inside the worker, and device memory now held by a resident
  that cannot answer the only kind of request it exists for.
- **DO** accept `return_text` as well as `return_documents` on a rerank request, and echo the text
  when either is set. Nine of ten rerank clients surveyed never read the echo — they map back through
  `index` into the list they already hold — so it looks like dead weight, and this repository nearly
  deleted it on exactly that reasoning. The tenth decides it: Dify's HuggingFace TEI provider sends
  `{"query","texts","return_text":true}` (`models/huggingface_tei/models/helper.py:198`) and then
  reads `result["text"]` with **no fallback** (`.../rerank/rerank.py:64`), and its Cohere provider
  does the same with `return_documents=True` and `result.document.text`. Reading only the Jina
  spelling answers the TEI client with a `KeyError` — a defect that survives every test of one's own
  renderer, because the shape is valid and merely incomplete. **DON'T** default the echo on, though:
  Jina's API does, and the nine clients that ignore it would pay for it on every request.
- **DON'T** delete an element because most clients ignore it. "What breaks if this is removed" is the
  right question and the answer has to come from reading the clients, not from counting them — the
  one integration that reads a field with no fallback outweighs nine that never look at it.
- **DON'T** give a worker-protocol DTO the same name as a wire-surface DTO. `Rerank{Request,Response,
  Result}Dto` existed in both `Runtime.LlamaCpp` and `Server`, and the test project — which sees the
  internals of both — failed with `CS0104` pointing at the *test's* helper signature rather than at
  the collision. Name the worker side for the worker's job (`RerankTaskDto`, `RerankScoresDto`,
  `RerankScoreDto`). Same family as the `ResolvedEndpoint` collision below.
- **DON'T** drop `InferenceError.Detail` when rendering an error to a client. Asking an embedding
  model to chat produced `{"message":"Worker returned 500."}` while the worker had already said "the
  current context does not logits computation" — the answer was in hand and thrown away one layer
  before the caller. Fold it in, bounded, because a worker's detail can be a log.
  (`src/Rodel.Inference.Server/Protocols/OpenAiError.cs`)
- **DON'T** use `JsonSerializer.SerializeToElement` in the executable. It is reflection-based and
  NativeAOT rejects it at build time with `IL2026`/`IL3050`; build the element with a
  `Utf8JsonWriter` instead. The AOT gate catching this at introduction rather than at release is
  exactly what it is for.
- **DO** check the cancellation token inside a protocol renderer, not only in the event source. An
  async iterator does not observe its own `[EnumeratorCancellation]` token automatically, so a
  renderer that only forwards it keeps producing frames for a client that has gone away — and a
  test written against a source that never completes hangs instead of failing, which is how this was
  found. (`src/Rodel.Inference.Server/Protocols/OpenAiChatTranslator.cs`)
- **DON'T** answer on another tool's default port. A client that found this daemon on 11434 would
  believe it had found ollama, and the first protocol difference would surface as a parse error with
  nothing pointing at the cause.
- **DO** route `GET /v1/models/{id}` as a catch-all `{*id}`. A model reference here is
  `hf:owner/repo:quant` — slashes *and* colons — so a single-segment parameter matches only the
  shortest names and 404s every real one. Before it was mapped at all, the route returned a **bare
  404 with an empty body**: a strict client got nothing to parse.
- **DON'T** assume the official SDKs pre-flight `models.retrieve()`. Neither `openai-python` nor
  `openai-node` calls it on any completion path — both merely define it. The clients that do probe a
  model-info endpoint are application-layer ones, and there a failure is fatal rather than degrading:
  Cline's model picker refuses to render (cline/cline#7941), and LiteLLM shipped without the route
  until August 2025 (BerriAI/litellm#13128).
- **DO** wire a usage field's source before exposing it. `InferenceUsage.CachedPromptTokens` was
  populated by nothing, so `prompt_tokens_details.cached_tokens` would have been a wire field that
  could never fire. `llama-server` does not fill OpenAI's `prompt_tokens_details`; it reports the
  reused prefix as `cache_n` in its own `timings` block on the final chunk. Measured: 412 of 421
  prompt tokens on the second request sharing a prefix.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerStreamReader.cs`)
- **DO** omit a usage detail rather than report a hard zero. "Nothing was cached" and "nobody
  measured" are different statements and only one of them is true when the backend said nothing.
- **DO** wait for a busy worker when unloading on demand, and remove it from the reuse table *before*
  waiting. Interrupting is the rule eviction already rejects; and leaving it leasable means a request
  arriving during the drain keeps the unload waiting indefinitely.
  (`src/Rodel.Inference.Core/Scheduling/ModelScheduler.cs`)
- **DO** treat unloading something that is not resident as a success reporting `false`. The caller
  asked for the memory to be free, and it is.
- **DON'T** serve `POST /v1/completions` by mapping the prompt onto a chat message. The endpoint
  exists to *bypass* the chat template, so applying one produces plausible and wrong output for
  exactly the instruct models that use it. `langchain_openai.OpenAI` still routes there, so the demand
  is real — which makes a naive implementation worse than none.
- **DO** refuse, not warn, when asked to bind beyond loopback with no API key. An open inference
  endpoint is somebody else's GPU and every stored model; a startup warning scrolls past and is
  never seen again. (`src/Rodel.Inference.Server/Commands/ServeCommand.cs`)

## The Anthropic Messages surface

- **DO** allocate a content block's `index` from a counter incremented when the block is actually
  opened, never from a calculation over which kinds of block the response turned out to contain. The
  SDKs use it as a **direct subscript** into the message they are accumulating
  (`anthropic/lib/streaming/_messages.py:465`), so a gap raises `IndexError` inside the client. A
  server that reserved index 1 for a text block it then decided not to emit — going straight from
  thinking to a tool call — is jundot/omlx
  [#1353](https://github.com/jundot/omlx/issues/1353), with the same crash reported against the SDK
  in anthropics/anthropic-sdk-python
  [#1192](https://github.com/anthropics/anthropic-sdk-python/issues/1192). llama.cpp derives the
  index (`(has_thinking?1:0) + (has_text?1:0) + tool_call_index`, `server-task.cpp:908`) and the
  inputs differ between its streaming and final paths — `text_started` in one, `has_text` in the
  other. (`src/Rodel.Inference.Server/Protocols/AnthropicMessagesTranslator.cs`)
- **DON'T** build the non-streaming `content` array with a different algorithm from the streamed
  blocks. The specification defines a streamed block's `index` as "its index in the final Message
  `content` array", so the two shapes are one fact and computing them twice is how they come to
  disagree. Drive both from one sequencer and assert they match.
- **DO** put `"input": {}` on a `tool_use` block's `content_block_start`. The specification's
  `ToolUseBlock` requires the key and the SDKs merge `input_json_delta` fragments into it; llama.cpp
  omits it entirely (`server-task.cpp:918`).
- **DO** report `stop_reason: "tool_use"` whenever the turn produced a tool block, whatever stopped
  generation. Clients dispatch their agent loop on that exact string, and a proxy returning
  `end_turn` for a turn holding a `tool_use` block made SDK consumers drop the call silently —
  maximhq/bifrost [#4065](https://github.com/maximhq/bifrost/issues/4065).
- **DON'T** map an unrecognised finish reason onto `stop_sequence`. ollama's `mapStopReason` uses it
  as the `default` branch (`anthropic/anthropic.go:709`), so a **closed connection**
  (`DoneReasonConnectionClosed`) is reported to the client as a stop sequence having fired — while
  the accompanying `stop_sequence` field is never assigned and carries `omitempty`, so the string is
  absent rather than null. Its own documentation lists only three values the code can emit four of.
- **DON'T** claim `stop_reason: "stop_sequence"` at all unless the backend can actually say one
  fired. llama-server's OpenAI chat surface reports `"stop"` for an end-of-sequence token and for a
  matched stop string alike (`server-task.cpp:493`), and its `stop` parameter is documented as
  "generation stops when one is produced, and the string is **not included in the output**"
  (`server-schema.cpp:483`) — so neither which sequence fired nor whether one fired reaches the
  control plane. The only channel that carries it is `"verbose": true`, which attaches the entire
  detokenized prompt to the response (`server-context.cpp:2096`). llama.cpp fills the
  `stop_sequence` field and never emits the reason; ollama emits the reason and never fills the
  field. Emit the field as an explicit `null` and do not guess.
- **DO** accept `x-api-key` as well as a bearer token. The Anthropic SDKs authenticate with that
  header and never send `Authorization`, so a daemon reading only the bearer token answers every
  request from an official client with 401 while the key is correct.
  (`src/Rodel.Inference.Server/Protocols/ControlPlane.cs`)
- **DON'T** return the OpenAI error envelope to an Anthropic client. The shapes are nearly identical
  and the difference is the outer `{"type":"error", ...}` wrapper the SDKs branch on; a proxy that
  got this wrong delivered `"type":"None"` to Claude Code — BerriAI/litellm
  [#16679](https://github.com/BerriAI/litellm/issues/16679). Anthropic also has no 502 and no 503:
  "temporarily cannot serve this" is **529 `overloaded_error`**, which the SDKs retry with backoff.
- **DO** end every successful stream with `message_stop`, and **DON'T** send one after an `error`
  event. The SDKs settle their accumulated message on `message_stop` and wait indefinitely without
  it, and the specification makes the error event itself terminal. This is the opposite of the
  OpenAI surface, where the error frame is followed by `data: [DONE]` — which is the point of
  rendering each protocol rather than proxying one.
- **DO** write already-serialized JSON through a hand-written `JsonConverter` calling
  `Utf8JsonWriter.WriteRawValue`. A tool call's arguments arrive as a string and have to leave as an
  object; `JsonSerializer.SerializeToElement` is reflection-based and the AOT gate rejects it, and a
  `JsonElement?` property is the source-generator's `SYSLIB1030`.
  (`src/Rodel.Inference.Server/Protocols/AnthropicDtos.cs`)
- **DO** run the real SDK against the daemon before believing the surface works. `pip install
  anthropic`, then `stream.get_final_message()` — that call is the accumulator that raises on a bad
  block index, and a tool call arriving as a parsed `dict` is proof the fragments were framed
  correctly. Neither is observable from a unit test of one's own renderer.

## The OpenAI Responses surface

- **DON'T** send `data: [DONE]` on a Responses stream. It belongs to Chat Completions; here Codex CLI
  reports `Failed to parse SSE event: expected value at line 1 column 2, data: [DONE]` and then
  **ends the session claiming success** with `last_agent_message: None`, no output and no tools run —
  BerriAI/litellm [#14846](https://github.com/BerriAI/litellm/issues/14846). The stream ends with
  `response.completed`, `response.incomplete` or `response.failed`, and a test asserts no input
  produces the marker. (`src/Rodel.Inference.Server/Protocols/ResponsesTranslator.cs`)
- **DO** emit `response.created` before consuming the first canonical event, not in reply to one.
  Both accumulators refuse to start on anything else — Python raises `RuntimeError("Expected to have
  received 'response.created' before ...")` and Node throws `OpenAIError` — so a worker that fails
  immediately would open the stream with `response.failed` and take the client's SDK down with it.
- **DO** report a truncated response as `status: "incomplete"` with
  `incomplete_details.reason: "max_output_tokens"`. `completed` makes the Node SDK parse the
  accumulated text believing the model finished and throw `SyntaxError: Unterminated string in JSON`
  — openai/openai-node [#1839](https://github.com/openai/openai-node/issues/1839), fixed by
  [#1852](https://github.com/openai/openai-node/pull/1852). Both llama.cpp (`server-task.cpp:611`)
  and ollama (`responses.go`, `processCompletion`) hard-code `completed`.
- **DO** expect the Python SDK's own helper to reject a correctly-reported truncation.
  `get_final_response()` looks only for `response.completed` and raises `RuntimeError: Didn't receive
  a 'response.completed' event.`; the word "incomplete" does not occur anywhere in
  `openai/lib/streaming/responses/_responses.py`. Measured against a real daemon. Document it rather
  than lying with `completed` — the non-streaming path parses the same response correctly.
- **DON'T** invent a `response.cancelled` event, and **DON'T** answer cancellation by sending nothing
  either. The specification's event union has none — `cancelled` is only a `status` value — and the
  Node accumulator ends its switch in `assertNever`, throwing
  `OpenAIError("Unhandled response stream event: ...")` for anything unknown. But ending the stream
  silently leaves a client that is still connected waiting for a terminal event forever, which is the
  only case the branch could fire in. Send `response.incomplete` — the one lifecycle event whose name
  does not claim the response finished — and let `status` carry the truth.
- **DO** allocate `output_index` and `content_index` when an item or a part is actually opened, and
  drive the streamed events and the final `output` array from one sequencer. Both accumulators use
  them as direct subscripts: Python raises `IndexError` on
  `snapshot.output[event.output_index]`, Node throws `OpenAIError("missing output at index N")`.
- **DO** announce a `content_part.added` carrying a `reasoning_text` part before any
  `response.reasoning_text.delta`. The delta carries a `content_index` and the Node accumulator
  subscripts `output.content[content_index]`, throwing `OpenAIError("missing content at index 0")`
  when nothing opened it. llama.cpp goes straight from `output_item.added` to the delta.
- **DO** put raw thinking in a reasoning item's `content` and leave `summary` an empty array. ollama
  routes it through `response.reasoning_summary_text.*` **and** reports it as `encrypted_content`
  (`responses.go:1150`), which asserts two things about the text that are not true.
- **DO** send `logprobs` on `response.output_text.delta` and `.done` even when none were requested,
  and **not** on the reasoning events. SDK 1.97.1 made it required and every third-party server that
  omitted it began failing validation — openai/openai-python
  [#2489](https://github.com/openai/openai-python/issues/2489).
- **DO** carry `name` on `response.function_call_arguments.done`. Sending it as null broke the SDK's
  discriminated union — openai/openai-python
  [#2723](https://github.com/openai/openai-python/issues/2723) — and without it a client cannot tell
  which of several parallel calls was finalized. ollama omits it.
- **DON'T** report `output: null` on a terminal event. It crashes the Python SDK inside
  `parse_response` with `TypeError: 'NoneType' object is not iterable` — openai/openai-python
  [#3459](https://github.com/openai/openai-python/issues/3459). An empty response is `[]`.
- **DON'T** serialize the response while dropping nulls. The required-but-nullable fields are exactly
  the ones a `exclude_none` pass removes, and a proxy that did it made Codex CLI fail with
  `OutputTextDelta without active item` — BerriAI/litellm
  [#20975](https://github.com/BerriAI/litellm/issues/20975).
- **DON'T** read a Responses tool definition the Chat Completions way. It is **flat** —
  `{"type":"function","name":...,"parameters":...}` — and looking under `function` reports
  `Missing required parameter: 'tools[0].name'`, the second defect in litellm#14846.
- **DO** keep a `function_call` item's `id` and `call_id` apart. `id` names the output item; `call_id`
  is the handle a client puts on the `function_call_output` it sends back. There is no `tool` role on
  this surface — a tool result is an `input` item.
- **DON'T** echo `store` on the response. It is a request-only field and does not exist on the
  `Response` object; ollama invents it and reports `false`.
- **DO** check the `error` event's discriminator before relying on it: it is `"type": "error"`, not
  `"type": "response.error"` (`openai-python`'s `response_error_event.py`, `type: Literal["error"]`).
  A mid-stream failure is better reported as `response.failed`, which carries the whole response the
  accumulators settle on.
- **DO** derive item identifiers from the response id rather than randomising them. Both upstreams
  randomise, which makes a stream impossible to pin as bytes and an identifier impossible to trace
  back to the response that produced it.
- **DON'T** conclude a surface is broken because a small model did not call a tool. Measured here:
  the same prompt produced a tool call on the Chat route and none on the Responses route, three runs
  each later produced none on either, and a firmer prompt produced one three times out of three on
  Responses. Run the differential before hunting.

## Service discovery & the client package

- **DON'T** reuse a bind address as a connect address. `0.0.0.0` and `::` are valid to listen on and
  are not routable targets; connecting to one fails outright on Windows. Three independent projects
  shipped this: ollama [#13377](https://github.com/ollama/ollama/issues/13377) hung a desktop app on
  a loading screen forever and was fixed by adding a dedicated `ConnectableHost()` in
  [#14885](https://github.com/ollama/ollama/pull/14885); ollama-python
  [#407](https://github.com/ollama/ollama-python/issues/407) is the same bug unfixed; llama.cpp
  [#17862](https://github.com/ggml-org/llama.cpp/issues/17862) is its own router telling a child to
  connect to `0.0.0.0` and logging "failed to notify router server". Convert where the address is
  *written*, so nothing downstream has to remember.
  (`src/Rodel.Inference.Core/Daemon/DaemonEndpoint.cs`)
- **DON'T** put `localhost` in a default endpoint. Measured on Windows, it resolves to `::1` before
  `127.0.0.1`, and a daemon bound to `127.0.0.1` refuses the IPv6 attempt — so a client that takes
  the first resolved address concludes nothing is running. Here that conclusion means hosting a
  second engine and loading the same weights twice. Spell the literal loopback address.
- **DO** make a health endpoint say *who* is answering. Any process can hold a port and return
  `200`, and both wrong answers are expensive: attaching to a stranger, or hosting a second engine
  because a live service went unrecognised. Foundry Local
  [#146](https://github.com/microsoft/Foundry-Local/issues/146) is a stop that left a process holding
  the port; ollama's handshake is a bare `HEAD /` with nothing to identify it.
  (`src/Rodel.Inference.Server/Protocols/ControlPlane.cs`)
- **DON'T** reduce that handshake to a boolean. A connection failure means nobody answered; a 401
  means a service answered and rejected the credentials. Folding both to false makes an
  auto-discovered keyed daemon trigger Embedded fallback and load a second copy of the model. Carry
  an explicit probe failure and name `RODEL_INFERENCE_API_KEY`.
  (`src/Rodel.Inference/Engine/InferenceEngine.cs`)
- **DON'T** rely on a fixed default port alone to find a local service. `--port 9999` then makes the
  service invisible to every client — Foundry Local
  [#317](https://github.com/microsoft/Foundry-Local/issues/317) (a fresh port per run breaking
  clients) and [#13](https://github.com/microsoft/Foundry-Local/issues/13) (`--port` not honoured at
  all). Have the daemon record its endpoint, and still make whatever it names pass the handshake, so
  a note left by a daemon that died needs no cleanup rule.
- **DON'T** coerce an unusable endpoint onto the default. ollama's `envconfig` warns and substitutes
  its default port, which turns a typo into a client talking confidently to the wrong place. Report
  the value as written.
- **DO** fail loudly when an endpoint somebody *stated* does not answer, and fall through only for
  one that was merely looked for. Without the first half, a typo becomes an application silently
  holding a second copy of an 8B model — the waste ollama declined to fix in
  [#11196](https://github.com/ollama/ollama/issues/11196) and observed in
  [#9625](https://github.com/ollama/ollama/issues/9625), and that Foundry Local answers with "each
  service instance has independent memory" in
  [#317](https://github.com/microsoft/Foundry-Local/issues/317).
  (`src/Rodel.Inference/Engine/EngineResolution.cs`)
- **DON'T** start a background service on the user's behalf from a library. ollama
  [#8783](https://github.com/ollama/ollama/issues/8783) is 28 reactions on "Ollama Auto-Starts on
  Windows Without User Permission"; hosting in-process is a complete answer to "nothing is running".
- **DO** dispose only what the facade created. In client mode the service was there first and other
  applications may be using it; a caller-supplied `HttpClient` is still the caller's. Every
  comparable library converged on this — Foundry Local's `Dispose` frees only its `HttpClient` and
  stopping the service is a separate call, and OllamaSharp disposes its transport only when it
  constructed it.
- **DO** report which mode was resolved and why. No comparable SDK does — Foundry Local, LM Studio,
  OllamaSharp and LLamaSharp expose a resolved endpoint at most — and a silently-chosen embedded mode
  costs double the device memory with nothing on screen to say so.
- **DON'T** turn a failed service model listing into an empty list. A 401 or 500 then becomes "the
  model is absent", and a command allowed to fall back from an auto-discovered service responds by
  downloading the model and running a second engine — hiding the service failure and spending device
  memory for the wrong reason. Propagate the service's error; only a successful list missing the
  requested id is absence. (`src/Rodel.Inference/Sessions/ClientSession.cs`)
- **DO** validate the model-list envelope as well as its JSON syntax. A missing `data`, a null entry
  or an empty/non-qualified id is not an empty store; treating it as one triggers Embedded fallback
  and hides a broken service response. (`src/Rodel.Inference/Sessions/ClientSession.cs`)
- **DON'T** treat an SSE stream that ended without its terminal marker as a normal stop. A service
  that dies mid-response otherwise looks exactly like a model that finished, and the caller gets a
  silently truncated answer with nothing to distinguish it — the worst shape a failure can take.
  Track whether `data: [DONE]` actually arrived.
  (`src/Rodel.Inference/Sessions/OpenAiEventReader.cs`)
- **DO** give a resolved endpoint a trailing slash before combining relative paths with it.
  `new Uri(new Uri("https://gateway/inference"), "v1/models")` resolves against the *containing
  directory* and yields `https://gateway/v1/models`, quietly dropping the prefix a reverse proxy is
  serving under. (`src/Rodel.Inference.Core/Daemon/DaemonEndpoint.cs`)

## Microsoft.Extensions.AI adapters

- **DO** assemble streaming tool calls before handing them to `Microsoft.Extensions.AI`. It is the
  exact opposite of the wire requirement: OpenAI clients need incremental `function.arguments`
  fragments, and M.E.AI needs one `FunctionCallContent` whose `Arguments` dictionary is complete.
  Its own OpenAI adapter buffers per tool-call index and emits one consolidated content after the
  stream ends, and `FunctionInvokingChatClient` acts on nothing less — the confusion in
  dotnet/extensions [#5542](https://github.com/dotnet/extensions/issues/5542).
  (`src/Rodel.Inference/Ai/ChatUpdateTranslator.cs`)
- **DON'T** finalize a tool call on a "call complete" event when the same code must serve a wire
  format that has no such event. Chat Completions cannot render `ToolCallCompleted`, so it does not
  survive the round trip and the in-process and attached paths would disagree. Finalize at the
  terminal event instead.
- **DO** give every update the same `MessageId` (and set it equal to `ResponseId`). The library
  starts a new `ChatMessage` whenever the author, role or message id changes, so a response whose
  updates disagree folds into several assistant messages rather than one.
- **DO** report usage as a `UsageContent` in `Contents`. `ChatResponseUpdate` has no usage property,
  and a client that never emits one gives its consumer no token accounting at all.
- **DO** always ask the daemon for `stream_options.include_usage`. The counts arrive in a trailing
  frame the daemon omits unless asked.
- **DO** answer `GetResponseAsync` by folding the streaming updates with `ToChatResponseAsync`.
  Answering the two shapes from two code paths is how they come to disagree about finish reason,
  usage or which contents landed in the message.
- **DO** implement `GetService` to return the client itself and its metadata, and nothing for a key
  it never registered. The contract is "itself or any services it might be wrapping", and returning
  null breaks telemetry and middleware discovery.
- **DON'T** bake `UseFunctionInvocation` into a leaf `IChatClient`. It is middleware in the
  `Microsoft.Extensions.AI` package, implementations reference only
  `Microsoft.Extensions.AI.Abstractions`, and baking it in forces the dependency on everyone.
- **DO** alias `ChatRole` in any file that sees both. A file under `namespace Rodel.Inference.Tests`
  resolves the unqualified name to `Rodel.Inference.ChatRole` regardless of the
  `using Microsoft.Extensions.AI`, and the error points at the argument rather than the namespace.
- **DON'T** compare two compile-time constants in an MSTest assertion. `MSTEST0032` fails the build
  for a condition known to be always true, which is easy to write when pinning a documented value —
  assert it through something computed instead.

## Windows service hosting

- **DO** measure whether a session-0 service can reach the GPU before believing it cannot. The
  received wisdom is that a WDDM device is unreachable from session 0, and it is why ollama ships no
  service installer ([#4658](https://github.com/ollama/ollama/issues/4658): "we do not currently
  offer an installer that registers a system service… you can use NSSM") and why Foundry Local runs
  in the user's context. Measured here on an RTX 4090 with `llama-bench`, session 0 reached CUDA at
  5194 t/s prefill as `SYSTEM` and 4545 t/s as `LocalService`, against 5111 t/s from an interactive
  session. Twenty minutes of measurement reversed the design.
- **DO** run the daemon as `NT AUTHORITY\LocalService`, not `LocalSystem`. It executes downloaded
  native binaries, and least privilege was measured to reach the GPU just as well — so there is no
  trade to make. (`src/Rodel.Inference.Server/Commands/WindowsServiceHost.cs`)
- **DO** grant the service account read on the model store and write only on the payload directory.
  A daemon that cannot write to the model store cannot be talked into filling the system disk with a
  model nobody asked for, and it never pulls into that store anyway.
- **DON'T** check that the models directory is *writable* in `serve`. The daemon only reads it, and
  the probe file that check writes is what stopped the service starting: it failed for an account
  granted read and deliberately nothing more, `serve` returned before the host started, and the SCM
  reported a thirty-second timeout pointing at nothing.
  (`src/Rodel.Inference.Core/Configuration/StorePaths.cs`)
- **DO** use `builder.Services.AddWindowsService()`, never `builder.Host.UseWindowsService()`. The
  latter throws under ASP.NET Core minimal hosting, which is
  [dotnet/runtime#69212](https://github.com/dotnet/runtime/issues/69212). It is a no-op outside the
  SCM, so the same binary stays usable as a foreground command, and it publishes clean under
  NativeAOT.
- **DON'T** do anything slow before the host signals started. The SCM kills a service that has not
  reported running within thirty seconds, with Error 1053
  ([dotnet/runtime#77861](https://github.com/dotnet/runtime/issues/77861)). Probe devices after
  `StartAsync` returns, never before.
- **DO** pass `sc.exe` each `key=` and its value as **separate** arguments. `"start= auto"` as one
  argument becomes a single quoted token and `sc` rejects it with 1639, "invalid start= field" —
  which reads as though the value is wrong rather than the argument boundary.
  (`src/Rodel.Inference.Server/Commands/ServiceCommand.cs`)
- **DON'T** register a service whose executable lives inside a user profile. A service account
  reaches `Program Files` because it belongs to `BUILTIN\Users`, and a profile grants that group
  nothing; registration succeeds and the service then fails to start with "Access is denied", naming
  no file. Refuse at install with the remedy.
- **DON'T** put a file two different accounts must share inside `%LOCALAPPDATA%`. A service's is
  under `C:\Windows\ServiceProfiles`, so a discovery note written there is invisible to every client
  — which would leave an installed service undiscoverable by exactly the applications it exists to
  serve. Use `%ProgramData%` and grant it at install.
  (`src/Rodel.Inference.Core/Daemon/DaemonRegistration.cs`)
- **DO** stop a service and wait for it before deleting the registration. A registration removed
  while the process lives leaves the daemon holding the port and its workers holding device memory,
  which is Foundry Local [#146](https://github.com/microsoft/Foundry-Local/issues/146).
- **DO** publish what the *service* can see rather than what the console session can see. They are
  different questions, and a machine that silently drops to CPU otherwise presents as inference that
  is mysteriously ten times slower. An empty accelerator list and an absent one mean different
  things: "asked, found none" and "have not been able to ask".
- **DO** install the service for real before believing it works. Three defects in this feature — the
  `sc.exe` argument boundary, the unreadable executable path, and the writability check — were each
  invisible to unit tests, to the AOT smoke test and to `--help`.
- **DO** read the SCM's own event log when a service will not start. Event 7000 carries the reason
  ("Access is denied" versus "did not respond in a timely fashion"), and 7045 prints the exact
  command line that was registered, which is the fastest way to see a quoting mistake.

## A CLI that shares a service

- **DON'T** let an interactive command load a model the local service already holds. That is a
  second copy of the weights in device memory, and it is the waste ollama users hit by running a
  second server — [#13230](https://github.com/ollama/ollama/issues/13230),
  [#9054](https://github.com/ollama/ollama/issues/9054),
  [#11196](https://github.com/ollama/ollama/issues/11196).
  (`src/Rodel.Inference.Server/Commands/RunPlacementPolicy.cs`)
- **DO** run privately whenever a load option was pinned, and never reload the service's copy to
  honour it. Context length and layer offload are decided at load time, so a pinned value leaves
  only three behaviours: ignoring it silently, which is LM Studio
  [#1463](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463); reloading a model other
  applications are using, which is ollama [#8029](https://github.com/ollama/ollama/issues/8029),
  [#8903](https://github.com/ollama/ollama/issues/8903),
  [#10948](https://github.com/ollama/ollama/issues/10948); or a private worker, which is the only
  one that is both honest and harmless.
- **DON'T** compare pinned options against what a service already holds in order to attach anyway.
  It saves a worker only when they happen to match, and needs a rule for whether an explicit
  `--ctx 4096` equals a model loaded at the backend's default — a rule that exists only to
  disambiguate the optimisation that created it.
- **DON'T** stop and ask the user which behaviour they want when a conflict is detected. A command
  that may be scripted must decide; the printed reason is what makes the decision reviewable.
- **DO** ask the service what it serves rather than comparing store paths. A service is pinned to
  the store it was installed against, so it can be running and still not serve what was just pulled
  into a different one, and its own model list is the answer that cannot be stale.
- **DON'T** print a local prediction-versus-measurement comparison for a load this process did not
  perform. Read the residency back from the service instead; showing a state the runtime is not in
  is Jan [#8517](https://github.com/janhq/jan/issues/8517), a model displayed as loaded while device
  memory was empty.
- **DO** expect a shared model to outlive the conversation. Once a run attaches, leaving the session
  no longer frees device memory — the service's keep-alive owns it, and users are repeatedly
  surprised by this: ollama [#5272](https://github.com/ollama/ollama/issues/5272),
  [#7773](https://github.com/ollama/ollama/issues/7773).
- **DO** measure a binary-size claim after the reference is actually *used*. Referencing a project
  and not calling it costs nothing, because the trimmer removes it — the same reference measured
  0.00 MB unused and 3.4 MB once the attached path called into it.

## A tray icon

- **DON'T** use `HWND_MESSAGE` for the window that receives Shell callbacks. `TaskbarCreated` is a
  **broadcast**, and message-only windows are excluded from broadcasts by design, so the icon
  vanishes for good the first time Explorer restarts and nothing in the process is aware of it. Use
  a hidden top-level `WS_POPUP | WS_EX_TOOLWINDOW`.
  (`src/Rodel.Inference.Tray/Shell/TrayWindow.cs`)
- **DO** send `NIM_SETVERSION(NOTIFYICON_VERSION_4)` after **every** successful `NIM_ADD`, including
  the one that recovers from `TaskbarCreated`. The version is not persistent and `NIM_MODIFY` does
  not carry it; without it the callback carries neither the screen position nor the icon id, so the
  icon is present and mute. ollama never selects it at all.
  (`src/Rodel.Inference.Tray/Shell/NotifyIcon.cs`)
- **DO** identify the icon with a **stable GUID** and delete it defensively before adding. A
  window-handle-and-id pair changes every run, so Windows treats each run as a new icon and forgets
  the user's decision to promote it out of the overflow area; the pre-delete costs nothing because
  the Shell treats deleting a missing icon as a harmless failure, and it keeps the add retryable
  after an abnormal exit.
- **DO** `NIM_DELETE` on the way out, including on `WM_ENDSESSION` when `wParam != 0`. Otherwise the
  Shell keeps a ghost entry that only disappears when the user happens to hover over it — the
  duplicate-icon class of bug in Jan [#2305](https://github.com/janhq/jan/issues/2305). **DON'T**
  exit on `WM_ENDSESSION` when `wParam == 0`: that means another application or the user cancelled
  logoff/shutdown and the session is continuing. (`src/Rodel.Inference.Tray/Shell/TrayWindow.cs`)
- **DO** keep the Win32 message thread as the sole owner of UI and notification-icon state, and
  **DON'T** block menu open with `.GetAwaiter().GetResult()`. Run daemon observation off-thread under
  a lifetime `CancellationTokenSource` with single in-flight gating and a monotonic generation
  counter, posting completions back via `PostMessage(WM_APP + ...)` so stale or post-disposal
  observations are discarded and a stalled daemon never freezes Shell callbacks. Separate desired
  icon visibility from confirmed `Shell_NotifyIcon` registration and retry failed add/recovery with
  bounded backoff independent of daemon state changes.
  (`src/Rodel.Inference.Tray/TrayApplication.cs`, `src/Rodel.Inference.Tray/Shell/NotifyIcon.cs`)
- **DON'T** read a version-4 callback the obvious way. The notification is the **low** word of
  `lParam` and the icon id is the **high** word of the same parameter, while `wParam` carries the
  screen point as two signed 16-bit halves. Reading the halves unsigned puts a menu anchored on a
  monitor left of the primary at roughly x = 65000, on no monitor at all, and a keyboard invocation
  arrives as `(-1, -1)`, which is a perfectly valid coordinate pair if it is not recognised for what
  it is. (`src/Rodel.Inference.Tray/Shell/TrayShell.cs`)
- **DO** call `SetForegroundWindow` on the owner before `TrackPopupMenuEx` and post it a message
  afterwards. Without the first the menu never dismisses when the user clicks elsewhere; without the
  second it stays on screen until the next message arrives. Both are KB135788, and a menu written
  without them "works" until somebody clicks off it.
  (`src/Rodel.Inference.Tray/Shell/PopupMenu.cs`)
- **DON'T** expect `TrackPopupMenuEx` to draw anything for a process that does not own the
  foreground. Posting a synthetic Shell callback from a script creates the menu window and returns
  immediately, which reads as "the menu did not open" — it is the same foreground restriction, and
  a real click grants the right. Verify the menu's *contents* through the pure builder instead, and
  leave the drawing to a real click.
- **DO** pick the icon image for `SM_CXSMICON` rather than assuming 16. It is 16 at 100 % scaling
  and 32 at 200 %, and handing the Shell a 16-pixel image on a 200 % display is the blurry tray icon
  everybody recognises — ollama [#16596](https://github.com/ollama/ollama/issues/16596).
  (`src/Rodel.Inference.Tray/Shell/IconDirectory.cs`)
- **DON'T** write icon bytes to a temporary file to call `LoadImage`. That is what ollama does
  (`app/wintray/tray.go`, `iconBytesToFilePath`) and it leaves a file per icon in the temp directory
  forever. `CreateIconFromResourceEx` takes the image directly — it wants **one image**, not a whole
  `.ico`, so the directory has to be parsed.
- **DON'T** design a tray icon whose state lives in a corner badge. At 16 px a badge is about five
  pixels across and the states are indistinguishable; the state has to change the whole glyph.
  Assert it: rasterise the states at 16x16, take the alpha channel alone, and require each pair to
  differ on at least 20 % of the 256 pixels. Colour is the second, redundant channel — a red/green
  distinction alone fails for about 8 % of men.
- **DON'T** let a running tray hold its own executable when publishing. `dotnet publish` fails with
  `MSB3027`/`MSB3021` naming the process, which reads like a build fault; stop the tray by PID
  first.

## A GUI-subsystem executable

- **DO** expect no console at all, not merely a hidden one. A `WinExe` starts with no standard
  handles, so `Console.Out` binds to a writer that discards everything and a diagnostic switch
  prints into nothing while looking like a hang. `AttachConsole(ATTACH_PARENT_PROCESS)` is only half
  the fix — the handles are still absent from the framework's point of view, so open `CONOUT$` and
  install it with `Console.SetOut`.
  (`src/Rodel.Inference.Tray/Shell/ConsoleAttachment.cs`)
- **DO** call `SetConsoleOutputCP` directly rather than assigning `Console.OutputEncoding` on that
  path. The framework decided at start-up that the process has no console, so its setter never
  reaches the call, and UTF-8 bytes are then read back as the system code page — every non-ASCII
  character arrives as a question mark. The redirected case is the other half: it needs
  `Console.OutputEncoding` set, because the default there is the system code page too.
- **DON'T** expect a shell to wait for a GUI-subsystem process. Neither `cmd.exe` nor PowerShell
  does, so its output arrives after the prompt returns and a captured run needs redirection. This is
  inherent, not a defect — it is also why the tray is a separate binary from the console-subsystem
  `rin.exe`.
- **DO** use a `static` `[UnmanagedCallersOnly]` method reached as a function pointer for a window
  procedure. NativeAOT cannot marshal a managed delegate to native code. It follows that the
  procedure holds no instance state — reach the instance through a static field — and that **no
  exception may escape it**, because one unwinding into Win32 terminates the process with no
  diagnostic at all.



## A second backend, and hardware nobody testing owns

- **DON'T** let a hardware-dependent decision live anywhere but a pure function of probe data. The
  machines the ONNX backend must be right on — Snapdragon X, Core Ultra, Ryzen AI — are not the
  machine it is developed on, so "which provider, does it fit, is it admitted" are functions of an
  `OnnxProbe` that can be captured once and pasted back as a fixture. A selector that read the
  machine directly would be reachable only on hardware the tests cannot assume, which is the same as
  being untested. (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/EpSelector.cs`)
- **DO** report an installed-but-undrivable neural processor as its own outcome, never as a fall
  back to the CPU. The per-vendor execution provider is a separate component delivered over Windows
  Update, and Foundry Local
  [#792](https://github.com/microsoft/Foundry-Local/issues/792) (9 reactions, open, a tracking
  issue) is what happens when that is papered over: the NPU variants are filtered out of the
  catalog, a run resolves to a CPU build, and in its own words it "appears to work". Same shape as
  the existing rule that a payload enumerating no devices is a rejected candidate rather than proof
  of a CPU-only machine.
- **DO** detect a neural processor through the `ComputeAccelerator` setup class
  (`{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}`, "Neural processors" in Device Manager), whose numbered
  subkeys carry `DriverDesc`, `ProviderName`, `DriverVersion`, `DriverDate` and `MatchingDeviceId`.
  **DON'T** reach for DXCore's `DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML`
  (`{b71b0d41-1088-422f-a27c-0250b7d3a988}`, verified in the local SDK header): it needs
  `dxcore.dll`, which is absent on some Windows SKUs and broke ONNX Runtime 1.22 outright
  (onnxruntime [#24771](https://github.com/microsoft/onnxruntime/issues/24771), 25 comments), and it
  does not report a driver version — the first thing #792's own reporting template asks for.
- **DON'T** treat the presence of the class key as presence of a device. Measured on a machine with
  no NPU: the class key exists and holds no numbered subkeys at all. The subkeys are the test.
- **DO** parse the vendor token as **text**, not as hexadecimal. A PCI device names its vendor with a
  hex identifier (`PCI\VEN_8086&DEV_7D1D`), but a block on a system-on-chip is enumerated by ACPI and
  names it symbolically: a Qualcomm Hexagon NPU on a Snapdragon X Elite is
  `ACPI\VEN_QCOM&DEV_0D0A`, installed by `qcnspmcdm8380.inf`. A reader accepting only hex digits
  stops at the `Q` and reports no vendor — for the one device this backend exists to reach. This
  repository shipped that bug behind a test that *invented* a numeric Qualcomm id, so the test was
  green and the hardware would have failed. **DON'T** write a fixture for hardware you have not
  seen without checking the real identifier.
- **DO** carry an explicit probe status rather than inferring one from an empty device list. "No
  payload installed", "the payload would not load" and "the runtime answered and offered nothing"
  all produce no devices, and only the last says anything about the hardware; collapsing them makes
  the tool accuse a vendor provider of being missing on a machine it never examined.
- **DO** record both the OS architecture and the process architecture. An x64 build on an ARM64
  Copilot+ PC runs under emulation and can load only the x64 runtime, so it can never reach an
  arm64 execution provider — and "no providers" would be the only other symptom. This is also the
  most likely way a borrowed machine is first tried.
- **DON'T** let anything but the document reach standard output in a machine-readable mode. The very
  first capture is taken on a machine with no payload installed, which is exactly the run that
  prints download progress — so the artifact the whole approach depends on is corrupted on the one
  occasion it matters most. Send progress to standard error and fold the failure into the capture.
- **DO** drain a child's standard output and standard error concurrently, with a timeout, and kill
  the tree on cancellation. Reading one to the end before starting the other deadlocks as soon as
  the child fills the pipe nobody is reading, and a provider that hangs during initialisation is
  documented (onnxruntime [#18353](https://github.com/microsoft/onnxruntime/issues/18353): QNN graph
  finalisation taking minutes and exhausting memory).
- **DO** report a non-zero exit code even when the child's output parsed. A worker that answered and
  then faulted on the way out has told the truth about the machine and also demonstrated the native
  fault this arrangement exists to catch; accepting it silently throws that away.
- **DON'T** keep a compatibility shim for a format nobody has released. Three public properties were
  added to read a payload record's older shape, defended in a commit message, and deleted an hour
  later on review: the cost is permanent public surface on a shared package, the benefit was
  avoiding one reinstall on one pre-release machine.
- **DON'T** give a resolver a default architecture argument. `Resolve(Architecture = X64)` silently
  answers for the wrong machine wherever a caller forgets to pass one — and the machine it answers
  for is the developer's.
- **DO** use the generic `JsonStringEnumConverter<TEnum>` when constructing a source-generated
  context over explicit options. The non-generic one is `IL3050` and the AOT gate rejects it at the
  point it is introduced, which is what that gate is for.
- **DO** validate a schema version if you write one. A field nobody checks is decoration, and the
  failure it would have prevented — an old capture read as a current one — produces a plausible
  answer from the wrong data.
- **DON'T** ask ONNX Runtime anything from a process that has to stay up. It is an in-process
  library with no out-of-process mode, and the faults are real: onnxruntime-genai
  [#1830](https://github.com/microsoft/onnxruntime-genai/issues/1830) is an
  `AccessViolationException` inside `OgaTokenizerEncode` terminating a .NET process after an hour of
  QNN inference, and onnxruntime
  [#25670](https://github.com/microsoft/onnxruntime/issues/25670) is a provider library faulting in
  a TLS callback during `LoadLibrary`, before any API call is made. An `AccessViolationException` is
  not catchable in .NET; the process simply ends.
- **DO** plan for unload to mean process exit here too. `Dispose()` on an ONNX GenAI client left
  0.8 GB of NPU memory behind, the second load took 6.6 GB against the first load's 3.3 GB, and the
  third threw — onnxruntime-genai
  [#1773](https://github.com/microsoft/onnxruntime-genai/issues/1773). The same family is open five
  times over ([#590](https://github.com/microsoft/onnxruntime-genai/issues/590) 6 reactions,
  [#526](https://github.com/microsoft/onnxruntime-genai/issues/526),
  [#1131](https://github.com/microsoft/onnxruntime-genai/issues/1131),
  [#446](https://github.com/microsoft/onnxruntime-genai/issues/446),
  [#1620](https://github.com/microsoft/onnxruntime-genai/issues/1620)). Exactly the conclusion the
  llama.cpp `--sleep-idle-seconds` measurement already forced.
- **DON'T** assume an NPU is yours to take. A Windows system process, `WorkloadsSessionHost`, claims
  the NPU after roughly five minutes idle and a load then fails with QNN error 5005 —
  onnxruntime-genai [#1806](https://github.com/microsoft/onnxruntime-genai/issues/1806). Nothing
  like it happens on a GPU.
- **DON'T** trust a per-provider steering option to be honoured. `backend_type` is silently ignored
  for QNN — onnxruntime-genai
  [#1963](https://github.com/microsoft/onnxruntime-genai/issues/1963) and
  [#1728](https://github.com/microsoft/onnxruntime-genai/issues/1728) — and Qualcomm's own runner
  clamps context to 4096 while ignoring `--nctx` entirely
  ([qualcomm/GenieX #1138](https://github.com/qualcomm/GenieX/issues/1138), and
  [#680](https://github.com/qualcomm/GenieX/issues/680)). Name the device explicitly and verify what
  actually answered.
- **DO** remember that `session.disable_cpu_ep_fallback` exists. Setting it to `"1"` makes ONNX
  Runtime return an error rather than assign graph nodes to the CPU EP
  (`onnxruntime/core/session/inference_session.cc`, around the
  `kOrtSessionOptionsDisableCPUEPFallback` check). Silent partial fallback is otherwise the norm and
  is only observable through a debug build — onnxruntime
  [#26932](https://github.com/microsoft/onnxruntime/issues/26932) asks for exactly that visibility,
  and [#18571](https://github.com/microsoft/onnxruntime/issues/18571) is a user who discovered every
  node had gone to the CPU by measuring latency.
- **DO** relaunch through the shared host when running framework-dependent. `Environment.ProcessPath`
  is `dotnet.exe` for every development and test run, so starting it with the worker's own arguments
  makes it look for a command called `--onnx-probe-worker`. Published as NativeAOT it is the
  application binary and the managed assembly must *not* be passed. Getting this wrong fails only
  outside the published layout, which is exactly where nobody looks — found by running the command,
  not by a test. (`src/Rodel.Inference.Server/Commands/ProbeCommand.cs`)
- **DON'T** reconstruct a rendered payload identifier by treating the whole string as one field.
  `OnnxPayloadId.Plain("win-x64")` renders `win-win-x64`, which is wrong in the one place a person
  reads it and nowhere the code notices. Also found by running the command.
- **DO** name a shared configurable location after what it holds, not after its first occupant. The
  runtimes path defaulted to `…\runtimes\llama`, so the second backend's payload would have landed
  inside the first backend's directory. It is now the root, with a directory per backend under it,
  and the default still resolves to the same place llama.cpp payloads have always been.
- **DON'T** assume the execution provider a neural processor needs has to be acquired. Measured on an
  AMD Ryzen AI 9 HX 370 (Windows 11 build 26310): Windows Update had **already installed** it, as
  Microsoft-signed MSIX packages declaring `PackageIntegrity Enforcement="on"` —
  `MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8`, `…WinML.NVIDIA.TRT-RTX.EP.1.8`,
  `WindowsWorkload.EP.AMD.VitisAI.1.8`, alongside `WindowsWorkload.WinMLShared.5.2` carrying ONNX
  Runtime and DirectML. Registering them turned one usable device into seven. A payload-download
  design answers a question the platform had already answered.
- **DON'T** enumerate `C:\Program Files\WindowsApps`. Measured: a directory listing is denied to an
  ordinary process with `UnauthorizedAccessException`, while a **known file inside a package opens
  without complaint** — so enumeration is not a slower way to the same answer, it is a way to none.
  Read the per-user package repository under
  `HKCU\Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages`,
  whose subkeys carry `PackageRootFolder`.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/WindowsMlCatalog.cs`)
- **DO** let the package's own manifest say what it publishes, rather than recognising vendor
  libraries by name. Measured across 443 installed packages: matching the
  `com.microsoft.windowsmlruntime.executionprovider` extension found exactly the three provider
  packages, while "a package containing an `onnxruntime.dll`" found thirty-six — Teams, Photos and
  eleven copies of the Windows App SDK among them. Match the extension element by **local name**: it
  lives in a versioned namespace (`uap17` today) that upstream increments, and binding to one would
  quietly stop finding providers on a newer Windows.
- **DO** match the vendor execution provider to the ONNX Runtime that ships with it. Measured with
  the same three packages: against the upstream 1.28.0 release only one of three registered and the
  process died with `STATUS_STACK_BUFFER_OVERRUN` at exit; against the Windows ML runtime 1.23.5 all
  three registered, both graphics processors appeared, and the process exited 0. The downloaded
  payload is the fallback, not the primary.
- **DO** add an execution provider's own directory to the loader search path before registering it.
  Its private dependencies sit beside it, and without this the NVIDIA provider fails naming
  `tensorrt_rtx_1_3.dll` — a file in the very folder being registered from.
- **DON'T** believe a `try`/`catch` protects a provider registration. Registering
  `onnxruntime_vitisai_ep.dll` terminates the process with `STATUS_STACK_BUFFER_OVERRUN`, which .NET
  cannot catch. Print a marker naming the provider to standard error and **flush it before** the
  attempt, so the parent can name the culprit, exclude it and run the child again — otherwise the
  machine that has a neural processor is exactly the machine that gets no capture at all.
- **DO** put `OnnxRuntimeException` in the catch filter, not only the `DllNotFoundException` family.
  It derives from `Exception` directly, so a filter listing loader exceptions lets it escape — and an
  unhandled exception and a native fault are indistinguishable from an exit code, which reported a
  provider that had politely said `Access is denied` as one that had killed the process.
- **DON'T** deduplicate providers by name. Three packages made five declarations of which three
  named `VitisAIExecutionProvider`; the runtime offered it once and reported the redundant
  registration as an ordinary error. Any rule for choosing between them would exist only to
  disambiguate what the runtime already decides.
- **DO** guard every collection on a serialized capture where it is **assigned**, not with a property
  initializer. `System.Text.Json` leaves an absent collection `null`, so the first field added after
  a capture was taken turned reading that capture into a `NullReferenceException` — in a format whose
  entire purpose is to be read by a later build.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/OnnxProbe.cs`)
- **DO** give the control plane a separate entry point that loads nothing. `OnnxProbeRunner.Run` was
  called on the parent's failure paths back when a null payload meant "load nothing"; the moment it
  could also find a runtime Windows delivered, those same call sites started loading ONNX Runtime
  into the process that supervises everything — and the daemon inherited the fatal registration
  above. A parameter that decides whether a red line is crossed is one mistaken call away from
  crossing it; two named methods are not.
- **DON'T** conclude a machine can run a model because a device was enumerated. Registering an
  execution provider and loading a model are different questions, and this repository answered only
  the first for a whole pull request. Measured when the second was finally asked:
  `amd/Qwen2.5-Coder-7B-Instruct_rai_1.8.0_npu_16K` declares **ONNX IR 13**, the runtime Windows ML
  delivers accepts at most **IR 11** and refuses it, and upstream 1.28.0 accepts 13 and loads it —
  9.7 s to load, ≈9.8 tok/s on the NPU. The runtime carrying the provider a model needs can be the
  one that will not load it.
- **DO** measure the IR ceiling rather than tabulating it against a runtime version. It is
  `ONNX_NAMESPACE::Version::IR_VERSION` compiled into the runtime
  (`onnxruntime/core/graph/model.cc`), and no C API reports it — `Graph_GetOnnxIRVersion` reports
  what a *model* declares, which is the other half of the comparison. Offer the runtime a minimal
  hand-built model at each version; it costs milliseconds and cannot go stale.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/OnnxIrCeiling.cs`)
- **DO** read a model's required IR version from the first two bytes of the file. `ir_version` is
  field 1 of `ModelProto` and every producer writes it first, so the answer needs neither a protobuf
  dependency nor a read of a multi-gigabyte artifact — and it turns "the model failed to load" into
  "this runtime accepts IR 11, the model declares IR 13" before a worker is started.
- **DON'T** assume a vendor-compiled model has a CPU fallback to silently drop to. The AMD NPU
  models name their provider in `genai_config.json`'s `provider_options`, so an unregistered provider
  fails the load outright with `Error 126`. That is the good outcome, and it means the
  silently-slower failure mode applies to models that ship several variants, not to these.
- **DON'T** filter installed packages by name prefix when looking for execution providers. Intel is
  delivered through **two** families — `MicrosoftCorporationII.WinML.Intel.OpenVINO.EP.1.8` from the
  catalog and `WindowsWorkload.EP.Intel.OpenVINO.1.8` provisioned by the hardware vendor — so a scan
  filtering on the `MicrosoftCorporationII.WinML.` prefix finds Intel's neural processor on some
  machines and not others. Scanning every package and letting each manifest declare itself costs
  360–500 ms on a machine with 443 packages and has no such hole; the AMD machine already proves it,
  because `WindowsWorkload.EP.AMD.VitisAI.1.8` is that same OEM channel.
- **DO** expect the manifest scan to be blind to an execution provider that was never installed.
  Windows ML's `ExecutionProviderCatalog` enumerates providers whose hardware is present but whose
  package has not arrived, and `EnsureReadyAsync` can fetch one; reading the package repository
  cannot. That is likely the normal state of a new Qualcomm or Intel machine. **DON'T** assume
  fetching it would be reliable either — WindowsAppSDK
  [#6072](https://github.com/microsoft/WindowsAppSDK/issues/6072) is
  `EnsureAndRegisterCertifiedAsync` returning `NotPresent` on hardware it recognises, and Qualcomm
  needs a Hexagon driver Windows Update does not deliver at all (Foundry Local
  [#67](https://github.com/microsoft/Foundry-Local/issues/67)).
- **DON'T** expect one ONNX model to run on more than one vendor's neural processor. AMD ships
  pre-compiled `dd_metastate_*` state keyed `"RyzenAI"`, Qualcomm an EPContext model plus a context
  binary compiled for a specific Snapdragon SKU keyed `"QNN"`, Intel an ordinary `model.onnx` keyed
  `"OpenVINO"` needing `device_type: "NPU"`. Only the Intel artifact also runs on that vendor's CPU
  and GPU. "Which variant does this machine need" is a real question the model layer must answer.
- **DO** treat the ONNX IR ceiling as a published chain rather than a mystery: ORT 1.23 pins ONNX
  1.18.0 (IR 11), ORT 1.24 pins ONNX 1.20.1 (IR 13), ORT 1.28 pins ONNX 1.22.0 (IR 13) — verified in
  `cmake/deps.txt` per release branch and `onnx/onnx.proto` per tag, and matching the measurement
  exactly. Windows ML 1.8.x carries ORT 1.23.x and Windows ML 2.x carries ORT 1.24.x, so the same
  machine's ceiling moves with the Windows ML generation installed on it.
- **DON'T** replace the measurement with that table. A version-to-ceiling table is a second source of
  truth upstream can invalidate silently, and the measurement costs milliseconds.
- **DO** expect an execution provider built against an older ONNX Runtime to work with a newer core.
  Measured: EP DLLs from the ORT 1.23.x-era Windows ML packages registered against upstream 1.28.0
  and drove the neural processor. ORT's plugin API is a versioned stable ABI, and these EPs execute
  pre-compiled context binaries rather than calling new graph-compilation entry points.
- **DON'T** derive an extracted payload's root directory from the release asset's name. Measured on
  `microsoft/onnxruntime-genai` v0.14.0: `onnxruntime-genai-0.14.0-win-x64-winml.zip` extracts to a
  directory named `onnxruntime-genai-0.14.0-win-x64-**cuda**` and carries `onnxruntime-genai-cuda.dll`.
  An extractor that composed the directory from the asset would install the CUDA build believing it
  had installed the Windows ML one — and nothing downstream would say otherwise. Read the entry names.
- **DON'T** conclude a binding is NativeAOT-hostile because its interop is `[DllImport]` rather than
  `[LibraryImport]`. Measured on `Microsoft.ML.OnnxRuntimeGenAI.Managed` 0.14.1 with `OgaHandle`,
  `Config`, `Model`, `Tokenizer`, `TokenizerStream`, `GeneratorParams`, `Generator` and `Sequences`
  all reachable: **zero IL warnings**, a 0.96 MB binary that runs. NativeAOT supports `[DllImport]`;
  `[LibraryImport]` is the trimming-friendly source generator, not the requirement. Believing
  otherwise would have bought a second executable to host a worker that `rin.exe` can host itself.
  Same family as the `Microsoft.Extensions.Logging.EventLog` entry above.

## A named configuration

- **DON'T** answer a request with the OpenAI error envelope from a helper shared by every route.
  The five inference handlers looked identical, and the Anthropic one calls `WriteMessagesErrorAsync`
  because its SDKs branch on the outer `{"type":"error"}` wrapper — a shared resolver that assumed
  `WriteErrorAsync` would have broken exactly one protocol, silently, in the one place this file
  already records a rule for. Pass the writer in.
  (`src/Rodel.Inference.Server/Protocols/ControlPlane.Inference.cs`)
- **DO** treat a front matter line with no colon at all as an unclosed front matter block, not as a
  malformed setting. A real typo still carries its colon (`temperture: 0.2`), so a colon-free line
  is the body — and reporting "not a 'key: value' setting" points at the author's prose and complains
  about the wrong thing. Found by a test that asserted the other message.
- **DON'T** use `ConsoleReporter.Note` to print a prompt. It re-flows a sentence to the console
  width, which is right for advice and wrong for text whose line breaks carry meaning: it turned a
  bullet list into `- One finding per` / `line, prefixed with` and broke fenced blocks apart. The
  command exists to show what the model will be sent, so re-wrapping defeats its only purpose. Print
  the author's own lines, and use `Blank()` for an empty one so no line ends in an indent.
- **DO** verify a prompt-merging rule by **prompt token count**, not by reading the answer. A 0.6B
  model ignored "Always answer in French" whether or not the merge worked, so the answer proves
  nothing. Measured against a real daemon: a caller's system message costs 10 tokens as its own
  message and **6** when folded into an existing one — replacement would have lowered the total and a
  second system message would have added 10. Model-independent, and it took one command.
- **DON'T** adopt a template engine's syntax without the engine. `{{role "user"}}` was considered as
  a collision-proof separator and rejected: it does not remove the collision (a prompt about
  templating contains `{{`), and it advertises `{{name}}` substitution the code does not do —
  the `MarkdownParseOptions.Emoji` mistake this file already records, in a new place.
- **DO** let a fenced code block stay opaque when scanning a document for structure. The realistic
  way somebody writes a separator into a prompt is by showing what the format looks like, which puts
  it in a fence — so tracking fence state removes the case that actually happens. A regex over lines
  gets this wrong; a scanner that carries the state does not, and it needs no Markdown parser.
  (`src/Rodel.Inference.Core/Profiles/ProfileDocument.cs`)
- **DO** check `IsPackable` before referencing one project from another. `Rodel.Inference.Markdown`
  is vendored for the Server and is not packable; referencing it from `Core`, which is, would ship a
  NuGet package whose consumers fault at run time on a missing assembly.
- **DON'T** add a revision comparison to detect an edited configuration when the scheduler already
  compares load options field by field. An edited profile fails the reuse predicate on its own, so the
  comparison would restate a decision already made — and it would be a second answer to it.
- **DO** render whether an option is required when pinning a command surface. `--model` on
  `rin profile new` is this CLI's first required option, and the pin could not tell required from
  optional — making one required breaks every script that omitted it, and the test would have passed.
  (`tests/Rodel.Inference.Tests/CommandSurfaceTests.cs`)

## Multimodal input

- **DO** read a model's modalities from the **projector**, never from the weights. Measured by
  dumping both GGUF headers of `ggml-org/SmolVLM-256M-Instruct-GGUF`: the weights carry no vision
  key at all, while the projector carries `clip.has_vision_encoder`, `clip.vision.block_count` and
  `clip.projector_type`. This repository derived `ModelCapabilities.Vision` from
  `<arch>.vision.block_count` on the weights, so the flag could not be raised for any real
  multimodal model and `rin fit` reported a vision model as `chat, completion, structuredoutput`.
  llama.cpp's own rule is `server_model_meta::update_caps`: no `mmproj` means `{false, false}`,
  otherwise `mtmd_get_cap_from_file` reads exactly those two keys.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgufProjector.cs`)
- **DO** read `clip.has_audio_encoder` as a **boolean**, not as a presence test. A vision-only
  projector declares it as `false` rather than omitting it, so presence would report it as able to
  hear.
- **DO** check that an optional parameter is actually supplied by its only caller.
  `LlamaServerArguments.Build` took `string? projectorPath = null` and **no call site ever passed
  one**, so `--mmproj` never reached a worker while every part around it looked complete — the
  projector was downloaded, stored in the manifest, resolved to a path, and then destructured into
  a variable `RunCommand` never used. A defaulted parameter cannot be seen to be missing; grep for
  the call, not for the signature.
- **DON'T** forward a caller's image URL to `llama-server`. It downloads `http(s)://` with
  `common_remote_get_content` and reads `file://` when `--media-path` is set, and **there is no
  switch to turn either off**, so passing one through makes this machine issue a request the caller
  chose the destination of. vLLM shipped that as
  [GHSA-3f6c-7fw2-ppm4](https://github.com/vllm-project/vllm/security/advisories/GHSA-3f6c-7fw2-ppm4)
  and fixed it with a domain allow-list, llama-cpp-python's `_load_image` still calls
  `urllib.request.urlopen` on the raw string, and LMDeploy carries CVE-2026-63764. Accept `data:`
  only. (`src/Rodel.Inference.Server/Protocols/MediaContent.cs`)
- **DO** refuse media a model cannot accept **before** launching a worker, and distinguish "no
  projector" from "a projector with the wrong encoder". Upstream answers both with HTTP **500**
  `server_error` and the same sentence, because `mtmd_init_from_file` returns null either way and
  the real cause ("mismatch between text model and mmproj") appears only in the worker's log — so a
  client is told its own request was the server's fault, after paying for a load.
- **DO** keep a text-only message's `content` a JSON **string**, and use an array only when the
  message carries media. `llama-server` accepts both, and emitting an array unconditionally changes
  the bytes of every request the project already sends. Preserve the caller's order rather than
  grouping by kind: where an image sits relative to the words around it is part of the question.
- **DO** charge the projector's bytes to the memory estimate the moment you start loading it.
  Enabling `--mmproj` puts a file on the device the estimator was never told about, so fixing the
  delivery without this swaps a silent drop for a silent under-prediction. Measured: SmolVLM-256M
  goes from 167 MB to 266 MB.
- **DO** raise `Kestrel.Limits.MaxRequestBodySize`. The default is 30,000,000 bytes, base64 costs a
  third on top of the file, and a multi-turn conversation replays every earlier image on every
  request — so the limit arrives far sooner than its size suggests and the failure is a bare 413
  that names nothing.
- **DON'T** read only the last message when looking for images. A client replays the whole
  conversation, and Anthropic documents that a follow-up may refer to a picture from an earlier
  turn without resending it.
- **DO** accept and ignore `detail`, including a value you do not recognise. llama.cpp has no
  equivalent, and OpenAI has already extended the field once — `original` was added after `auto`,
  `low` and `high`.
- **DO** split a data URI on the **first** comma and require the header to end with `;base64`, then
  decode with whitespace trimmed. Rejecting the standard `data:image/png;base64,` prefix outright is
  LM Studio [#1752](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1752) and
  [#1027](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1027), and a client that
  line-wrapped its payload has sent nothing wrong.
- **DON'T** let a test invent the metadata it asserts against. The test covering the capability rule
  built a synthetic model file carrying `gemma3.vision.block_count` — a key no published model
  writes there — so it stayed green for as long as the rule was wrong. This is the second instance
  in this repository, after the invented numeric Qualcomm vendor identifier; both times the fixture
  tested the fixture. Take the shape from a real artifact.

## Proxies, mirrors and restricted networks
- **DON'T** add a proxy setting **for traffic that leaves this machine**. Measured on Windows: a
  plain `HttpClient` already follows the system proxy including PAC, honours `HTTPS_PROXY` **and**
  `https_proxy`, and applies `NO_PROXY` — `DefaultProxy` switches from `HttpWindowsProxy` to
  `HttpEnvironmentProxy` on its own. A setting of ours would duplicate the framework and give one
  question two answers, and somebody who set the standard variable would have to discover that ours
  overrode it.
- **DO** report which proxy is in effect. Configuration was never the gap; *diagnosis* was. A
  download failing behind a corporate proxy otherwise leaves nothing on screen saying whether a
  proxy was even involved. (`src/Rodel.Inference.Core/Sources/RegistryEndpoints.cs`)
- **DO** build every client that talks to loopback with `UseProxy = false`. **.NET does not exempt
  loopback.** `HttpEnvironmentProxy.IsMatchInBypassList` consults `NO_PROXY` and nothing else, so
  with `HTTP_PROXY` or `ALL_PROXY` set, `127.0.0.1` measures as `bypassed=False` and every
  daemon→worker, CLI→daemon and tray→daemon call goes to a corporate proxy. Measured against a real
  daemon with the proxy pointed at a dead port: a plain `HttpClient` **failed** to reach it, the
  same request with `UseProxy = false` returned **200**. That is not degraded inference, it is no
  inference, presenting as a network fault somewhere else. ollama answers the same trap with
  `Proxy: nil`. Use `LoopbackHttp`, and decide from the **address** so a stated remote endpoint
  keeps its proxy. (`src/Rodel.Inference.Core/Daemon/LoopbackHttp.cs`)
- **DON'T** probe a proxy with a variable whose scheme does not match the URL's. Setting
  `https_proxy` and asking about an `http://127.0.0.1` URL reports `bypassed=True` — that measures
  the scheme mismatch, not a loopback exemption, and this repository shipped a wrong ADR row and a
  wrong documentation table on the strength of it. Match the scheme, or set `ALL_PROXY`.
- **DON'T** answer this with "add `127.0.0.1` to `NO_PROXY`". It is correct and unfollowable: the
  symptom gives the user no reason to suspect a proxy is involved at all.
- **DO** name a setting after the variable users already have set. A mirror endpoint is
  `HF_ENDPOINT` because that is what `huggingface_hub` reads — inventing
  `RODEL_INFERENCE_HUGGINGFACE_ENDPOINT` would be a second name for a thing with a standard one,
  and it would have to be discovered before it could be used.
- **DO** put a registry endpoint in the configuration file as well as the environment. A service
  runs as `LocalService` and never sees a shell variable, so a variable-only setting is invisible to
  exactly the installation that most needs it — the same reason storage paths have a file tier.
- **DO** measure registry latency against the endpoint actually in effect. A probe that always hits
  the public hub reports a healthy number for a machine whose configured mirror is unreachable.
- **DON'T** name a Core type `ResolvedEndpoint`. `Rodel.Inference.ResolvedEndpoint` already exists in
  the facade package, and a file that sees both namespaces fails with a conversion error pointing at
  the argument rather than at the collision.

## Backend payload integrity

- **DO** verify a downloaded backend archive against the digest the **release API** published, not
  against anything shipped beside the archive. Upstream publishes no `SHA256SUMS`, no signature, and
  the Windows binaries are unsigned (measured: `Get-AuthenticodeSignature` on the installed
  `llama-server.exe` reports `NotSigned`) — but GitHub's per-asset `digest` field is populated, and
  it arrives from `api.github.com` while the archive arrives from the release CDN. A checksum file
  uploaded to the same release would be same-channel and worth little; whoever could replace the
  archive could replace the sums beside it.
  (`src/Rodel.Inference.Payloads/PayloadVerification.cs`)
- **DO** hash the archive **while writing it**, never by reading the file again afterwards. A CUDA
  payload is well over a hundred megabytes, and a second full pass reports one hundred per cent and
  then appears to hang — the shape of ollama
  [#1736](https://github.com/ollama/ollama/issues/1736), 83 reactions on a download that "slows to a
  crawl at 99%".
- **DO** check the transferred byte count against the declared size **before** comparing digests, and
  report the two as different findings. Their remedies are opposite: a short transfer is a dropped
  connection and retrying fixes it, while a length-correct mismatch is content that was rewritten and
  retrying over the same route will not. ollama's entire message for both is `digest mismatch, file
  must be downloaded again` ([#941](https://github.com/ollama/ollama/issues/941), 46 reactions, still
  open), which tells somebody behind a rewriting proxy to do the one thing that cannot help.
- **DON'T** leave a rejected archive on disk. It becomes a cache of bad bytes, and the next run has
  no way to know it was refused. Verify before extracting, so a refusal cannot touch a payload that
  is already installed and working.
- **DO** blame anti-virus, not corruption, when extraction succeeds and the server executable is
  absent. The archive has already been verified at that point, so "corrupt" is known to be false;
  the upstream binaries are unsigned and security products act on them constantly — llama.cpp
  [#15874](https://github.com/ggml-org/llama.cpp/issues/15874) is Defender blocking the release zip
  outright, and ollama [#2519](https://github.com/ollama/ollama/issues/2519),
  [#2648](https://github.com/ollama/ollama/issues/2648) and
  [#3745](https://github.com/ollama/ollama/issues/3745) are the same family against the worker.
- **DO** retry the rename that publishes an extracted payload. A scanner does not have to quarantine
  anything to break an install: extraction writes several dozen unsigned executables at once, the
  scanner opens all of them, and Windows refuses to rename a directory whose contents are held open.
  Measured installing `b10184-win-cuda-13.3-x64`: all 52 files present and correct including
  `llama-server.exe`, and `Directory.Move` failed anyway; the same install succeeded minutes later
  with nothing changed but time.
  (`src/Rodel.Inference.Payloads/PayloadStaging.cs`)
- **DO** read *which* path an access denial names. This one names the **staging** directory — the
  move's source, not its destination — which reads like a permission problem with the wrong
  directory and sends you to check an ACL that is already correct.
- **DO** discard the staging directory when publishing finally fails, and retry the delete that
  prepares it. Otherwise the failure is sticky: the fully extracted `.partial` is left behind, and
  the next run's first act is the delete that the same scan is still blocking.
- **DON'T** retry without a bound. A directory that is genuinely unwritable has to be reported
  before somebody concludes the command has hung; 30 seconds outlasts a scan of the largest payload
  (the AMD build is over 300 MB) and no more.
- **DO** record what a payload was verified against and report it. A check that leaves no trace
  cannot be observed, and one that cannot be observed can stop happening silently — Foundry Local
  [#906](https://github.com/microsoft/Foundry-Local/issues/906) is a cache with wrong bytes reporting
  healthy at every step and failing only at load. Read the record back rather than re-hashing:
  hashing on every `doctor` run costs hundreds of megabytes of reading to restate a decision already
  made.
- **DON'T** widen a digest rule for the network because a file name needed it. The model store
  accepts `sha256-…` with a hyphen because a colon is not a legal Windows path character; that
  concession belongs to file names, and a value arriving from a remote API gets exactly
  `sha256:` plus 64 hex characters or is refused.

- **DON'T** treat "the newest upstream build" as a build that necessarily has binaries. Measured on
  the live feed: release `b10156` was tagged with **zero assets** — upstream tags when the commit
  lands and uploads afterwards. Before the fallback existed, that window made a machine with two
  complete, verified payloads on disk unable to load any model at all, reporting only
  `'…' failed to start.` Fall back to the newest installed build and say which and why.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppRuntime.cs`)
- **DO** move to the next candidate when one cannot be *fetched*, not only when it installs and then
  enumerates no devices. The loop already had the second behaviour; an install failure aborted the
  whole search, so a missing CUDA asset was never allowed to become a Vulkan or CPU run.

## Choosing which backend build runs

- **DON'T** answer "which CUDA archive does this machine need" by reading the driver version. ADR
  0016 D4 already rejected the hand-maintained table it requires, and the table would answer
  **wrongly** for the case that matters: a GTX 1060 / 1070 Ti behind driver 582.66 is fully capable
  of CUDA 13, so a driver check picks `cuda-13.3` — and upstream's prebuilt carries no `sm_61`
  kernels, so the card runs JIT-compiled PTX at 34 → 5 tokens per second
  ([ollama#16415](https://github.com/ollama/ollama/issues/16415),
  [llama.cpp#25909](https://github.com/ggml-org/llama.cpp/issues/25909)). The driver is new and the
  GPU is old. Offer **both** archives as candidates and let the existing behavioural fallback find
  the working one, and let a person state the rest.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppPayloadResolver.cs`)
- **DO** treat a build pin and a variant as separate settings. They are stated together and expire
  apart: a build pin is released when an upstream regression is fixed, while "this machine needs the
  older CUDA archive" holds for every build after it. Spelling them as one token
  (`b10182-win-cuda-12.4-x64`) reads naturally and freezes the build in order to state the variant.
- **DO** publish the list of valid values for any setting that takes an upstream token. ollama's
  `OLLAMA_LLM_LIBRARY` has the same shape and no listing, which is
  [ollama#3891](https://github.com/ollama/ollama/issues/3891) — somebody who wanted to force a
  backend and could not discover the strings it accepts. LM Studio
  [#2089](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089) is the same request.
- **DON'T** compile in that list. Measured: at b10182 the OpenVINO archive is `openvino-2026.2.1`,
  a token carrying a vendor version that moves, so a fixed set would start refusing archives that
  exist. Validate the shape, read the values from the release, and let a token naming nothing fail
  loudly at the fetch.
- **DO** parse a release asset name from both ends. The backend segment is the part that carries
  hyphens and dots — `cuda-13.3`, `hip-radeon`, `opencl-adreno`, `openvino-2026.2.1` — so it cannot
  be found by counting separators from the left. Take the OS after the fixed prefix, the
  architecture from the end, and the backend from what is left.
- **DON'T** read `cudart-llama-bin-…` as a payload. It redistributes the CUDA runtime rather than a
  server, and offering it would be a 372 MB download that cannot run a model.
- **DO** fetch when a backend setting is saved, not at the next model load. A build that published
  no matching asset, a variant that does not exist and a machine that cannot reach the feed are all
  failures of the choice, and deferring them presents as a model failing to run later. Measured
  here: the first `--variant cpu` failed with `Access to the path '…-win-cpu-x64.partial' is denied`
  — anti-virus holding the staging directory — and the second succeeded.
- **DON'T** mark the CPU archive as "detected" in a variant listing. It is always a candidate,
  being the terminal fallback, so a tick beside it is one no probe put there and a reader can no
  longer tell which ticks are hardware findings. It reads "always works".
- **DO** name a pinned variant wherever a pinned build is named. `rin backend ls` reported "the
  newest installed build" while `config.json` held a variant — true about half the selection and
  silent about the half somebody chose deliberately. Found by running the command.

## An interactive chooser

- **DO** distinguish an automatic path from a management command before applying the no-prompting
  rule. ADR 0014 refuses to prompt when resolving a model name and ADR 0010 refuses to ask which
  worker to use, and both are right because those paths may be scripted or reached from the SDK,
  which can never answer. `rin backend use` is invoked by a person on purpose, which is the category
  where `gh`, `rustup` and `npm init` all prompt.
- **DO** give every prompt a flag that does the same thing, and make the non-interactive path the
  **refusal**, not the question. podman's failure was not that it prompted but that prompting was
  the only route, which broke in tmux and VS Code
  ([#16629](https://github.com/containers/podman/issues/16629)), in a non-interactive shell
  ([#11489](https://github.com/containers/podman/issues/11489)) and for API clients
  ([#12320](https://github.com/containers/podman/issues/12320)).
- **DO** gate on both streams, as `gh`'s `CanPrompt` does — `!IsInputRedirected &&
  !IsOutputRedirected && Profile.Capabilities.Interactive`. Output being a terminal is not enough,
  because the answer arrives on input.
- **DON'T** assume `Spectre.Console` is unavailable because `Spectre.Console.Cli` is banned. They
  are different packages: the command framework declares `IsAotCompatible=false`, while
  `SelectionPrompt` and `Confirm` measured **zero IL warnings** in a 4.04 MB NativeAOT probe.
- **DO** know what a prompt does on a terminal that cannot show one before relying on the gate.
  Measured: `SelectionPrompt` **throws** `NotSupportedException: Cannot show selection prompt since
  the current terminal isn't interactive` rather than hanging — better than podman, and still an
  unhandled exception with exit code `0xC0000409` if it is ever reached.
- **DO** assert what a picker would *say* rather than trying to drive it. The prompt needs a real
  terminal, so the label builder is what a test can reach; the drawing needs a person.

- **DON'T** ask upstream "what is the newest build?" on the load path. It makes the same machine run
  different code on different days, and couples running a model to reaching a network service — the
  coupling ollama [#8873](https://github.com/ollama/ollama/issues/8873) is (78 reactions, 191
  comments), where a registry incident stopped people running models **already on their disks**. It
  is also wrong in practice: measured, upstream `b10180` published only `win-cpu-x64` and
  `win-cpu-arm64` among sixteen assets, so the candidate walk fell past CUDA and Vulkan onto the CPU
  payload and ran an RTX 4090 in system memory while a complete, verified `b10176` CUDA payload sat
  on disk. Prefer what is **installed**; reach the feed only when nothing is.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppRuntime.cs`)
- **DO** notice that a fallback loop's *last* candidate is accepted unconditionally. The CPU payload
  is last precisely because it always works, so a build that publishes no accelerated asset makes
  every earlier candidate `continue` and the CPU one succeed — and no fallback warning fires,
  because nothing fell through. Forensics beat inspection here: the plan printed `28/28 layers on
  device` while `/ps` reported `device_memory_bytes: {}` and the worker's path ended in
  `b10180-win-cpu-x64`.
- **DON'T** write a lock file to record "the build first used". It adds a fourth state that behaves
  identically to "use what is installed", needs a write on the load path a `LocalService` should not
  perform, and needs a rule for what happens when the locked build is deleted. **The directory
  listing is the lock.**
- **DO** use a stated build verbatim, and fail loudly when it cannot be obtained. ollama's
  `OLLAMA_LLM_LIBRARY` is the counter-example in code: `discover/runner.go:100` skips every
  directory whose name does not match, behind a `slog.Debug` invisible at the default level, so a
  value naming nothing produces a silent CPU run. Its valid values are undiscoverable too —
  [#3891](https://github.com/ollama/ollama/issues/3891) — and its own documentation calls the
  feature "Experimental".
- **DO** keep the fallback for an **unstated** build while refusing it for a stated one. They look
  contradictory and are not: a release tagged before its binaries upload must not stop all inference
  (ADR 0012's update), but somebody who named a build did not ask for a substitute.
- **DO** separate "the directory does not exist" from "it holds no server" from "it will not run".
  Three remedies, so three messages; one "failed to start" is the defect this file already records
  against the server's error writer.
- **DON'T** read a build number out of a directory name a user chose. `llama-server --version` exits
  0 in ~88 ms and prints `version: 10176 (f5b9bd39b)` — note **no `b` prefix**, while release tags
  carry one. Reading it means a rebuilt directory reports its new number with nothing to re-save,
  and it validates at **write time**, where the user can still fix it. A custom build that is
  silently ignored is LM Studio's drop-in backend behaviour, and it presents as the default backend
  running with nothing said.
- **DON'T** derive "this build has no accelerator support" from a payload identifier that has no
  backend token. Measured on real hardware: pointing `--path` at a directory holding the CUDA
  payload made `doctor` print *this build has no accelerator support* two lines above a device probe
  listing the RTX 4090, because `LocalBackendBuild.LocalId` carries an empty backend segment and
  `IsAccelerated` is false for it. **An asset name is a claim; the absence of one is not the
  opposite claim** — asserting it is Foundry Local
  [#792](https://github.com/microsoft/Foundry-Local/issues/792) reproduced from the other direction.
  Restrict the warning to payloads chosen by asset name and let the device probe answer for the rest.
- **DON'T** keep offering "usually a driver older than the backend's CUDA version" once a CPU build
  can be selected. A CPU payload enumerates nothing because that is what it is, and that explanation
  sends somebody to update a driver that is fine. **DON'T** promise "the next candidate is tried on
  the next run" either when something was pinned — a pinned build is used verbatim, so no other
  candidate is ever tried.
- **DO** say out loud that an accelerator was detected and is about to go unused. ollama says it
  nowhere: [#14258](https://github.com/ollama/ollama/issues/14258) documents three separate silent
  code paths, and [#15918](https://github.com/ollama/ollama/issues/15918) is an entire model on the
  CPU at 766% and 101 °C with the only evidence behind a debug flag. It costs an order of magnitude
  and is otherwise indistinguishable from the machine being slow.
- **DON'T** prune old builds automatically, and **DON'T** add a "keep the last N" setting. The
  reason several coexist is that upstream regressions are survived by going back to one — ollama
  [#13529](https://github.com/ollama/ollama/issues/13529) (a vendor sync renamed a tensor and models
  stopped loading), [#11299](https://github.com/ollama/ollama/issues/11299),
  [#16415](https://github.com/ollama/ollama/issues/16415) (34 → 5 tokens per second on a raised
  driver floor), [#16698](https://github.com/ollama/ollama/issues/16698), and LM Studio
  [#351](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/351) (a ROCm upgrade that
  silently corrupted output). An automatic pruner deletes exactly what the arrangement is for.
- **DO** print each installed build's size. LM Studio
  [#2089](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089) is open with no response
  and its literal request is an inventory; measured here, one CUDA payload is 177.6 MB and three
  builds reached 267 MB with nothing having asked for them.
- **DO** refuse to remove the build that is pinned. Derived, not invented: removing it leaves a
  configuration naming something absent, which is every "the selected runtime is missing" report
  upstream — LM Studio [#294](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/294),
  [#317](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/317), Jan
  [#5704](https://github.com/janhq/jan/issues/5704).
- **DO** resolve the backend through one function for both `doctor` and a load. They used to differ —
  the probe accepted any installed build while the load demanded the newest — and the result was one
  command printing `not installed yet; it is fetched on first run` two lines above device data that
  could only have come from the payload it had just called absent.
- **DON'T** let a probe report "no devices" because the *pinned* build has not been downloaded yet.
  Measured: pinning `b10181` before fetching it made a run print `Cuda, Vulkan detected but unusable
  by this backend` and `0/28 layers fit on device`, then load all 28 layers onto the card seconds
  later — `b10181` publishes a full Windows asset set and was simply not on disk. **"Does this
  machine have a device" is a question about the hardware**, so any installed payload answers it;
  what *runs* stays pinned. This was introduced while fixing the plan-versus-worker disagreement
  above, which is how easy it is to recreate.
- **DO** catch the start failure when probing a payload's executable. `Process.Start` throws
  `Win32Exception` for a file that is not a valid application, and an unstartable payload has to be
  a rejected candidate rather than an exception out of the whole probe. This is a real state: the
  upstream binaries are unsigned and security products truncate or quarantine them (ADR 0012 D5,
  llama.cpp [#15874](https://github.com/ggml-org/llama.cpp/issues/15874)).
- **DO** grep the **call sites** of an options property before believing it works.
  `LlamaCppRuntimeOptions.Build` existed, was documented, and was set by **none** of its six
  construction sites. Same family as the `--mmproj` entry above: a property nothing assigns cannot
  be seen to be missing.
- **DO** ask whether a progress type can actually drive a display before plumbing it. The payload
  fetcher took an `IProgress<long>` — a running byte count with no total and no file name — and
  **every** production call site passed `null`, so a 17 to 308 MB backend download printed nothing
  at all. The parameter was not forgotten; it was unusable, because a bar needs a name and a total
  and it carried neither. It now reports `PayloadProgress(Asset, BytesCompleted, TotalBytes)`.
  (`src/Rodel.Inference.Payloads/PayloadProgress.cs`)
- **DON'T** put a display concern on a contract the scheduler is written against.
  `IInferenceRuntime.StartWorkerAsync` is the stable ABI, so the sink lives on
  `LlamaCppRuntimeOptions` beside `Build` and `Variant` — a property of how the instance was
  constructed. A foreground command attaches a console; the daemon attaches nothing, because a
  service has nobody to draw a bar for.
- **DON'T** use `Progress<T>` for a console progress bar. It marshals its callback to a captured
  synchronization context or the thread pool, which is right for a UI thread and wrong here: the
  writes interleave with everything else the reporter emits and can arrive after the transfer has
  finished. Implement `IProgress<T>` synchronously.
- **DO** report progress once before the first block is read. Otherwise nothing appears until the
  first megabyte lands, which on a slow link is several seconds of a command that looks hung.
- **DO** draw the bar from the size the release API declared, not from the response's. That is the
  value verification compares against, so a bar drawn from it cannot reach 100% on a transfer that
  is about to be rejected as short.
- **DON'T** let a published index recommend a backend build. ADR 0002 D3 said it would and nothing
  ever implemented it; it is withdrawn rather than built. The index is a discovery layer, and the
  rule that a name you do not control must not decide what gets **run** applies with more force to a
  number that decides which binary **executes**.

## Model discovery and the index

- **DON'T** let a name you do not control decide what gets run. A short name here is one crawl's
  conclusion about third-party repositories, and it moves with download rankings **and with the
  crawl's own settings**: measured at `--top 12`, `qwen3.6-27b` reached
  `unsloth/Qwen3.6-27B-MTP-GGUF` rather than the plain repository, changing nothing but how deep the
  crawl went. Pinning HF commits and blob digests underneath (ADR 0001 D7) while the top-level name
  drifts is a guarantee that stops exactly where the user can see it. RamaLama is the same position
  — no hosting, pulls from Hugging Face and ModelScope — and its `shortnames.conf` header calls the
  TheBloke repositories "legacy and may be outdated" while `codellama` and `llama2` still point at
  them. Resolve qualified references only, and make a short name a discovery aid that prints what it
  names. (`src/Rodel.Inference.Core/Sources/ModelResolver.cs`)
- **DO** print the alternatives and refuse; **DON'T** prompt for a choice. winget's is the shape to
  copy — the matching rows, `Please refine the input.`, and a non-zero exit, pinned by its own
  end-to-end test asserting `ERROR_MULTIPLE_APPLICATIONS_FOUND`. Podman's `enforcing` mode prompts
  through `promptui.Select` instead, and the prompt is where its failures are:
  [#16629](https://github.com/containers/podman/issues/16629) inside tmux and the VS Code terminal
  where `IsTerminal()` reports false,
  [#11489](https://github.com/containers/podman/issues/11489) in a non-interactive VM shell, and
  [#12320](https://github.com/containers/podman/issues/12320) for Docker-compatible API clients. One
  resolution serves an interactive `rin run`, a scriptable `rin pull` and the SDK, which can never
  prompt. (`src/Rodel.Inference.Server/Commands/ShortNameRefusal.cs`)
- **DO** name the near misses when a name is unknown. RamaLama shipped the hard error without them
  and had to add `ramalama info` afterwards ([#1263](https://github.com/containers/ramalama/issues/1263)),
  because users had no way to discover which names were valid.
- **DO** make every recommendation a command that can be run as written. `rin search` and
  `rin doctor` printed the alias alone, which was the executable form right up until it was not —
  so the moment short names stopped running, both commands were advertising something that fails.
  A recommendation the reader cannot act on is worse than none.
- **DON'T** interpolate the caller's model name into "how to get it" advice. Seven call sites built
  `Pull it first with: rin pull {name}` from whatever arrived, so a short name sent the reader to a
  command that now refuses — one failure pointing at the next. The advice has to be derived from the
  same rule that decides what is acceptable, in one place, next to the lookup it accompanies.
  (`src/Rodel.Inference.Core/Store/ModelLocator.cs`)
- **DO** measure how much of a GGUF file a header parse needs before choosing a prefix size.
  Measured with this repository's own parser against five real models: 0.25, 1 and **4 MB failed for
  every one**, and 16 MB succeeded for every one — a 0.6B model needs as much as a 27B one, because
  the header is dominated by the tokenizer vocabulary rather than by parameter count. Four megabytes
  is the obvious guess and it is always wrong.
  (`src/Rodel.Inference.Server/Commands/GgufHeaderReader.cs`)
- **DO** price models against **free host memory** when no accelerator is visible. llama.cpp runs on
  the CPU and most laptops have nothing else; a "what can I run" feature gated on devices prints
  nothing at all on the most common kind of machine there is.
- **DON'T** believe a payload that enumerates no devices when an accelerator was detected. Detection
  is a file-presence test — `nvcuda.dll` exists, so the CUDA payload is chosen — and it cannot see
  whether the driver is new enough for the CUDA version that payload was built against. Measured on
  a Quadro P620 with driver 516.40 (ceiling **CUDA 11.7**) and the **CUDA 13.3** payload: it
  installed, verified, ran, and printed an empty device list with **no error**, while the Vulkan
  payload — the next entry in the same candidate list — reported
  `Vulkan0: Quadro P620 (2191 MiB)`. Move to the next candidate instead, and accept a blind payload
  only at the last one, which is always CPU. This is Foundry Local
  [#792](https://github.com/microsoft/Foundry-Local/issues/792) reproduced inside this project.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppRuntime.cs`)
- **DO** distinguish "no accelerator detected" from "detected but the payload sees none". The
  remedies are opposite — one is a CPU machine, the other is a driver too old — and telling somebody
  holding a working GPU that their machine runs models in system memory is confidently wrong.
- **DON'T** assume `Rodel.Inference.Runtime.LlamaCpp` can see `Rodel.Inference.Core`. It cannot —
  both reference only `Abstractions`. A format-specific adapter for a Core abstraction belongs in the
  Server, which references both.
- **DON'T** require a base model to be *terminal* to admit its quantizations. Measured on the live
  hub, five of twelve popular bases declare a base of their own, always their own pre-training
  checkpoint — `Qwen/Qwen3.5-4B` declares `base_model:finetune:Qwen/Qwen3.5-4B-Base`, and
  `google/gemma-4-12B-it` declares `base_model:finetune:google/gemma-4-12B`. The rule as written
  rejects almost everything anybody runs. Follow the chain to its root and require the **owner**
  never to change: that keeps every rejection the terminal test was for, including
  `rinna/llama-3-youko-8b` (to `meta-llama`) and
  `prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v1` (to `Qwen`).
  (`src/Rodel.Inference.Core/Discovery/ModelAdmissionFilter.cs`)
- **DO** check the whole chain, not one hop. An organisation's own tune of its own tune of somebody
  else's model looks first-party until the second hop.
- **DON'T** match a requested quantization as a substring of a file path. `Q4_K` then silently
  selects `Q4_K_M`, and a caller who asked for one quantization and received another has no way to
  tell. llama.cpp is stricter for the same reason — its pattern is `tag + "[.-]"` — and lists the
  repository's files when nothing matches rather than substituting something.
- **DON'T** break a quantization name on underscores when tokenizing a repository name.
  `Q4_K_M` and `IQ4_NL` carry them internally, and splitting reduces every one of them to single
  letters that mean nothing and would have to be admitted individually.
- **DO** run the crawl before believing the ranking. Downloads alone resolved `qwen3.6-27b` to
  `unsloth/Qwen3.6-27B-MTP-GGUF` (3,012,575 downloads) over the plain `unsloth/Qwen3.6-27B-GGUF`
  (750,162). Both are the same weights, but a person typing a model's name means the model — so
  prefer the repository whose name adds least, ahead of popularity.
- **DO** order the cheap tests first in a crawl. Everything decidable from the registry's own
  listing — the declared relation and the two names — costs no request, and running it first
  rejects most candidates for free. Walking every candidate's base chain first made a crawl of 300
  repositories take over twelve minutes; reordering it made the same crawl finish in two and a half.
- **DON'T** couple running a model to reaching an index. ollama
  [#8873](https://github.com/ollama/ollama/issues/8873) (78 reactions, 191 comments) is a registry
  incident during which users could not run models **already on their disks**, because every run
  re-validated over the network. A qualified reference must never consult the index, and a failed
  refresh must fall back rather than fail.
- **DO** print the index's age every time it is used. A stale recommendation presented as current is
  worse than no recommendation, and nothing else distinguishes them.
- **DON'T** append a trailing slash to an endpoint that addresses one document. The registry
  endpoints need it because relative paths are combined against them; the index endpoint names a
  file, and a slash requests a directory that does not exist.
- **DON'T** use `JsonSerializer.Serialize(value, options)` to write with a custom encoder. It is
  reflection-based and the AOT gate rejects it with `IL2026`/`IL3050`. Construct the source-generated
  context over explicit options instead — `new MyJsonContext(new JsonSerializerOptions { … }).MyType`.
- **DON'T** declare a `JsonElement?` property in a source-generated context. `Nullable<JsonElement>`
  has no serialization metadata and fails with `SYSLIB1030` plus a `SYSLIB1031` name collision.
  Declare it non-nullable and read `JsonValueKind.Undefined` as absent.
  (`src/Rodel.Inference.Core/Sources/RegistryDtos.cs`)

## Model store

- **DON'T** fetch only the first shard of a split model. `ModelResolution` used to carry one file,
  so `unsloth/DeepSeek-R1-GGUF:Q2_K` downloaded one of five shards, verified its digest, wrote a
  manifest and then failed inside llama.cpp looking for a file the user never named — everything
  reported success. Multi-file GGUF is ollama's most requested acquisition gap
  ([#5245](https://github.com/ollama/ollama/issues/5245), 206 reactions, still open).
  (`src/Rodel.Inference.Core/Sources/ModelResolver.cs`)
- **DON'T** hand a content-addressed path to a split-model loader. `llama_model_loader` reads
  `split.count` from the first shard's header and calls `llama_split_prefix` to strip exactly
  `-%05d-of-%05d.gguf` from the path it was given (`src/llama.cpp:552`); anything else is "invalid
  split file name", and every sibling is then rebuilt as `<prefix>-%05d-of-%05d.gguf` and must exist
  beside it (`src/llama-model-loader.cpp:82`). Present the shards under those names with **hard
  links** — copying doubles tens of gigabytes to solve a naming problem, and a symbolic link needs
  elevation or Developer Mode on Windows. (`src/Rodel.Inference.Core/Store/SplitModel.cs`)
- **DO** create those presented names when a model is *pulled*, never when one is *loaded*. It is a
  write, and a Windows service has read-only access to the model store by design (ADR 0009), so a
  loader that had to create them would fail in exactly the deployment that matters most.
- **DO** check every layer's blob before reporting a model as stored, not just the first. A manifest
  whose later shards were removed describes a model that cannot load.
- **DO** check free disk space before the first byte. ollama has no such check: on `ENOSPC` it
  returns immediately (`server/download.go`) and leaves a file it had already pre-allocated to the
  model's full size. Count only what is missing, and name the drive and both numbers.
- **DON'T** let a progress bar go backwards. A transfer can legitimately restart from zero — a
  server that ignores a range request answers with the whole body — but a falling percentage reads
  as lost work. ollama [#8484](https://github.com/ollama/ollama/issues/8484) is 32 reactions and 66
  comments on exactly that. Keep a high-water mark per file.
  (`src/Rodel.Inference.Server/Commands/ConsoleReporter.cs`)
- **DO** say that stopping and restarting resumes. The most useful thing anybody learned about
  ollama's downloads is a comment with **116 reactions** on
  [#1736](https://github.com/ollama/ollama/issues/1736) — "stop the download when it slows down and
  then restart it — this resumes at full speed". Resume had worked all along and nothing said so.
- **DO** end an acquisition with an outcome, not a percentage. ollama's pull reaches 100 % and
  exits, and "how do I know it finished" is asked repeatedly.
- **DO** add `AllowUnsafeBlocks` when introducing a `LibraryImport`. The generator emits unsafe
  marshalling code and the build otherwise fails with `SYSLIB1062` plus a `CS0227` pointing at
  generated source, which reads like a problem in the generated file rather than a missing property.
- **DON'T** treat every GGUF in a repository as a model. Upstream's rule is
  `gguf_filename_is_model` (`common/download.cpp:633`): a file name containing `mmproj`, `imatrix`,
  `mtp-`, `eagle3-` or `dflash-` is something published *beside* a model — a projector, calibration
  data, or draft weights for one of the three speculative-decoding schemes. Measured on
  `unsloth/gemma-4-12b-it-GGUF`, which ships `MTP/mtp-gemma-4-12b-it-Q8_0.gguf` at 465 MB: read as a
  model it becomes the repository's `Q8_0` and hides the real 13 GB file, so asking for that
  quantization downloads something that is not the model. Match on the **file name** after any
  directory, and as a *contains* rather than a prefix — publishers put these in subdirectories and
  prefix them inconsistently. (`src/Rodel.Inference.Core/Sources/ModelArtifact.cs`)
- **DON'T** rely on an environment variable alone to locate the store. A daemon runs as a different
  account and never sees the variable a user exported into their shell — the single most reported
  configuration failure upstream (ollama
  [#1560](https://github.com/ollama/ollama/issues/1560),
  [#9877](https://github.com/ollama/ollama/issues/9877); llama.cpp
  [#20952](https://github.com/ggml-org/llama.cpp/issues/20952)). A config file is what survives a
  service context. (`src/Rodel.Inference.Core/Configuration/StorePaths.cs`)
- **DO** report which source decided a path. ollama
  [#14347](https://github.com/ollama/ollama/issues/14347) is a user who configured everything
  correctly and had no way to see why it had no effect. Every `ResolvedPath` carries its origin.
- **DO** check writability by creating the directory and writing a probe file, before persisting a
  setting or downloading anything. An existing directory can still be unwritable by this account,
  which crash-looped a daemon 151 times in ollama
  [#2147](https://github.com/ollama/ollama/issues/2147).
- **DON'T** let a non-ASCII store path pass unremarked on Windows. Multimodal loading fails in the
  upstream worker (ollama [#5329](https://github.com/ollama/ollama/issues/5329)); warn while the
  path can still be changed rather than surfacing it later as an unexplained load failure.
- **DO** express layered precedence as one ordered list, not as nested fallbacks. Passing a
  general setting in as the *fallback* of a specific one silently places it below every earlier
  tier: a "home" variable was the fallback root, which put it under `config.json` while the CLI
  advertised the opposite. A single list cannot disagree with itself.
  (`src/Rodel.Inference.Core/Configuration/StorePaths.cs`)
- **DON'T** add a coarse setting that only duplicates finer ones. The "home" variable moved both
  paths at once, which setting both already did; what it added was a fifth precedence tier, a
  "specificity within a layer" rule that existed solely to disambiguate it, and the one bug this
  file has had. A convenience worth one line of typing is not worth a precedence tier — expand it at
  write time instead (`rin config set --home`).
- **DO** test every ordered pair of precedence layers, not just adjacent ones. Testing
  command-line > environment and environment > config left one pair unproven, and that untested
  pair is where the bug lived. (`tests/Rodel.Inference.Tests/StorePathsTests.cs`)
- **DON'T** interpolate a digest into a filesystem path without validating it first. A digest is  attacker-influenced input when it comes from a remote manifest; only exactly `sha256` plus 64 hex
  characters may reach the filesystem. (`src/Rodel.Inference.Core/Store/ModelStoreLayout.cs`)
- **DO** publish a blob only after its hash is verified, by renaming out of `partial/`. A blob that
  exists must always be a blob whose content matches its name.
- **DON'T** hand a short transfer to digest verification. Verification treats a mismatch as
  corruption and deletes the bytes, so an interrupted multi-gigabyte download would restart from
  zero — the exact failure staging exists to prevent. Compare bytes received against
  `Content-Length` first and fail with a distinct error that keeps the partial file.
  (`src/Rodel.Inference.Core/Store/ModelDownloader.cs`)
- **DON'T** append a resumed transfer without checking the status code. A server that ignores
  `Range` answers `200` with the whole body; appending that to the bytes already on disk silently
  produces a corrupt, double-length file. Only append on `206 PartialContent`.
- **DO** take the ranged path from byte zero, not only after an interruption. Measured against a
  7.89 GB Hugging Face Xet object on this network: an un-ranged request delivered no first byte for
  more than twenty minutes, while `Range: bytes=0-` began streaming within seconds. A server that
  ignores Range still answers 200 and takes the safe whole-file branch, so one path covers first
  transfer and resume without weakening compatibility.
  (`src/Rodel.Inference.Core/Store/ModelDownloader.cs`)
- **DO** create the blob directory before `File.Move`. `GetBlobPath` composes a path but does not
  create it, so publishing the very first blob otherwise fails with `DirectoryNotFoundException`
  from inside `MoveFile`, which reads like a path-construction bug rather than a missing `mkdir`.
- **DON'T** store a mutable model name without the immutable digest it resolved to. A tag can be
  repointed upstream, so a record keeping only the name cannot describe what actually ran.

## Model inspection & memory estimation

- **DO** read **every** chat template a GGUF carries, not just `tokenizer.chat_template`. Upstream
  reads two: the plain one, and `tokenizer.chat_template.tool_use`, which
  `common_chat_templates_init` asks for by name (`llama_model_chat_template(model, "tool_use")`) and
  applies **instead** whenever a request carries tools. Reading only the plain one made Qwen3-Coder
  look tool-less and tool calling silently return nothing —
  [ollama#11621](https://github.com/ollama/ollama/issues/11621), 79 reactions. This repository had
  the same omission in `ReadCapabilities`, with a milder effect only because nothing gates on the
  `Tools` capability: the worker served tool calls the product reported as unsupported.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgufModelInspector.cs`)
- **DON'T** derive a capability from a template nothing applies. A `fim` template mentioning tools
  does not make a model tool-capable, because a request carrying tools would still be formatted by
  the plain one. List it, mark it unused, and exclude it from the derivation.
- **DO** distinguish the context a model was **trained** at from the one a running copy was
  **loaded** with, and say which is being shown. ollama
  [#1005](https://github.com/ollama/ollama/issues/1005) is 87 reactions on a 128K model silently
  running at 2048; a stored file can only answer the first half, and implying otherwise is worse
  than answering half.
- **DO** report RoPE scaling next to the context length when it is active. "Trained for 8K and
  stretched to 128K" and "trained for 128K" are different facts about the same number, and only one
  explains quality falling off before the limit.
- **DO** show `bos`, `eos` and `eot` token ids. They are the first diagnostic step for generation
  that never stops (ollama [#16892](https://github.com/ollama/ollama/issues/16892)) and nothing else
  on screen distinguishes that failure from a model being verbose.
- **DON'T** print a token id with a thousands separator. It is a name, not a quantity, and
  `151,645` cannot be pasted back into a tokenizer.
- **DO** shorten a digest through the middle when it shares a line with a label. Printed whole, a
  71-character unbreakable value wraps to a line of its own and leaves the indent dangling above it
  — this file already records the rule and it was got wrong again here, found by running the
  command rather than by a test.
- **DON'T** write `\[name]` in a Spectre markup string. The backslash is C#'s escape, not Spectre's,
  so the console still reads `[name]` as a style tag and throws `Could not find color or style
  'name'` at render time. The markup escape is `[[name]]`.
- **DON'T** dump the vocabulary or the tensor list in a command a person reads. That is 150,000 and
  several hundred rows respectively, answering nothing anybody asks; `gguf_dump.py` already exists
  for a dump.

- **DON'T** charge a KV cache to every transformer block. A **hybrid** model interleaves attention
  blocks with blocks holding a fixed recurrent state, and only the former allocate a cache that
  grows with the context. Measured on `unsloth/Qwen3.5-9B-GGUF` Q4_K_M at its trained 262144
  context: 8 of 32 blocks attend, `llama_kv_cache: CUDA0 KV buffer size = 8192.00 MiB`, while
  charging all 32 predicts **32.0 GB**. That reported a model needing 13.6 GB as needing 38.3 GB on
  a card with 22.5 GB free — not fitting, with three unnecessary remedies offered — while
  `llama-server`'s own `--fit` said `projected to use 13598 MiB vs 22834 MiB of free device memory,
  no changes needed` and loaded the whole thing. ollama fixed the identical defect in
  [#12186](https://github.com/ollama/ollama/pull/12186), whose own description is "the default logic
  assumes full attention for all layers" and which measured 37 GB -> 8.0 GB on granite4; ollama
  [#12692](https://github.com/ollama/ollama/issues/12692) is the same bug still open, where the
  symptom is a refusal to load a model that runs.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppMemoryEstimator.cs`)
- **DON'T** look for one general rule for which blocks attend; there is none. llama.cpp decides it
  per architecture, in three families: model-wide recurrent (Mamba, Mamba2 and RWKV), a
  per-block `attention.head_count_kv` array whose **zeros** mark recurrent blocks (Granite Hybrid,
  Jamba, Nemotron-H, PLaMo 2, LFM2, Kimi Linear), and `attention.recurrent_layers` falling back to
  `full_attention_interval` (Qwen3.5, Qwen3.5-MoE, Qwen3-Next, `models/qwen35.cpp`:
  `is_recr_impl[i] = (i + 1) % interval != 0`). **DON'T** copy ollama's rule either — it treats a
  zero per-layer head count as recurrent (`fs/ggml/ggml.go`) and that is a convention of *its own
  converter*, so it answers wrongly for the Hugging Face GGUFs this project consumes: unsloth's
  Qwen3.5 declares a **scalar** `head_count_kv = 4` alongside `full_attention_interval = 4`.
- **DO** keep "how wide is a block" and "how many blocks have a cache" as two separate readings of
  the same array. `GetInt64OrMax` takes the maximum for the width and must keep doing so
  (ollama#9987); the maximum of `[0, 0, 0, 8, ...]` is also exactly the wrong answer to the second
  question, and answering both from one reader is how a hybrid model gets priced as a dense one.
- **DO** charge the recurrent state, and **DON'T** scale it by the context. It is allocated per
  **sequence** (`llama-memory-recurrent.cpp`), not per token:
  `n_embd_r = (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)` and
  `n_embd_s = ssm_d_state * ssm_d_inner`, f32, over the recurrent blocks. Measured on the same
  model: `RS buffer size = 201.00 MiB (4 cells, 32 layers, 4 seqs)`. It is the one term concurrency
  really moves, while the cache — unified — is the term it famously does not.
- **DO** read a known fully recurrent architecture before validating attention geometry. The
  llama.cpp converters deliberately write `attention.head_count = 0` for Mamba, Mamba2 and RWKV,
  because there is no attention cache. Rejecting zero first made every one of those supported
  architectures unreachable. Their state still has to be charged: Mamba uses the SSM formula above,
  while RWKV uses `R = token_shift_count * n_embd` and
  `S = n_embd * wkv_head_size`, both f32 per sequence. The shapes are pinned from real
  `mamba-130m` and `rwkv7-0.1B` GGUFs, not invented fixtures; the demand and backend support are
  visible in [llama.cpp #8519](https://github.com/ggml-org/llama.cpp/issues/8519) and the Mamba/RWKV
  regression in [#10351](https://github.com/ggml-org/llama.cpp/issues/10351).
- **DO** predict the sequence count `llama-server` will actually use, not the one that was
  requested. Its default is **auto**, not one (`common/arg.cpp`: `params.n_parallel = -1`), and auto
  is four slots with a unified cache (`tools/server/server.cpp`: `n_parallel is set to auto, using
  n_parallel = 4 and kv_unified = true`). A worker started without `--parallel` therefore runs four,
  and `rin fit` printed `parallel 1` next to a recurrent state sized for four until the header was
  made to print the resolved value through the same function the estimate uses.
- **DON'T** spend the failure colour on a prediction. The plan `rin run` prints is advice that is
  never enforced — the run proceeds and `llama-server` fits the parameters itself — so a red total
  claims an outcome that has not happened, and leaves nothing to distinguish it from a load that
  really did not start. `rin fit`'s verdict is red because that command's answer *is* the verdict
  and it exits non-zero. Nor does an over-budget band need recolouring: its bar is already full
  while its neighbours are not, and overwriting the band's identity colour would make the KV cache
  band look unchanged in the case it most often causes.
  (`src/Rodel.Inference.Server/Commands/MemoryView.cs`)
- **DON'T** report a measurement against `MemoryEstimate.DeviceBytes` under the bare word
  "predicted" when the plan above printed `TotalBytes`. Two quantities, one word, nothing to tell
  them apart — and they differ exactly when the plan predicted a spill, which is also when
  `DeviceBytes` is clamped to the device budget and can therefore never report more error than the
  card is worth. Measured before the fix: a true 182% over-estimate (38.3 GB predicted, 13.6 GB
  real) displayed as "37% less than predicted".
  (`src/Rodel.Inference.Server/Commands/RunCommand.cs`)
- **DO** pass the whole `MemoryEstimate` to whatever reports the measurement, not one `ulong`
  extracted from it. The lossy argument is what made the ambiguity above unfixable at the display
  layer.
- **DO** fix a mis-estimate in the index as well as in the estimator. `MachineFitPlanner` builds a
  `ModelInfo` from `IndexedFit`, so `rin doctor`'s "runs on this machine" list would keep excluding
  hybrid models that fit. **DO** carry the new facts as *nullable* where absence is meaningful:
  `AttentionLayerCount` is `int?` because zero is a statement (no cache at all, which would
  under-price every model) and absence is not — an index written before the field existed is read
  as "every block", the assumption that build made anyway.

- **DO** make an architecture whose rule you have not implemented degrade to the *previous*
  behaviour, not to a new answer. Every unimplemented family here still charges a cache to every
  block, which over-estimates exactly as this project always did; the alternative — reading "no
  per-block array" as "no recurrent state and no cache" — would turn a refusal into an
  out-of-memory failure on a machine nobody testing owns. **DO** refuse a computed count of zero
  outside llama.cpp's closed set of fully recurrent architectures for the same reason: contradictory
  metadata is read as an ordinary transformer rather than as a model needing no attention cache.
- **DON'T** implement a per-architecture rule you cannot check against a real artifact. This
  repository has twice shipped a green test over invented metadata — the numeric Qualcomm vendor id
  and the `gemma3.vision.block_count` key — and Nemotron-H's extra `n_ff(il) == 0` condition,
  Falcon-H1's every-block-is-both, LFM2's `shortconv.l_cache` state and Kimi Linear's KDA widths are
  all reachable only through fixtures one would be inventing. They remain deferred with the
  reasoning written down; Mamba and RWKV stopped being part of this list only after real artifacts
  pinned both metadata shapes. A wrong rule with a passing test is worse than a known gap.
- **DO** read `nextn_predict_layers` before applying a layer-interval rule. GGUF's `block_count` is
  llama.cpp's `n_layer_all` and *includes* appended multi-token-prediction blocks, while the
  recurrent test is guarded by `i < n_layer()` = `n_layer_all - n_layer_nextn`
  (`llama-hparams.cpp`) — so an MTP block is dense attention. Ignoring it loses one attention
  block's cache, which on Qwen3.5-9B at its trained context is a gigabyte, and
  `unsloth/Qwen3.6-27B-MTP-GGUF` is what the index recommends for a 24 GB card.
- **DO** require a per-block array to cover every block before believing it. An array shorter than
  `block_count` says nothing about the blocks it omits, and counting the missing entries as
  recurrent invents a cache reduction; upstream asserts the exact length, and falling through to
  "every block caches" is the same judgement without the crash.

## Showing a model's reasoning

- **DO** bind the payload of a canonical event you claim to handle. `RunCommand` matched
  `case InferenceEvent.ReasoningDelta:` with **no variable at all** and called a parameterless
  `writer.Reasoning()`, so the reasoning reached the CLI and stopped there — while the same text was
  demonstrably on the wire in both shapes (`message.reasoning_content` and
  `delta.reasoning_content`, measured against a real daemon). A case that discards its own payload
  compiles, reads as deliberate, and is invisible to every test of the layers around it.
  (`src/Rodel.Inference.Server/Commands/RunCommand.cs`)
- **DON'T** erase a status line with a bare carriage return. It moves the cursor without clearing,
  so the previous text survives under anything shorter written over it. Measured by driving
  `AnswerWriter` through reflection: the old `(thinking) ` indicator is 11 columns, and a
  three-character answer rendered as `391inking) `. Erase to end of line where the terminal
  understands it, and blank the drawn width where it does not — the space fallback is correct but
  leaves the difference as trailing whitespace, which is invisible on screen and still lands in a
  copied line.
  (`src/Rodel.Inference.Server/Commands/ConsoleSpinner.cs`)
- **DO** lock a spinner against the thread writing the answer, and make stopping idempotent. A
  ticker and the stream consumer share one line, and ollama has **four open reports** of getting
  this wrong: [#17181](https://github.com/ollama/ollama/issues/17181) and
  [#17445](https://github.com/ollama/ollama/issues/17445) are data races on the ticker and the
  frame index, [#16409](https://github.com/ollama/ollama/issues/16409) and
  [#16201](https://github.com/ollama/ollama/issues/16201) are nil dereferences of a spinner already
  stopped. `Stop()` is reached from `Text`, `Tool`, `Complete` and `Dispose`, so it is called
  several times in every single turn.
- **DO** dispose the timer outside the lock the callback takes. Inside it, a callback already in
  flight is blocked on the gate while the disposer waits for it. Set the stopped flag under the
  lock, erase, release, then dispose — the callback then wakes, sees the flag and writes nothing.
- **DON'T** let a spinner reach a redirected stream. ollama
  [#4686](https://github.com/ollama/ollama/issues/4686) is frames and
  `failed to get console mode for stdout: The handle is invalid` landing in a user's output file.
  Give it a null writer when not rendering, so it has nowhere to draw rather than a rule about when
  to keep quiet.
- **DO** take the spinner's label from the model, not from the stream. The spinner's whole life is
  the window before the first event, so a label chosen when a `ReasoningDelta` arrives could only
  ever be applied after there was nothing left to label. `ModelCapabilities.Reasoning` is read from
  the GGUF and is already known when the request is sent — `thinking` when declared, `generating`
  otherwise, and `generating` for a model whose header could not be read at all.
- **DO** keep the spinner running while reasoning is *hidden*. That is precisely the phase during
  which nothing else appears on screen, so stopping on the first reasoning delta would freeze the
  display for exactly as long as the model thinks. ollama's condition is the same:
  `if response.Message.Content != "" || !opts.HideThinking { p.StopAndClear() }`.
- **DON'T** render reasoning as Markdown. It is a stream of consciousness that routinely ends inside
  an unclosed fence, and rendering it gives it the same visual weight as the answer it is
  subordinate to. Plain grey text, escaped — a model reasons in prose full of brackets, which
  Spectre reads as markup.
- **DO** offer one setting with three values rather than two boolean flags. A `--hide-thinking`
  beside a `--show-thinking` is two knobs on one axis that can be passed together, and the rule
  resolving that contradiction would exist only because both were offered — the shape this
  repository already paid a precedence tier for. `--thinking auto|always|never`, where only `auto`
  reads the destination.
- **DON'T** default the arguments that carry a display decision into a helper. Every call site of
  `AnswerWriter.ForConsole` and `AttachedRun.Exchange` passes both explicitly, so the defaults could
  only ever hide a call site that forgot one — the `--mmproj` failure in this same file, where a
  defaulted parameter meant a projector was never passed to a worker while everything around it
  looked complete.
- **DO** thread the display settings through the attached path as well. `rin run` may hold its
  conversation in a service's worker, and that is the same conversation to the person having it;
  letting one placement fall back to its own defaults is how the two grow different behaviour, which
  is the reason the chat loop is shared at all.
- **DO** teach a terminal-replay test helper about `ESC[K`, rather than stripping it. Stripping the
  erase makes a broken erase look correct — the first version of this helper did exactly that and
  reported a passing assertion for output that still carried residue.

## Sliding-window attention is a second, larger version of the same error

- **DON'T** charge every attention block the full context. Many architectures interleave
  **sliding-window** blocks that only ever hold the last few thousand tokens, and `llama-server`
  keeps them in a separate, much smaller cache
  (`src/llama-kv-cache-iswa.cpp:69-73`). Measured on `gemma-4-12B` at its trained 262144 context,
  the whole-context reading predicts **192 GB** where the real allocation is about **5.4 GB** — a
  model that loads whole on a 24 GB card reported as needing 199 GB and fitting 5 of 48 layers. This
  is open upstream as ollama [#16958](https://github.com/ollama/ollama/issues/16958), measured there
  at 4.4x over at 4k and **18.8x at 128k**, where the consequence is zero expert layers on the GPU
  and half the throughput. (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/SwaLayout.cs`)
- **DO** size the sliding cache with upstream's whole expression, not the bare window:
  `PAD(min(n_ctx_seq, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)`. ollama's fix uses the
  window alone, which is close enough for a warning and not for a reconciliation — measured here,
  the full expression gives 4608 cells against a bare 1024, and the 4608 is what the worker printed.
- **DO** sum the per-token cost block by block rather than multiplying one head count by one layer
  count. `gemma-4-12B` declares `attention.head_count_kv` as `[8, 8, 8, 8, 8, 1, ...]` — **one** KV
  head on its full-attention blocks and eight on its sliding ones — so `GetInt64OrMax` charges the
  expensive full-context blocks eight times over. The scalar form cannot express this model at all.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/KvGeometry.cs`)
- **DO** read `attention.key_length_swa` / `value_length_swa`. A sliding block can carry narrower
  key and value widths than the rest — 256 against 512 on the same model — and
  `llama_hparams::n_embd_head_k(il)` selects between them per block.
- **DO** mirror llama.cpp's compiled-in periods, because the file usually does not carry one.
  Measured by fetching the first 16 MB of the published GGUFs: `ggml-org/gemma-3-4b-it-GGUF` and
  `bartowski/gemma-2-2b-it-GGUF` both carry `attention.sliding_window` and **no
  `sliding_window_pattern` at all**, so the layout comes entirely from `swa_period = 6` and
  `= 2` in `src/models/gemma3.cpp` and `gemma2.cpp`. Reading only what the file states would leave
  the whole Gemma family — by far the most common sliding-window models — over-estimated.
- **DO** keep the mirrored table's failure in the over-estimating direction. An architecture absent
  from it is read as having no sliding blocks, which is exactly what this project predicted before,
  rather than a guess that could under-estimate into an out-of-memory failure. Same rule as ADR 0030
  D4 for hybrids.
- **DON'T** copy ollama's rule for *which* blocks slide either. It reads the pattern array only; the
  period cases and the per-architecture defaults are not in its estimator, so it is exact for
  Gemma 4 and silent for Gemma 2 and 3.
- **DO** honour an architecture that declares a sliding window its loader deliberately ignores.
  `phi3.cpp` forces `swa_type = NONE` and `n_swa = 0` above a comment saying the conversion scripts
  populate the key wrongly; believing the file there would under-estimate a model that really does
  hold a full cache on every block.
- **DO** expand a period exactly as `set_swa_pattern` does, including `dense_first`:
  `is_swa[il] = period == 0 || (il % period < period - 1)`, or `il % period != 0` when the dense
  block leads (`src/llama-hparams.cpp:8`). `smallthinker`, `laguna` and `cohere2moe` pass
  `dense_first: true` and are off by one group without it. The formula itself is not mirrored on
  faith: `gemma4` publishes its layout as an explicit array, and that array *is* this formula at
  period 6.
- **DO** give each KV cache its own key when recording what a worker allocated. A sliding-window
  model allocates **two**, and `llama-server` announces both under an identical prefix —
  `llama_kv_cache: CUDA0 KV buffer size = 512.00 MiB` then `= 1440.00 MiB` — so a key of
  (component, backend, kind) lets the second overwrite the first and the measured total silently
  loses a whole cache. That is ollama [#17037](https://github.com/ollama/ollama/issues/17037), where
  `ollama ps` under-reports a gemma3 load by 2.4 GiB at 128k. ollama detects pass boundaries to know
  when to sum; llama.cpp names each cache on the line before
  (`llama_kv_cache_iswa: creating {non-SWA,SWA} KV cache`), so the name is a key and the existing
  last-writer-wins rule keeps discarding the fitting pass unchanged.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerMemoryReport.cs`)
- **DO** re-derive `kv_unified` rather than assuming it. Leaving `--parallel` unset makes
  `llama-server` take its auto branch — four sequences sharing one allocation — while passing a
  count explicitly leaves it at its default of **false** (`common/common.h:574`), and then
  `n_ctx_seq = PAD(n_ctx / N, 256)` per stream. The full-context total is `n_ctx` either way, which
  is why the existing "concurrency is not a memory lever" measurement held; the *sliding* total is
  not, because the window is then held per stream instead of shared.
- **DON'T** print a block count next to a cache size without saying how the blocks differ. 48 layers
  beside 5.4 GB at a 262144 context reads as an arithmetic error until the reader knows that 40 of
  them hold a 1024-token window.

- **DON'T** pad a memory estimate with a hidden safety factor. Over-estimation is not the safe
  direction: ollama [#17099](https://github.com/ollama/ollama/issues/17099) is a 1.2 GiB inflation
  that pushed a model just past a 24 GB card, spilled a tenth of it to the CPU and cost
  **33.8 -> 4.7 tokens per second**. ollama
  [#9987](https://github.com/ollama/ollama/issues/9987) is upstream filing the same failure against
  itself after sliding-window attention got cheaper and the estimate did not follow. Under-estimating
  is equally reported (ollama [#7629](https://github.com/ollama/ollama/issues/7629),
  [#1906](https://github.com/ollama/ollama/issues/1906)), so the margin belongs in an explicit
  argument the caller sets, not in a constant.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppMemoryEstimator.cs`)
- **DON'T** derive a default context length from free VRAM. It makes the default unreproducible and
  machine-dependent: llama.cpp [#18376](https://github.com/ggml-org/llama.cpp/issues/18376) is
  `-c 0` silently ceasing to mean "the model's maximum", and ollama
  [#14116](https://github.com/ollama/ollama/issues/14116) and
  [#14073](https://github.com/ollama/ollama/issues/14073) are VRAM-tiered defaults exhausting the
  VRAM they were sized against. Default to the model's trained length and let the caller lower it.
- **DON'T** multiply the KV cache by the number of concurrent sequences. It looks obviously right and
  is wrong: llama.cpp treats `--ctx-size` as the **total** cache and divides it among slots
  (`llama-context.cpp`: `n_ctx_seq = kv_unified ? n_ctx : n_ctx / n_seq_max`). Measured at
  `--ctx-size 40960`: `--parallel 1` reports `n_ctx_seq = 40960` and `--parallel 8` reports `5120`,
  with the same allocation. Multiplying overstates a `--parallel 8` load eightfold and, worse,
  produces a "serve fewer requests" remedy that saves nothing. ollama multiplies because *its*
  `num_ctx` is per-sequence and it multiplies before passing the flag; ours maps to `--ctx-size`
  directly. (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppMemoryEstimator.cs`, ADR 0003 D6)
- **DO** delete a DO/DON'T the moment a measurement disproves it. This exact entry previously
  asserted the opposite and survived into `main` alongside the code that contradicted it, because it
  was written before the measurement and never revisited — the failure this file exists to prevent,
  committed inside this file.
- **DON'T** treat a quantized KV cache as an exact fraction of `f16`. A `q8_0` cache is packed in
  32-element blocks each carrying a 16-bit scale, so it costs 34/64 of `f16`, not 1/2. It also
  requires flash attention, and the allocator can hand the saving straight back (ollama
  [#8181](https://github.com/ollama/ollama/issues/8181), llama.cpp
  [#22107](https://github.com/ggml-org/llama.cpp/issues/22107)) — so it is offered as a remedy, never
  assumed as a default.
- **DO** enumerate devices by parsing `llama-server --list-devices` rather than by calling NVML or
  DXGI. The numbers then come from `ggml_backend_dev_memory`, which is the same call the loader will
  make, and it covers every backend at once. DXGI additionally folds WDDM shared system memory into a
  device's budget, which is the overcounting behind ollama
  [#12342](https://github.com/ollama/ollama/issues/12342). It also keeps vendor native code out of
  the control-plane process. (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerDeviceList.cs`)
- **DON'T** exclude integrated GPUs from the memory budget. On Apple Silicon and on an APU the shared
  memory *is* the fast path, and excluding them makes those machines look GPU-less — the
  constituency behind ollama [#5426](https://github.com/ollama/ollama/issues/5426) (72 reactions) and
  [#6282](https://github.com/ollama/ollama/issues/6282) (66 reactions). Report integration as a fact;
  do not act on it.
- **DO** re-read free device memory on every probe. Another process takes VRAM between two loads,
  which is exactly ollama [#3765](https://github.com/ollama/ollama/issues/3765), "other VRAM
  consumers not detected in available memory".
- **DO** budget per device, never against the aggregate. Two cards holding 31 GB between them do not
  fit a 26 GB model if either one is too small; llama.cpp
  [#5848](https://github.com/ggml-org/llama.cpp/issues/5848) is that failure with `-ts 20,11`.
  Backend overhead is also charged once *per device*, because two cards create two contexts.
- **DON'T** parse a GGUF shard other than the first. Only `-00001-of-NNNNN.gguf` carries the metadata;
  the rest hold tensor data and fail deep inside the header with a message that reads like
  corruption. Reject them by name, and sum every shard's size — charging only the first under-counts
  a split model by most of its weight.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgufModelInspector.cs`)
- **DON'T** use a GGUF file's byte size as its element count. A quantized tensor packs whole blocks:
  `Q4_K` stores 256 weights in 144 bytes, so sizing from elements alone overstates a quantized model
  roughly eightfold. Size every tensor as `elements / blockSize * typeSize`.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgmlType.cs`)
- **DO** read GGUF v1's tensor and metadata counts as 32-bit. v2 and v3 widened them to 64-bit;
  reading a v1 file the v3 way swallows the first key's length as part of the count and produces a
  plausible-looking but wrong header rather than an error.
- **DO** bound every length field read from a GGUF header before allocating against it. The counts
  and string lengths are attacker-influenced for any downloaded model, and one corrupt 64-bit length
  otherwise requests an unbounded allocation.
- **DO** take the maximum of a per-layer hyperparameter array, not its first element. Architectures
  with varying attention declare `head_count_kv` as one value per block, and the first element
  under-sizes the cache — the shape of ollama
  [#9987](https://github.com/ollama/ollama/issues/9987).
- **DON'T** use `RegexOptions.ExplicitCapture` with numbered groups. It suppresses unnamed captures,
  so `match.Groups[1]` silently becomes empty and every field parses as blank. Name the groups.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerDeviceList.cs`)
- **DO** size the compute buffer from `n_ubatch`, not `n_batch`. llama.cpp defaults the logical batch
  to 2048 and the physical batch to 512, and the graph is allocated for the physical one — sizing
  from the logical default overstates it fourfold. Measured on Qwen3-0.6B (`n_embd` 1024), the buffer
  is exactly linear in the physical batch: 128 -> 7.50 MiB, 512 -> 30.01 MiB, 2048 -> 120.04 MiB.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppMemoryEstimator.cs`)
- **DO** measure a coefficient before shipping it. The compute-buffer term began as an invented
  multiplier that was 2.5x under the real allocation; three loads at different batch sizes replaced
  a guess with a number, and under-estimating this term is what makes a model load and then fail on
  its first long prompt.
- **DON'T** offer a remedy that repeats what the caller already asked for. Reusing the estimator's
  affordable layer count without comparing it to `options.GpuLayers` suggests `--gpu-layers 19` to
  someone who just passed `--gpu-layers 19`.
  (`src/Rodel.Inference.Core/Fit/ModelFitPlanner.cs`)
- **DO** check host memory before recommending a partial offload. It is the one remedy that never
  reports a full device fit, so the thing to verify is the other side of the trade: swapping a device
  OOM for a host OOM is not a remedy.
- **DO** charge the exact total when every layer is placed. A per-layer share is a division and loses
  a remainder, so summing it back reports a few bytes spilling on a load that fits entirely — enough
  to flip a boundary case to "does not fit".
- **DON'T** order llama.cpp build directories with a string comparison. Tags are `b` plus a decimal,
  so `b9999` sorts above `b10000` and payload selection silently pins itself to a stale build. Parse
  the number. (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaCppPayloadStore.cs`)
- **DO** reject a GGUF hyperparameter that is zero, negative or beyond `int`. Every one of them is
  multiplied into a memory prediction, so a zero head count silently predicts a model needing no
  cache at all rather than failing.
  (`src/Rodel.Inference.Runtime.LlamaCpp/Gguf/GgufModelInspector.cs`)
- **DO** launch a worker with `--log-verbosity 4` if its allocations are to be measured. The
  per-buffer lines (`CUDA0 model buffer size = …`, `… KV buffer size`, `… compute buffer size`,
  `offloaded 29/29 layers to GPU`) are emitted at that level and at no lower one, so a worker
  launched without it loads silently and the estimate is never checked. This is also what ollama
  passes. (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerArguments.cs`)
- **DON'T** sum every buffer announcement. The parameter-fitting pass allocates nothing but reports
  the same buffers with different values before the real load, so totalling them roughly doubles the
  measurement. Key by (component, backend, kind) and let the last report win.
  (`src/Rodel.Inference.Runtime.LlamaCpp/LlamaServerMemoryReport.cs`)
- **DON'T** infer device memory from a buffer's vendor prefix. `CPU_Mapped` is host memory holding
  memory-mapped weights while `MTL0_Mapped` is device memory doing the same job, and `CUDA_Host` is
  pinned *host* memory despite the prefix. Exclude `CPU`, `BLAS`, `CPU_*` and `*_Host`; fold
  `_Mapped` / `_REPACK` / `_Private` onto the base device so one card is not counted as two.
- **DON'T** anchor a worker-log parser to the start of a line. Whether a timestamp and level prefix
  is present depends on flags that have nothing to do with memory accounting, and an anchored
  pattern fails silently when they change.
- **DO** expect the measurement to disagree with the prediction, and print both. At full offload
  llama.cpp keeps the token embedding table in host memory — about 83 MB of a 409 MB Qwen3-0.6B —
  so "all weights on device" over-predicts device usage by that tensor. Reconciliation exists to
  make that visible rather than to be tuned away against one model.
- **DON'T** compare a summed-then-rounded total against a rounded-then-summed one. Each buffer is a
  separate allocation converted on its own, so an expected total must be built the same way or the
  assertion fails by a byte.

## Reporting what a run cost

- **DO** carry **durations** through the canonical layer and derive the rates. A rate cannot be
  aggregated: a conversation's speed is every token over every millisecond, and the mean of the
  per-turn rates weights a two-token turn the same as a thousand-token one. Durations sum; rates do
  not, so a session total and a single turn become the same arithmetic instead of two formulas that
  can disagree. (`src/Rodel.Inference.Abstractions/InferenceUsage.cs`)
- **DO** divide once, at the source, and return null rather than a non-finite rate. Upstream
  computes `1e3 / t_prompt_processing * n_prompt_tokens_processed` with no guard
  (`server-context.cpp:506`), so a zero-length measurement is an infinity or a NaN; the C++ JSON
  writer turns those into `null` on the way out, and **`System.Text.Json` throws rather than writing
  one**. A guard at each rendering site is one that gets forgotten at the fourth site.
- **DON'T** read a backend field you can derive, and **DON'T** derive one it states separately.
  They look symmetric and are not: `predicted_n` and `completion_tokens` are the same variable
  `n_decoded` (`server-context.cpp:2051`, `server-task.cpp:391`), so carrying both stores one fact
  twice — while `n_prompt_tokens`, `n_prompt_tokens_cache` and `n_prompt_tokens_processed` are three
  counters, and truncation and context shifting are not guaranteed to keep the subtraction true.
  Measured on a real second request sharing a prefix they happened to agree (`prompt_tokens: 32`,
  `cache_n: 15`, `prompt_n: 17`); agreeing in the ordinary case is not being derivable.
- **DO** measure a prefill rate over the tokens that were **computed**, not the tokens that were
  billed. Otherwise a conversation appears to accelerate with every turn, because more of its
  prompt comes from cache each time.
- **DO** expect `timings` on the final chunk of every `llama-server` response, unconditionally —
  the block is attached whenever `prompt_n >= 0` (`server-task.cpp:540`), and `timings_per_token`
  governs only the *intermediate* chunks. It is also the only channel for the reused-prefix count,
  because upstream does not fill OpenAI's `prompt_tokens_details`.
- **DON'T** publish upstream's `prompt_per_token_ms` / `predicted_per_token_ms`. Measured across
  llama.cpp's own tree, they appear only in the producer and its documentation — its web UI, tests
  and benchmark script all read `per_second`. A field a surface emits is one it must keep correct
  forever.
- **DO** accumulate billing totals and timing totals **separately**. A backend that reports counts
  and no durations still adds to what a conversation cost, and adding its tokens to a numerator
  whose denominator excludes them inflates every rate — by an amount that grows with the proportion
  of untimed turns, so it looks plausible rather than broken.
  (`src/Rodel.Inference.Server/Commands/SessionUsage.cs`)
- **DO** catch `OperationCanceledException` inside an interactive loop that prints something on the
  way out. Ctrl+C here sets `e.Cancel = true` and cancels a token, so the exception unwinds past
  every remaining statement to `Main`'s exit code — and the summary the feature exists to print
  would never appear for the people who stop a run part-way. That is llama.cpp
  [#1021](https://github.com/ggml-org/llama.cpp/issues/1021), "the timing stats do not print when
  you use CTRL+C to exit interactive mode".
- **DO** count a turn that reported nothing and say the total is short. A cancelled stream never
  delivers the trailing frame, and a turn that failed mid-answer may have produced tokens too; a
  quietly low total is worse than one with a caveat, because only one of them can be checked.
  **DON'T** distinguish "failed" from "interrupted" while doing it — both are "ended before
  reporting", the remedy for both is nothing, and the rule would exist only to word two sentences
  differently.
- **DO** round a sub-millisecond duration **up** when it has to cross an integer-only channel.
  `UsageDetails.AdditionalCounts` holds `long`, and rounding a fast turn to zero is read back as
  "measured, and it took no time" — which the rate guard then rejects, turning a fast turn into an
  unreported one. (`src/Rodel.Inference/Ai/UsageDetailsExtensions.cs`)
- **DO** render a summary before believing its layout. The heading first carried the generation
  rate, which the completion row states two lines below it — a duplicate that no assertion caught
  and that was obvious the moment the four lines were put on screen. Drive the real renderer over a
  `StringWriter` and read the output.
- **DO** fold the extra measurements into an existing equivalence test's `Describe`. The dual-mode
  property compared only the three token counts, so the embedded and attached paths could disagree
  about durations — or both lose them — and it would have passed.
  (`tests/Rodel.Inference.Tests/DualModeEquivalenceTests.cs`)
- **DON'T** assume a `Completed` event's payload is being read because the case exists.
  `RunCommand.StreamAsync` had no case for `UsageReported` or `Completed` at all, so every count the
  whole stack carried arrived at the command line and stopped — the same shape as the
  `ReasoningDelta` case that bound no variable. Assert the mapping against a scripted worker, and
  confirm the assertion fails when the line is removed.

- **DO** catch `IOException` and `HttpRequestException` around a worker's event stream in the CLI,
  not only `InferenceEvent.Failed`. A worker killed part-way through an answer severs the socket
  rather than closing it, nothing turns that into a canonical event, and the exception escapes the
  chat loop as an **unhandled exception with a stack trace** — measured by killing `llama-server`
  mid-answer through a real terminal. The attached path had the catch and the private path did not,
  which is exactly the divergence sharing one chat loop is meant to prevent.
  (`src/Rodel.Inference.Server/Commands/RunCommand.cs`)
- **DO** print a newline before a summary when the loop was left at a prompt. Ctrl+C at
  `Console.ReadLine` returns null with the cursor still after `❯❯❯ `, so the summary is written onto
  the prompt line and reads `❯❯❯   Session`. Invisible to every test; obvious in one real run.
- **DON'T** expect `\x03` written into a **ConPTY** to interrupt a process that is not reading
  input. It is translated to a control event when the input buffer is processed, so it lands only
  once the application reaches `Console.ReadLine` — a Ctrl+C aimed at the middle of a generation
  arrives after it finishes. Real consoles raise it asynchronously, so this is a harness limitation
  and not a defect; verify a mid-turn abort by killing the worker instead.

## Rendering a model's answer

- **DON'T** style a streaming answer token by token. Markdown is not decidable one token at a time —
  three backticks are not a code block until they close, a row of pipes is not a table until its
  delimiter row arrives — and a console cannot revise a line it already printed. ollama
  [#6374](https://github.com/ollama/ollama/pull/6374) is that attempt, withdrawn by its own author:
  "breaks wordwrap, and doesn't render multi-line things at all - e.g. tables". Hold a block until
  it is provably complete, then render it once.
  (`src/Rodel.Inference.Server/Commands/MarkdownBlockAccumulator.cs`)
- **DO** treat a blank line as a block boundary *except* inside a fence, and track fence state
  across deltas. A closing fence must be at least as long as the opening one (CommonMark §4.5), so
  ```` ``` ```` inside a ```` ```` ```` block is content. Cutting there splits one code block into
  two and loses the language on the second half.
- **DO** flush an unclosed block when generation ends. An answer that stopped inside a fence is
  still the answer; withholding it to protect the formatting loses it entirely.
- **DO** escape every literal before it reaches Spectre.Console. A model writes square brackets
  constantly — `items[0]`, `[1]`, `[!NOTE]` — and they are markup tags, so an unescaped answer
  either loses text or throws mid-render. `Markup.Escape` on text, and raw `Text` for code blocks.
  (`src/Rodel.Inference.Server/Commands/MarkdownConsoleRenderer.cs`)
- **DO** write raw Markdown, not a rendering, when stdout is redirected. `rin run model "p" > a.md`
  wants the answer; a drawing of it is not usable as a file. Measured: Spectre.Console emits **zero**
  escape bytes to a non-terminal on its own, so the rule is to not defeat it and to pin it with a
  test. ollama draws anyway when its width lookup fails and writes `\x1b[<n>D` / `\x1b[K` into the
  file — [#16785](https://github.com/ollama/ollama/issues/16785),
  [#16840](https://github.com/ollama/ollama/issues/16840), still open.
- **DO** wrap a top-level renderable in `Rows` before writing it, and follow it with `WriteLine`.
  A `Panel`, `Table` or `Rule` terminates its own line and a `Markup` does not, so a paragraph runs
  straight into the next heading. Measured against the two alternatives: `Padder` with bottom
  padding separates correctly but fills the blank line with **trailing spaces**, which then reach a
  redirected file; `Rows` + `WriteLine` produced zero lines with trailing whitespace.
- **DO** give a reporter its own `IAnsiConsole` built over the `TextWriter` it was handed, rather
  than reaching for the global `AnsiConsole`. The global cannot be captured, so every rule the
  reporter enforces — the progress high-water mark, the redirect throttle — would stop being
  testable the moment it was used. `AnsiConsole.Create(new AnsiConsoleSettings { Out = new
  AnsiConsoleOutput(writer), Ansi = AnsiSupport.No })` keeps both.
  (`src/Rodel.Inference.Server/Commands/ConsoleReporter.cs`)
- **DON'T** reach for `Spectre.Console.Cli`. It declares `IsAotCompatible=false` and this executable
  publishes with NativeAOT. Nothing here wants it either — commands are parsed by
  `System.CommandLine` — but the two package names are one letter apart in a search.
- **DO** pad a short table row rather than rejecting it. Spectre throws when a row's width differs
  from the column count, and a model does produce ragged tables; a thrown renderer loses the whole
  answer to fix a cosmetic problem.
- **DON'T** vendor a file just because it sits beside the ones you need. `Parsing/` and `Ast/` from
  Sprout.Markdown carry no `using Sprout.*` at all, but the two files at the package root do —
  `ContainerDefinition.cs` is `Brush`/`PathData` and `MarkdownParseOptions.cs` needs
  `EquatableArray<T>`. Copying the directory listing rather than the dependency graph turned a clean
  vendoring into a build failure naming GUI types.
- **DON'T** keep an option whose implementation was left behind. Dropping `EmojiPass.cs` (it needs a
  Sprout source generator) left `MarkdownParseOptions.Emoji` as a flag that silently did nothing,
  which is worse than no flag: it documents a behaviour the code cannot deliver.

## Laying out console output

- **DON'T** use `Grid` or `Table` for a listing whose output may be redirected. Both pad the final
  column out to the column width, and that padding is trailing whitespace in every file the output
  is piped to. Lay the columns out and trim each line.
  (`src/Rodel.Inference.Server/Commands/ConsoleLayout.cs`)
- **DO** measure a column with `RemoveMarkup().GetCellWidth()`, never `string.Length`. The first
  counts a wide character as the two cells it occupies, so a Chinese device or model name keeps the
  later columns aligned; `Length` puts every one of those rows out by the number of wide characters.
- **DO** distinguish a bar's bands by **glyph** and a verdict by its **mark**, using colour only to
  reinforce them. Spectre's own `BreakdownChart` was tried first and rejected here: its segments
  differ only by colour, so rendered without one it is a single undifferentiated bar. Same rule the
  tray icon already records — colour alone fails for roughly eight percent of men, and a redirected
  file has none at all.
- **DO** carry an ASCII fallback keyed off `Profile.Capabilities.Unicode`, and make it three shapes
  rather than three shades (`#`, `=`, `-`) for the same reason.
- **DO** subtract one more column than seems necessary when wrapping. A line that exactly fills the
  console still costs a wrap, because the cursor has already moved on, so the available width is
  `width - indent - 1`. Getting this wrong produces a break one word from the end and reads as a
  bug in the text rather than in the arithmetic.
- **DON'T** trust a trim to survive the console. `TrimEnd` runs on the logical string; Spectre wraps
  it afterwards and re-introduces trailing whitespace when it breaks at a space. A long unbreakable
  value is worse still — the console emits the indent, a line break, and then the broken value,
  leaving a line that looks blank. Shorten such values through the middle instead.
- **DO** keep a styled span whole when it fits on a line, because the styled spans in this CLI are
  overwhelmingly commands the reader is being told to type, and `rin serve` split across a line
  break cannot be copied. **DON'T** keep one whole regardless of length: a long styled sentence then
  overflows and the console breaks it anywhere. Too long to fit is broken at a space with the style
  re-applied to each piece.
- **DON'T** wrap a whole sentence in one span and then expect it to wrap. The first attempt at the
  rule above put `[grey]…[/]` around the entire sentence, which made the sentence a single
  unbreakable unit and defeated the wrapping completely. Apply the style to each line after
  wrapping, not around the text before it.
- **DO** draw a memory bar against the **budget** rather than against the model's own total. The
  question is whether it fits, and read that way an oversized KV cache is visible before any number
  has been compared. Against the model's total it would merely restate the numbers beside it.
- **DON'T** colour a difference that is within a few per cent. `rin run` reports the measured
  allocation against the prediction, and naming a 2 % gap as a discrepancy trains the reader to
  ignore the line on the day the estimate is genuinely wrong.
- **DO** give a reporter its own `IAnsiConsole` over the `TextWriter` it was handed rather than the
  global `AnsiConsole`, or none of the above can be asserted.
- **DO** check the rules by writing the output to a file and counting. Escape bytes, trailing
  whitespace and over-width lines are all invisible on a terminal, which is exactly why they survive
  a visual review — and three defects in this layout were found that way and no other.


## The ONNX Runtime GenAI generation worker

- **DON'T** call a backend's model-independent hardware probe when the model pins a provider. A CPU
  ONNX variant and a CUDA variant share a runtime type but not a device; probing CUDA for the former
  paints its memory estimate onto a GPU the worker will never use. Ask the artifact-aware probe,
  which defaults to the ordinary probe for llama.cpp and filters ONNX candidates from
  `genai_config.json`. (`src/Rodel.Inference.Abstractions/IInferenceRuntime.cs`)
- **DO** identify a directory model by the complete file set, not its first layer. The first ONNX
  manifest layer is `added_tokens.json`, so `/ps` initially called a 306-byte tokenizer fragment the
  digest of a 2.1 GB model. Use the SHA-256 over sorted `(relative path, local digest)` pairs — the
  same identity that names its presented directory — and check every layer before `fit` or `show`.
  (`src/Rodel.Inference.Core/Store/ModelManifest.cs`)
- **DON'T** accept a GGUF load option just because ONNX shares `ModelLoadOptions`. The exported ONNX
  graph fixes context allocation, provider and cache representation; accepting `--ctx`,
  `--gpu-layers`, parallel, batch, device or KV-cache settings while ignoring them makes the plan
  describe a state the worker never entered. Refuse unsupported non-defaults before probing or
  launching. (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/OnnxGenAiRuntime.cs`)
- **DO** test a NuGet worker package by restoring it into an external application. Checking that
  `Rodel.Inference.nupkg` contained `runtimes/win-x64/native/rin-onnx-worker.exe` passed while the
  package could not restore: only the facade had been packed, and its five project-reference
  dependencies were absent. Pack every packable project, restore from that feed, and run forced
  Embedded mode; file inspection is not consumption. (`build/pack-onnx-worker.ps1`)
- **DON'T** route an entire repository to ONNX because one directory contains
  `genai_config.json`. A repository may publish both formats; only an exact variant-leaf tag selects
  ONNX, while GGUF quantization matching and the no-tag preference order keep their old meaning. If
  one tag names both, refuse it as ambiguous. (`src/Rodel.Inference.Core/Sources/ModelResolver.cs`)

- **DO** release a single-flight semaphore in an async iterator's `finally`, and remember it runs
  only when the consumer advances *past* the final `yield`. `OnnxGenAiWorker.InferAsync` holds the
  slot until the enumerator moves once more after the terminal event, so a test that awaited the
  `Completed` frame and then awaited a second request deadlocked — the second was stuck acquiring a
  slot the first still held. A normal `await foreach` always reads the `false` that runs the finally;
  a hand-driven enumerator must too.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiWorker.cs`)
- **DON'T** read a worker's stdout with a token you also cancel to drive graceful cancellation.
  `DrainAsync` reads with `CancellationToken.None` and drives cancel through a registration (send
  `cancel`, then kill the tree after a grace, which makes the read return null), so the read and the
  cancel are not the same event. The cost is that a consumer which abandons the enumerator without
  cancelling *and* without draining blocks forever in the read — supported callers always do one or
  the other.
- **DO** serialize the internal stdio protocol with `JavaScriptEncoder.UnsafeRelaxedJsonEscaping`,
  even though the frames travel only between this project's own processes. The default encoder writes
  a Chinese `text_delta` as `\u4F60\u597D`, tripling a CJK token stream one short token at a time — a
  test asserting the delta arrived readable caught it. Build a source-generated context over explicit
  options; the reflection serializer is the AOT gate's `IL2026`/`IL3050`.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiProtocol.cs`)
- **DO** construct both ends of a stdio JSON pipe with `new UTF8Encoding(false)`, never
  `Encoding.UTF8` and never the child console's default input encoding.
  `ProcessStartInfo.StandardInputEncoding = Encoding.UTF8` made the stream writer emit a byte-order
  mark before its first write, so the real worker rejected the first otherwise-valid command with
  `0xE9 is an invalid start of a value`; direct Python input worked because it wrote no preamble. And
  with only output fixed, `Console.In` decoded UTF-8 with Windows CP936: JSON punctuation survived,
  so a Chinese prompt became different valid text and the request reported success. Set
  `Console.InputEncoding` and `Console.OutputEncoding` to the same no-BOM instance. In-memory
  serializer tests cannot see bytes the process pipe adds, so pin the empty preamble and run a real
  non-ASCII frame.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiWorkerLauncher.cs`)
- **DON'T** choose the CUDA build by reading a driver version. Measured on an RTX 4090: the display
  driver reports a UMD of 13.3, but the installed toolkit is 12.9, and the CUDA 13 ONNX Runtime
  build's provider imports `cublas64_13.dll`, which is absent — so CUDA 13 fails to load and CUDA 12
  runs. A driver-version table picks the broken one. Offer `cuda13`, `cuda12`, `cpu` and let a load
  probe pick the one that comes up, moving to the next tuple on failure — the same behavioural rule
  ADR 0016 D4 already imposes for llama.cpp.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiPayloadResolver.cs`)
- **DON'T** compose a payload's native directories from asset names. Measured: the GenAI CUDA archive
  extracts to `onnxruntime-genai-0.15.0-win-x64-cuda/lib`, holding **both** `onnxruntime-genai.dll`
  and `onnxruntime-genai-cuda.dll`, while the ORT archive's `onnxruntime.dll` is in a differently
  named directory — and upstream's `-winml` GenAI asset lands in a `-cuda` directory (ADR 0022). Find
  the directories by locating the two library files, and add both to the loader search path before
  the first P/Invoke, exactly as the verified proof did.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiPayloadStore.cs`)
- **DO** treat an NVML failure as "no device budget", never as zero. WDDM exposes no per-process
  device usage, so the worker reads NVML free memory before and after `Model` construction and reports
  the positive delta; `nvml.dll` (System32, driver-shipped) can be absent or refuse, and a missing
  reading is `DeviceMemoryKnown = false`, which excludes the resident from automatic eviction while
  leaving keep-alive and explicit unload untouched. Inventing a zero would credit an eviction with
  memory the machine will not get back.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/NvmlMemory.cs`)
- **DO** cancel a GenAI generation with `Generator.SetRuntimeOption("terminate_session", "1")` set on
  the active per-request generator under a lock, and clear the shared reference under the same lock
  before disposing it — a concurrent `Dispose` from another thread is an access violation. Matches
  upstream `test/c_api_tests.cpp:936`.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiWorkerSession.cs`)
- **DON'T** believe `Microsoft.ML.OnnxRuntimeGenAI.Managed` is NativeAOT-hostile because its interop
  is `[DllImport]`. Measured with `Config`, `Model`, `Tokenizer`, `GeneratorParams`, `Generator`,
  `Sequences` and `TokenizerStream` reachable: the Server publishes clean, `rin.exe` grew to 28.38 MB,
  and the hidden `--onnx-genai-worker` entry emits a valid frame from the published binary. Same
  family as the `Microsoft.Extensions.Logging.EventLog` and ONNX Runtime managed entries above.
- **DON'T** compare two `const` strings in an MSTest assertion. Pinning the version-locked tuple with
  `Assert.AreEqual("1.28.0", OnnxGenAiPayloadTuple.OnnxRuntimeVersion)` is `MSTEST0032` — a condition
  known always true. Assert it through a computed value instead (the rendered asset name contains the
  version), which also fails for the reason the pin exists.
- **DO** add a `ProjectReference` to `Rodel.Inference.Abstractions` before writing runtime code in
  `Rodel.Inference.Runtime.OnnxRuntimeGenAI`. The project referenced only `Payloads`, so the first
  `IInferenceRuntime`/`ModelInfo` use failed with `CS0246` naming BCL-looking types — the reference,
  not a missing `using`, was the gap.
- **DON'T** `yield return` inside a `catch` in an async iterator — `CS1631`. Capture the failure into a
  local in the `catch`, then yield after the `try`/`catch`.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiWorker.cs`)
- **DON'T** ship an invented compute-buffer coefficient for the ONNX Runtime GenAI estimate. The
  first version summed `hidden_size × context × 2` and admitted in its own comment it was unmeasured —
  the exact thing ADR 0003 D1 forbids and the llama.cpp compute term was measured against three real
  loads to avoid. The transient working set of an exported ONNX graph is **unknown until measured**,
  and this project has no hardware to measure it on. Report `ComputeBufferBytes = 0` and set the new
  `MemoryEstimate.IsComplete = false` rather than pretending precision; the total is then a documented
  lower bound, not a fit decision. `SchedulerPolicy` must not evict or claim fit from an incomplete
  estimate (return the honest Load/no-plan outcome the null-hardware path uses), and `ModelFitPlanner`
  must offer no numeric remedy from one, because every remedy is a smaller number searched against a
  total known to be too low. `IsComplete` defaults to true, so the llama.cpp estimator is unchanged.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiMemoryEstimator.cs`)
- **DO** require *every* native library a payload tuple needs before calling it installed, not just
  one. `Find` accepted a directory holding either generic library; a CUDA tuple additionally needs
  `onnxruntime_providers_cuda.dll` and `onnxruntime-genai-cuda.dll`, and without them a CUDA load
  fails deep inside a real worker rather than at install. Validate completeness in the `.partial`
  staging directory *before* publish, and write the install record into staging too, so a rejected
  extraction leaves no install directory the next run mistakes for a working one.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiPayloadStore.cs`)
- **DON'T** let the probe return ready without touching native. A CPU probe that skipped loading
  reported a broken CPU payload as usable. Load the plain CPU ONNX Runtime path (which also measures
  the IR ceiling via `OnnxDeviceEnumerator.MeasureIrCeiling`) and P/Invoke the generation library
  through a safe `Utils.GetCurrentGpuDeviceId()` call, so a tuple whose `onnxruntime-genai.dll` is
  missing or built against a different ONNX Runtime is rejected in the short-lived probe rather than
  seconds into a real load.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiEpProbe.cs`)
- **DO** reject a candidate whose runtime is too old for the model's ONNX IR before constructing a
  `Model`. `StartWorkerAsync` reads the decoder's declared IR once and, for each candidate, compares
  it against the probe's measured ceiling — *the model declares ONNX IR 13, but this runtime accepts
  at most IR 11* — falling through to the next candidate and preserving every reason. The alternative
  is several seconds of loading and a failure inside the worker whose real cause only appears in its
  log. (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/OnnxGenAiRuntime.cs`)
- **DO** derive the chat capability from a non-empty `chat_template` in a `tokenizer_config.json` at
  the exact model root, and claim `Completion` always. Hard-coding `Chat | Completion` advertises a
  capability a template-less model cannot serve. And in the worker, **DON'T** catch a template failure
  and concatenate the raw message text: a model with no chat template answering a chat request is an
  explicit request failure, not a plausible-but-wrong prompt passed off as an answer.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiModelInspector.cs`)
- **DON'T** recurse to find `genai_config.json`, and **DON'T** silently omit a file whose size cannot
  be read. The directory the artifacts point at must itself be the model root — recursing into a
  subdirectory would load an arbitrary variant from a parent the caller never named — and a file
  measured by opening it (so an unreadable one is caught, not read from metadata and trusted) must
  fail the inspection, because omitting it under-counts the footprint and lets a model that does not
  fit be reported as one that does.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiModelInspector.cs`)
- **DO** transfer ownership of a worker process only on a ready frame. The startup handshake leaked
  the process and its Job handle when the caller cancelled mid-handshake, because ownership passed to
  the channel only on the happy path and cancellation propagated without killing the tree. Run the
  discard — kill the tree, dispose the process, job and stderr drain — in a `finally` on every path
  except a ready frame; a seam over the read/build/discard delegates lets this be asserted
  deterministically with fakes, no real process.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiHandshake.cs`)
- **DON'T** accumulate a worker's stderr for its whole life, and **DON'T** drop the drain task on
  success. An unbounded buffer grows without limit and an unread pipe deadlocks the child, so drain
  for the worker's lifetime into a bounded ring (a few dozen lines) and keep only a failure snippet.
  The drain task is owned by the channel and awaited after the kill, so it is never an unobserved task
  and never deadlocks.
  (`src/Rodel.Inference.Abstractions/DiagnosticTail.cs`, `src/Rodel.Inference.Abstractions/ProcessOutputDrain.cs`)
- **DON'T** scan the whole generated output for a stop sequence on every token. It is quadratic, and
  worse, emitting everything up to the current end streams the leading fragments of a stop that has
  not fully arrived — `"STOP"` arriving as `"ST"` then `"OP"` leaks `"ST"`. Withhold only the longest
  suffix that is a prefix of some stop, emit everything before it, and flush the withheld text when
  generation ends without a match — bounded by the longest stop, not by the output.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/StopSequenceScanner.cs`)
- **DO** add the CUDA toolkit `bin` to a CUDA worker's search path explicitly; the secure loader will
  not find it. `OnnxNativeLoader` calls `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`,
  which removes the broad `PATH`, and the official ONNX Runtime archive carries no CUDA toolkit DLLs —
  so the provider's imports (`cublas64_13.dll`/`cublasLt64_13.dll` for a CUDA 13 build,
  `cublas64_12.dll`/`cublasLt64_12.dll` for a CUDA 12 build) are absent from the loader's view. The
  first real RTX 4090 run failed **both** CUDA candidates with
  `OrtSessionOptionsAppendExecutionProvider_Cuda: Failed to load shared library`, while the separate
  verified proof had succeeded only because it added three directories — the ORT `lib`, the GenAI
  `lib`, and `…\CUDA\v12.9\bin`. **DON'T** restore the broad `PATH` search to fix it: that undoes the
  secure loader. Resolve the toolkit `bin` from trusted CUDA roots and pass it as an extra `--native`.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/CudaDependencyResolver.cs`)
- **DON'T** choose the CUDA toolkit by a driver version, and **DON'T** infer a toolkit major from the
  driver's UMD. The RTX 4090's display driver reports a UMD of 13.3 while only the CUDA 12.9 toolkit
  is installed, so a CUDA 13 build's `cublas64_13.dll` is nowhere present and a CUDA 12 build's
  `cublas64_12.dll` is — a driver of 13.3 does **not** imply a toolkit of 13. Read the exact library
  names the tuple's provider imports (keyed by its own toolkit major) and search for those files;
  qualify a directory only when all are present. This is the same discipline the CUDA 13-versus-12
  tuple choice already follows (ADR 0022 D14/D14b; ADR 0016 D4).
- **DO** search only trusted CUDA roots for the toolkit, and add no config knob: version-specific
  `CUDA_PATH_V*` (highest first), then `CUDA_PATH`, then the standard
  `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*` installs (bounded and filtered to `v*`).
  Adding every `PATH` directory would defeat the secure loader, and a knob is a second answer to a
  question the environment already answers.
- **DO** refuse a CUDA candidate whose toolkit is missing **before** spawning the worker, naming the
  required libraries and any different-major toolkit that is present. It turns
  `Failed to load shared library` into *the CUDA 13 build imports `cublas64_13.dll`, and only
  `cublas64_12.dll` is installed*, and it keeps the runtime's candidate fallback intact — CUDA 13 is
  rejected with a diagnosis, CUDA 12 loads. **DON'T** fold the toolkit directory into the payload's
  native-directory set or its install record: it is a launch argument only, so completeness and
  integrity checks stay about the archive alone.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Worker/OnnxGenAiWorkerLauncher.cs`)

## Making an ONNX model a product, not just a worker

- **DON'T** infer a model's backend from a file extension at load time. A directory of ONNX files
  and a GGUF file are not reliably distinguishable by inspection, and a wrong guess is a load failure
  with nothing pointing at the cause. Record an explicit `Format` on the manifest, and make a manifest
  written before the field existed deserialize as GGUF with unchanged behaviour — it has no `format`
  key and every such manifest *is* GGUF, so the default is correct rather than a guess.
  (`src/Rodel.Inference.Core/Store/ModelManifest.cs`)
- **DO** read the Hugging Face tree at the **immutable commit**, not at `main`. The tree endpoint
  defaults to the mutable branch, and a non-LFS file's Git blob `oid` only describes fixed content if
  it was read at a fixed revision — the same revision the download URLs already pin. Reading `main`
  makes the manifest claim a revision whose files a later push could change.
  (`src/Rodel.Inference.Core/Sources/HuggingFaceSource.cs`)
- **DON'T** put a SHA-1 into a blob path. A GGUF weights file is LFS-backed and carries a content
  SHA-256, but the small files an ONNX variant is made of (`genai_config.json`, the tokenizer, an
  inert `.py`) are ordinary Git blobs, and Hugging Face publishes only their Git object id. Verify
  that id exactly as Git computes it — `SHA1("blob {size}\0" + bytes)`, from the TLS-authenticated
  tree API — then **re-hash to SHA-256** and store under that. The store addresses by SHA-256
  throughout; the SHA-1 is recorded only as `ModelLayer.SourceDigest` provenance. SHA-1 for a Git
  object id is not a security use, but it still trips `CA5350`, so suppress it locally with the
  reason. (`src/Rodel.Inference.Core/Store/BlobStore.cs`)
- **DON'T** reuse `SplitModel` for an ONNX model. A split GGUF is a flat set of shards named by
  position; an ONNX model is a *tree* addressed by relative paths inside the directory the backend is
  handed. Give it its own presentation (`ModelDirectory`), lay each blob out under its exact relative
  path, and derive the presented directory's identity from the **whole file set** — the sorted set of
  (relative path, local digest) — not the config alone, or two variants with an identical
  `genai_config.json` but different weights collide.
  (`src/Rodel.Inference.Core/Store/ModelDirectory.cs`)
- **DO** validate every remote relative path against traversal, drive letters, rooted paths and empty
  segments before it touches disk, and confirm the resolved full path stays inside the presented
  directory. A registry-supplied path is attacker-influenced on a path-building code path.
- **DON'T** materialize a presented directory at load time. It is a write, and a Windows service runs
  as `LocalService` with a read-only model store by design (ADR 0009), so materializing must happen
  at pull time — the same rule `SplitModel` follows.
- **DON'T** choose an ONNX variant. A repository declares itself ONNX by carrying one or more
  `genai_config.json` files (a GGUF repository never does, which is what routes between them and
  leaves GGUF quantization selection byte-for-byte unchanged). Name the variant by the existing
  reference **tag** = the variant's leaf directory, and with several variants and no tag, **refuse**
  and list the leaves — never pick on hardware or popularity, the same stance a short name takes.
  Carry the variant as its own typed shape on `ModelResolution`, not by overloading the GGUF
  shard/projector fields. (`src/Rodel.Inference.Core/Sources/ModelResolver.cs`)
- **DO** treat the provider named in `genai_config.json` as a **requirement**. A `cuda` model may use
  the CUDA tuples only and must **never** fall through to the CPU tuple — that is the silently-slower
  failure Foundry Local [#792](https://github.com/microsoft/Foundry-Local/issues/792) and ollama
  [#14258](https://github.com/ollama/ollama/issues/14258) both record. A vendor NPU provider (`dml`,
  `qnn`, `VitisAI`, `OpenVINO`) is refused **before any payload is fetched**, naming the hardware that
  still needs validation — NPU detection stays, NPU inference does not, and an NPU model is never
  silently downgraded to CUDA or the CPU.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/GenAi/OnnxGenAiProviderPolicy.cs`)
- **DON'T** print a fits / does-not-fit verdict or a numeric remedy from an ONNX estimate. The compute
  working set is not priced, so the estimate is a documented lower bound (`IsComplete = false`), and a
  floor cannot support a verdict — `rin fit` and `rin run` label it a lower bound and let the worker
  place what it can. Guard the measured-vs-predicted difference on `IsComplete` too, or an incomplete
  floor reads as a wildly wrong prediction.
  (`src/Rodel.Inference.Server/Commands/FitCommand.cs`, `RunCommand.cs`)
- **DO** carry the runtime id in the scheduler's reuse and failure keys once one scheduler spans two
  backends. Two backends must never reuse or be confused for each other's worker, and a resident has
  to record its `Backend` for `/ps` to stay explainable. One resident table across both keeps
  keep-alive, unload and cross-backend eviction coherent; canonical `CUDA0` is the same single GPU in
  this slice. (`src/Rodel.Inference.Core/Scheduling/ModelScheduler.cs`)
- **DON'T** select the runtime by format at the point of use and then inspect an ONNX directory with
  the GGUF parser. The daemon's media/embedding/rerank refusals ran `LlamaCppRuntime.InspectModelAsync`
  on `model.Artifacts`; on an ONNX directory that throws `GgufFormatException` and turns a clean
  "backend does not support this" into a 500. Refuse an ONNX model for embeddings/reranking/media
  **before** the inspect, from `model.Artifacts.Format`.
  (`src/Rodel.Inference.Server/Protocols/ControlPlane.Inference.cs`)
- **DON'T** use `OnnxGenAiWorkerLaunch.ForCurrentExecutable()` for an Embedded engine. It relaunches
  the *current* process, which in a NuGet consumer's application is the consumer's own program with a
  hidden switch it knows nothing about — the `ProcessPath`-is-`dotnet` trap `ProbeCommand` documents,
  aimed at the wrong process. Ship the worker as a **third executable** (`rin-onnx-worker`), locate it
  from the resolved package assets (beside the app, or `runtimes/<rid>/native/`), never from `PATH`,
  and only let `rin.exe` — whose `Program` routes the worker switch — fall back to self-hosting.
  (`src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/OnnxGenAiWorkerLocator.cs`)
- **DON'T** resolve the consumer's worker launch by throwing at session construction. An Embedded
  session is built before any ONNX model is loaded, so a missing worker must not fail a GGUF-only
  session — point the launch at where the worker is expected and let it fail at *launch*, naming the
  file, only when an ONNX model is actually loaded.
- **DON'T** try to build a NativeAOT worker inside another project's `dotnet publish` or `dotnet
  pack`. It is structurally unsafe. Publish the worker separately and inject its path through an
  MSBuild property (`$(RinOnnxWorkerBinary)`): the Server publish copies it beside `rin.exe` and the
  facade package packs it under `runtimes/win-x64/native/`, both no-ops when the property is unset so
  the ordinary cross-platform build and dev-time pack stay green. Drive and verify the flow with a
  Windows-only script; commit no binary.
  (`build/pack-onnx-worker.ps1`)
- **DON'T** add a second constructor overload with an optional parameter beside an existing one. The
  public-API analyzer rejects it: `RS0026` forbids two overloads with optional parameters, and
  `RS0027` requires the optional-parameter overload to have the most parameters. Make **every**
  overload non-optional and delegate the short one to the long one — `ModelScheduler(runtime)` calls
  `ModelScheduler(runtime, TimeProvider)`.
  (`src/Rodel.Inference.Core/Scheduling/ModelScheduler.cs`)

## An audio.cpp speech worker

- **DON'T** treat a GGUF extension as a backend decision. audio.cpp says explicitly that its GGUF
  carries an audio.cpp package spec and “is not a universal adapter for arbitrary llama.cpp or
  whisper.cpp GGUF files”; the same container can name different execution graphs. Record the
  backend-specific artifact format and family in the manifest.
  ([audio.cpp GGUF documentation](https://github.com/0xShug0/audio.cpp/blob/238ab6a9e321c17de8e120559f57efeedaeb1345/docs/gguf.md))
- **DO** identify a directory model from its immutable structured config after its complete file
  shape matches. Qwen3-TTS and another Qwen audio model can publish the same generic
  `config.json`/Safetensors names; the `model_type` is the answer, while a repository name is
  publisher-controlled prose. Bound that config read before allocating against it.
  (`src/Rodel.Inference.Core/Sources/ModelResolver.cs`)
- **DO** send ordinary audio.cpp JSON routes with a length-delimited `StringContent`, never
  `JsonContent`. Measured against the real `release-0.5.1` worker: `JsonContent` used a chunked body,
  audio.cpp collected no bytes for that route, and the first synthesis failed with
  `failed to parse json at byte 0`; pre-serialization set `Content-Length` and the same request
  generated a WAV. Pin the header in a test.
  (`src/Rodel.Inference.Runtime.AudioCpp/AudioCppWorker.cs`,
  [upstream HTTP reader](https://github.com/0xShug0/audio.cpp/blob/238ab6a9e321c17de8e120559f57efeedaeb1345/app/server/http.cpp))
- **DON'T** abandon a cancelled audio.cpp request. Upstream cannot cancel a native inference call,
  so closing the response leaves the GPU running; cancellation means killing the worker tree and
  loading a fresh worker next time. This is the same process-exit conclusion reached for ONNX and
  llama.cpp unload.
- **DO** preserve an existing format's serialized root and presentation directory when extracting a
  shared directory helper. Replacing `onnxRoot` with a generic field and moving `models/onnx/` made
  every previously pulled ONNX model resolve to a directory that did not exist and left the old
  presentation behind. Share the algorithm, not persisted names.
- **DO** make the worker identity unguessable and verify it after readiness. audio.cpp has no bearer
  token option in `release-0.5.1`; a random 256-bit model id checked through both `/health` and
  `/v1/models` prevents a process that wins the reserve/start port race from impersonating the
  worker. The unpublished loopback port is still not a separately authenticated trust boundary, and
  must never be exposed beyond loopback.
- **DON'T** claim Qwen3-TTS quality from an ASR transcript alone. audio.cpp records F16 and Q8 output
  as “ASR match, drift”; a recognisable sentence says nothing about speaker similarity, emotion or
  prosody. The first Rodel path consumes the official Safetensors weights unchanged, and each future
  quantized package needs its own listening and similarity gate.
  ([audio.cpp GGUF matrix](https://github.com/0xShug0/audio.cpp/blob/238ab6a9e321c17de8e120559f57efeedaeb1345/docs/gguf.md))
- **DON'T** advertise `rin run` after pulling a speech model. The command is a chat loop and will
  refuse it; the executable frontend is `rin speak`. A generic pull outcome still must not invent a
  command that omits variant-required input — Base needs a reference WAV, CustomVoice a speaker and
  VoiceDesign instructions — because a recommendation that fails is worse than no recommendation.
- **DO** keep text normalization in the model-family acceptance gate. audio.cpp's IndexTTS2 path
  pronounced English numbers and Chinese percentages/fractions incorrectly until callers
  preprocessed with WeText, and the maintainer explicitly called a complete port a separate project
  ([audio.cpp #99](https://github.com/0xShug0/audio.cpp/issues/99)). A native graph producing audio
  is not yet a language-correct TTS backend.
- **DO** publish a synthesized WAV atomically. Write a temporary sibling and replace the destination
  only after the complete file exists, so a failed synthesis cannot destroy yesterday's usable
  output and a watcher never sees a partial RIFF. audio.cpp
  [#21](https://github.com/0xShug0/audio.cpp/issues/21) records the same need to expose each complete
  result rather than hold or partially publish a batch.
  (`src/Rodel.Inference.Server/Commands/SpeakCommand.cs`)
- **DON'T** play synthesized audio implicitly. `rin speak` can be scripted even when its output is a
  terminal, and launching a GUI player is a side effect unrelated to producing the requested file;
  only explicit `--play` does it.
- **DO** keep visible progress through the first speech request and report audio duration, wall time
  and RTF afterwards. CUDA graph warm-up alone measured 68–105 seconds in audio.cpp
  [#101](https://github.com/0xShug0/audio.cpp/issues/101), while
  [#169](https://github.com/0xShug0/audio.cpp/issues/169) asks for exactly these performance facts;
  silence reads as a hung command and wall time alone cannot distinguish useful work from overhead.
- **DO** expose the reference transcript and sampling controls rather than pretending voice cloning
  has one deterministic quality. audio.cpp [#67](https://github.com/0xShug0/audio.cpp/issues/67)
  measured seed and sampler changes altering Qwen output, and an inaccurate transcript produced
  robotic or distorted speech.
- **DO** validate a speech sampler against the model-family parser before launching its worker.
  Qwen3-TTS reads `seed` with `parse_u32_option` and throws from the sampler when temperature is not
  positive; accepting the canonical `ulong` range or zero temperature in the CLI pays the full model
  load before reporting a request error. Top-k zero is valid and disables that cutoff, so a generic
  "positive numbers only" rule is wrong in the other direction. Read the maximum speech-token count
  from the model's bounded `generation_config.json`; the official models currently say 8192, but
  compiling that number in would turn model metadata into stale code.
  (`src/Rodel.Inference.Runtime.AudioCpp/AudioCppSpeechRequestPolicy.cs`,
  [session parser](https://github.com/0xShug0/audio.cpp/blob/238ab6a9e321c17de8e120559f57efeedaeb1345/src/models/qwen3_tts/session.cpp),
  [sampler](https://github.com/0xShug0/audio.cpp/blob/238ab6a9e321c17de8e120559f57efeedaeb1345/src/models/qwen3_tts/talker.cpp))
- **DO** compare a model reference with an omitted tag as the same model as its stored `:latest`
  form. Pull canonicalizes the manifest reference, so literal string equality made a model the CLI
  had just pulled appear unavailable and forced the wrong placement.
  (`src/Rodel.Inference/Engine/InferenceEngine.cs`)
- **DON'T** make a request-scoped reference WAV into a persisted named voice in the worker. It would
  add ownership, overwrite and multi-user rules that inference does not need; audio.cpp
  [#173](https://github.com/0xShug0/audio.cpp/issues/173) records those as frontend concerns.
- **DON'T** treat one verified archive as a verified audio.cpp CUDA payload after release 0.6.
  Upstream split it into a profile archive and `audiocpp-windows-cuda-runtime.zip`; the server can
  be present while `cublas64_13.dll` is absent. Verify both assets independently, extract them
  while allowing only the two archives' known root `README.md` collision; every executable or DLL
  collision still rejects. Record both and publish once.
  (`src/Rodel.Inference.Runtime.AudioCpp/AudioCppPayloadStore.cs`)
- **DON'T** ship a derivative model as a lone GGUF. The Chinese-governing bilibili Model Use
  License defines quantization as a derivative and requires every distributed copy to retain the
  license and a no-endorsement/no-warranty disclaimer. Put LICENSE, NOTICE and immutable source and
  converter commits in the package, require explicit acceptance before acquisition, and keep that
  acceptance in the manifest. The governing commercial threshold is RMB 100 million annual
  revenue, not the conflicting RMB 1 billion in the English translation.
- **DO** distribute the governing language, not only its translation, and preserve embedded-weight
  licenses too. The official HF `LICENSE` is English and says its absent Chinese version controls;
  `LICENSE_ZH.txt` at the immutable source commit is the actual RMB 100 million agreement.
  Standalone IndexTTS also embeds Wav2Vec2-BERT, CAMPPlus, BigVGAN, Qwen and Amphion/MaskGCT
  components, so their MIT/Apache-2.0 materials are required package layers, not README links.
- **DO** verify the exact IndexTTS config commit rather than repeating an issue report as a current
  fact. [index-tts #739](https://github.com/index-tts/index-tts/issues/739) and
  [#763](https://github.com/index-tts/index-tts/issues/763) report version/config disagreement, but
  the immutable HF commit used here (`c39ce5b`) measures as `version: 2.5`. The converter still
  normalizes its staged copy, and Rodel carries family, variant, model path, precision and digest in
  a bounded package sidecar checked against the immutable Hub tree.
- **DO** make language explicit for IndexTTS 2.5. audio.cpp's `auto` distinguishes Han from
  non-Han only, so Japanese, Spanish and Arabic silently become English routing. Accept exactly
  `zh`, `en`, `ja`, `es` or `ar` before loading the model.
- **DO** refuse numeric notation on IndexTTS 2.5 until a portable normalizer exists. audio.cpp
  [#99](https://github.com/0xShug0/audio.cpp/issues/99) measured percentages, fractions, dates and
  English numbers producing wrong speech and found WeText preprocessing fixed every case. A clear
  request error telling the caller to spell the number out is better than a valid WAV saying the
  wrong thing.
- **DON'T** apply one sampler range to every speech family. Qwen accepts top-k zero as “disabled”;
  IndexTTS rejects zero for both top-k and top-p. The family policy has to run before scheduler
  acquisition so a malformed request never pays an eight-gigabyte load.
- **DON'T** send a field a family does not consume. Qwen Base uses a reference transcript while
  IndexTTS 2.5 does not; accepting `--reference-text` for both makes a user believe it improved
  cloning when it was ignored. Reject it for IndexTTS, and map `--instructions` explicitly to
  `emotion_text` rather than audio.cpp's unrelated generic `instruction` option.
- **DON'T** call a recognisable IndexTTS sentence a parity result. audio.cpp
  [#99](https://github.com/0xShug0/audio.cpp/issues/99) has concrete Chinese and English
  normalization failures, PR [#210](https://github.com/0xShug0/audio.cpp/pull/210) leaves Japanese
  repetition-penalty ordering unresolved, and official
  [#759](https://github.com/index-tts/index-tts/issues/759) reports weaker timbre, emotion and
  prosody than 2.0. Gate with ASR, speaker similarity, emotion, long text and listening.
- **DO** assert the serialized worker options, not only the canonical language. The first IndexTTS
  implementation required `--language` locally but sent it only at the generic top level; audio.cpp
  reads `options.language`, so ja/es/ar silently took auto routing. After carrying it explicitly,
  independent large-v3-turbo ASR measured zh/en/es at 1.000, ar at 0.947 and ja at 0.909.
  (`src/Rodel.Inference.Runtime.AudioCpp/AudioCppWorker.cs`)
- **DON'T** admit an audio.cpp family that requires unbundled external GPL-3.0 runtime libraries on
  clean Windows. Measured against live `audio.cpp v0.9.9`: `kokoro_tts` downloads and loads cleanly
  then returns HTTP 500 (`Could not load eSpeak-ng`) because upstream omits GPL-3.0 `eSpeak-ng` from
  standard Windows release archives. Only self-contained zero-external-dependency families
  (`qwen3_tts`, `index_tts2`, `cosyvoice3`, `voxcpm2`) are admitted out of the box; others are
  refused at pull time after reading `audiocpp.model_spec.family` from a bounded 64 KiB GGUF prefix.
  (`src/Rodel.Inference.Abstractions/AudioCppGgufHeader.cs`,
  `src/Rodel.Inference.Core/Sources/ModelResolver.cs`,
  [audio.cpp eSpeak-ng guide](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/espeak_phonemizer.md))
- **DON'T** trust `tags` alone for Hugging Face `base_model` provenance on multi-model monorepos.
  Live `audio-cpp/audio.cpp-gguf` returned only `base_model:ACE-Music/Ace-Step1.5` and
  `base_model:quantized:ACE-Music/Ace-Step1.5` in `tags` while listing 93 distinct bases in
  `cardData.base_model`; returning early from `tags` misattributed `ACE-Music/Ace-Step1.5` to every
  speech model in the repo. Reconcile both `tags` and `cardData.base_model` before accepting a sole
  base.
  (`src/Rodel.Inference.Core/Sources/HuggingFaceSource.cs`)
