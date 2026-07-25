---
applyTo: "**"
---

# Pitfalls & gotchas (Rodel.Inference) — DO / DON'T

A living checklist of hard-won, easy-to-repeat mistakes, written as terse assertions. The point is
to **not step on the same pit twice**. Whenever a gotcha costs real time, add a **DO** or **DON'T**
plus a one-line *why* (and a file citation if it lives in the code). Promote a real design rule to
an ADR (`docs/decisions/`), and leave the verification loop in `verification.instructions.md`.

## Build & tooling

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

## C# language

- **DON'T** give a nested record a positional parameter whose name equals the record's own type
  name (`record Text(string Text)`, `record Grammar(string Grammar)`). It fails with `CS8866`
  because the generated property collides with the type. Name the parameter for its role
  (`Value`, `Gbnf`). (`src/Rodel.Inference.Abstractions/InferenceRequest.cs`)

## Analyzers

- **DO** scope analyzer relaxations with a folder-level `.editorconfig` rather than a project
  property. `CA1707` (no underscores in member names) fights the `Method_Scenario` test-naming
  convention, so it is disabled in `tests/.editorconfig` only — production code keeps the rule.

## Native worker supervision

- **DON'T** load a native inference library into the control-plane process. This is an architectural
  red line, not a preference: an access violation, a native assertion or a driver fault in the
  inference kernel terminates the whole service. See ADR 0001 D2.
- **DO** kill a worker as a whole **process tree**. `llama-server` can spawn helpers, and terminating
  only the direct child leaves orphans holding VRAM.

## Protocol compatibility

- **DON'T** return OpenAI SSE from an Ollama-native route. `/api/chat` and `/api/generate` use
  **NDJSON** framing; a client that hardcodes Ollama will not parse `data: `-prefixed frames.
- **DO** stream tool-call arguments as incremental fragments. OpenAI-compatible clients expect
  successive `function.arguments` deltas; buffering the whole call and emitting it once is a common
  source of silent incompatibility.

## Model store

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
- **DON'T** interpolate a digest into a filesystem path without validating it first. A digest is
  attacker-influenced input when it comes from a remote manifest; only exactly `sha256` plus 64 hex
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
- **DO** create the blob directory before `File.Move`. `GetBlobPath` composes a path but does not
  create it, so publishing the very first blob otherwise fails with `DirectoryNotFoundException`
  from inside `MoveFile`, which reads like a path-construction bug rather than a missing `mkdir`.
- **DON'T** store a mutable model name without the immutable digest it resolved to. A tag can be
  repointed upstream, so a record keeping only the name cannot describe what actually ran.
