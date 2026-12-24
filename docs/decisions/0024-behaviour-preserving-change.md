# ADR 0024 — What a refactor may not change is written down as a test

**Status.** Accepted.
**Date.** 2026-07-29.
**Scope.** The standing rules for a behaviour-preserving change to this repository: what evidence
makes something removable, and which surfaces have to fail a build when they move.

---

## Context

This repository is 27k lines across eight projects with 938 green tests, a build at 0 warnings and
0 errors with analyzers at error severity, and a NativeAOT publish gate. It is also, by this point,
twenty-three ADRs of accumulated reasons why something that looks redundant is not: explicit nulls
that a client requires, two error paths whose remedies are opposite, three protocol translators that
are duplicated on purpose.

That combination makes a tidying pass unusually dangerous. The obvious tools are wrong here:

- **Reference counting.** A cross-assembly reference graph built by scanning IL — not by grepping
  names — reported **1123** members in production assemblies with no caller anywhere. After
  accounting for four ways a member is reached without an ordinary call, the real figure was
  **103**. The four are: a `const` or enum member, which compiles to a literal load so no `ldsfld`
  ever names it; a static constructor, which the CLR calls; a method implementing an interface or
  overriding a base type declared **outside** these assemblies, which DI, the logging framework,
  ASP.NET and `System.Text.Json` dispatch; and a delegate's `Invoke`/`BeginInvoke`. An auditor who
  does not subtract those is reading noise at a ratio of ten to one, and the first thing they will
  delete is a live constant.
- **The analyzer set.** `AnalysisMode=All` is silently a no-op here, because `AnalysisLevel` carries
  a mode suffix that overrides it; the knob is `-p:AnalysisLevel=latest-All`. With it, the whole
  repository reports exactly **one** dead-conditional warning — and that one is a false positive
  (below).
- **The test suite.** 938 tests pass whether or not a route was dropped, an option renamed, a public
  member removed, a log event renumbered, or a flag added to every worker's command line. None of
  those surfaces was pinned by anything.

Upstream has run this experiment already. llama.cpp split its 4000-line `tools/server/server.cpp`
into `server-http`, `server-context`, `server-task` and `server-queue` in **one commit**
([#17216](https://github.com/ggml-org/llama.cpp/pull/17216), `0de8878`) with no tests added, and
needed a fix the next day ([#17348](https://github.com/ggml-org/llama.cpp/pull/17348)) for a symbol
left behind in a conditional branch. An earlier internal restructuring dropped a field from the
`/props` response ([#10705](https://github.com/ggml-org/llama.cpp/issues/10705)) because no test
asserted it had to be there. ollama has never split `routes.go` at all, and an endpoint that stopped
answering ([#3053](https://github.com/ollama/ollama/issues/3053)) was found by a user. **Neither
project has a test that enumerates its routes**, a wire-format golden file, or an API snapshot.

## Decision

### D1. Evidence for removal comes in three classes, and only the first is self-sufficient

- **Class 1 — a root-free local implementation.** Private or internal, no production caller, and not
  reached by any of: an interface implementation or override, a constructor activated through DI, a
  member rooted by a source-generated `JsonSerializerContext`, a `[LoggerMessage]` partial, a
  minimal-API handler, an `[UnmanagedCallersOnly]` target, reflection, or configuration binding.
  Removable on the evidence.
- **Class 2 — a test seam or a generated or native root.** No ordinary caller and alive anyway.
  Requires judgment, and the finding has to name the root.
- **Class 3 — a package, wire, CLI or route contract.** Never removable from in-repository reference
  evidence. **Six** projects here are `IsPackable=true` — `Abstractions`, `Core`, `Payloads`,
  `Runtime.LlamaCpp`, `Runtime.OnnxRuntimeGenAI` and `Rodel.Inference` — and `Core` alone publishes
  722 public members. A public member with no caller here may be the entire point of the package.

`docs/source-tree.md` describes only two of those six as consumer-facing, which is what makes this
worth stating: the other four are shipped just as publicly.

### D2. A public API is a text file, and changing it is a deliberate edit

Every packable project carries `PublicAPI.Shipped.txt` and `PublicAPI.Unshipped.txt`, checked by
`Microsoft.CodeAnalysis.PublicApiAnalyzers`. Under this repository's `TreatWarningsAsErrors`, RS0016
(an undeclared symbol) and RS0017 (a declared symbol that no longer exists) are **errors**, so a
removal, a rename, an accessibility change, a default-value change or a nullability change fails the
build rather than reaching a consumer.

Chosen over a reflection-built snapshot compared in a test, because the analyzer runs inside the gate
that already exists, records nullability and default values that reflection loses, and produces a
diff a reviewer can read. It is wired from `Directory.Build.targets` rather than each project file —
`IsPackable` is set after `Directory.Build.props` is imported, so the condition can only be evaluated
at the bottom.

Two things followed immediately from turning it on, and both are the point:

- `ModelIndexJsonContext` was the only **public** `JsonSerializerContext` of thirteen in the
  repository, so twenty-four generated members were part of `Core`'s package surface. It is now
  `internal`, like its twelve siblings. What crosses the assembly boundary is `ModelIndexJson.Write`,
  a `JsonTypeInfo<T>` that says nothing about how it was produced.
- `ModelLoadException(InferenceError, Exception? = null)` is RS0027: an optional parameter on a type
  that also carries wider overloads bakes the default into every caller's compiled code. It is now
  two overloads, which is additive and what the BCL's own exception constructors do.

### D3. Five surfaces fail a build when they move

Each of these was unpinned, and each is a thing a refactor changes without any test noticing.

| Surface | What now fails | Why it is a contract |
|---|---|---|
| Public API of the six packages | `RS0016`/`RS0017` at build | A consumer binds to it |
| The daemon's route table, in order | `ControlPlaneRouteTests` | ollama [#3053](https://github.com/ollama/ollama/issues/3053); a catch-all registered before its list endpoint swallows it |
| Authentication, both spellings, both envelopes | `ControlPlaneRouteTests` | The Anthropic SDKs send only `x-api-key`, and branch on an outer `type` the OpenAI envelope does not have |
| The complete `llama-server` command line | `LlamaServerArgumentsTests` | A substring assertion cannot see a flag that was **added**, and a new default changes every worker on every machine |
| Every log event's number, level and field names | `LogCatalogueTests` | An id is what a runbook, an ETW query or an Event Log filter selects on |
| Every canonical event reaching all three surfaces | `CanonicalEventCoverageTests` | A new variant no translator handles is dropped with no error |

The catalogue and the event vocabulary are **closed sets** asserted by reflection, so adding a log
event or an `InferenceEvent` variant fails until it has been considered. That is how a
declared-but-never-called log event becomes visible at all.

### D4. What is pinned is the machine-readable part, not the prose

Log message templates, option descriptions and help text are **not** pinned: rewording them helps a
reader and breaks nobody. What is pinned is the event number, the level, the structured field names,
the option names, the aliases and the default values.

Similarly the command surface snapshot omits `--help` and `--version`, which the parser adds to every
command and which say nothing about this repository.

### D5. A gate that has not been seen to fail is not a gate

Each of the five was demonstrated to fail before being accepted. Adding a public type to
`Abstractions` produced `RS0016` naming it; and three of the new tests failed on first run against
assumptions that turned out to be wrong — the OpenAI unauthorized envelope reports
`authentication_error` and not `invalid_request_error`, the worker command line passes `--model`
rather than a positional argument and places `--mmproj` before `--ctx-size`, and the `config` command
has one subcommand rather than three. Those corrections are the argument for writing the pin before
the refactor rather than after it.

## Consequences

- The everyday gate grows by one analyzer and 2166 lines of API declaration across twelve files. The
  analyzer carries `PrivateAssets=all`, so no consumer acquires a dependency.
- Adding a public member to a package is now a two-file change. That is the intended cost.
- A dead `[LoggerMessage]` and a dead error-envelope overload are now visible in a test rather than
  only in a reference graph, which is what makes removing them reviewable.

## What this ADR deliberately does not do

- **No benchmark project.** Across the whole repository exactly one candidate survived the test
  "name the two implementations this number would choose between" — a `stackalloc` in the GGUF
  header reader — and its own analysis says the path is I/O-dominated and the answer is probably
  "no change". Adding BenchmarkDotNet would also require `InternalsVisibleTo` in six shipping
  assemblies, and `.slnx` has no solution-filter support before .NET 11, so the project would either
  join the everyday Debug build where BenchmarkDotNet refuses to run, or sit outside the solution
  entirely. When a number is wanted, this repository already has a practice: measure once and record
  it in an ADR, as the 16 MB GGUF prefix was.
- **No audit report in the repository.** An inventory goes stale the day it is written. The
  conclusions are here; the individual items are in the pull requests that act on them.
- **No merging of the three protocol translators.** ADR 0005 and ADR 0007 already decided this, and
  the duplication between them has produced no divergence.
