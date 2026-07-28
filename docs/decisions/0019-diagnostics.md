# ADR 0019 — Both log channels were already wired; nothing was speaking

**Status.** Accepted.
**Date.** 2026-07-28.
**Scope.** Daemon diagnostics: what the control plane and the backend report, where it is written,
and how a worker that escaped its job object becomes visible.

---

## Context

The daemon produced no diagnostics of any kind. Verified before starting: **zero** uses of
`ILogger`, `EventLog`, `EventSource` or `System.Diagnostics.Tracing` anywhere in `src/`. The only
logging code in the repository was `builder.Logging.SetMinimumLevel(LogLevel.Warning)` — a level set
on a source that never spoke.

That matters most in the deployment this project went out of its way to support. A Windows service
runs in session 0 where nothing reads the console, so **every failure after startup was invisible**:
a user had nothing to look at and nothing to send.

The obvious design — "add a logging stack" — turned out to be wrong, and four measurements are why.

| Measured | Result |
|---|---|
| AOT baseline | 22,601,728 bytes |
| `AddEventLog()` binary cost | **+0 bytes** |
| `AddEventLog()` under NativeAOT at run time | **works** — the entry appeared in the Windows Application log |
| An unregistered event source | entries are attributed to `.NET Runtime`, not `rin` |
| `AddEventSourceLogger()` (ETW) | **+43,520 bytes** (+42.5 KB) |
| ETW under NativeAOT | **works** — `dotnet-trace` captured the message text out of the published binary |
| Console provider | already present, from `WebApplication.CreateSlimBuilder` |

`AddEventLog()` costs nothing because `AddWindowsService()` already calls it — confirmed in
`dotnet/runtime`'s `WindowsServiceLifetimeHostBuilderExtensions.AddWindowsServiceLifetime`, which
does `logging.AddEventLog()` whenever `WindowsServiceHelpers.IsWindowsService()`.

So the problem was never missing infrastructure. **Two channels were wired to a silent source.**

Two of those measurements contradict what the research said. The prevailing account is that
`Microsoft.Extensions.Logging.EventLog` is NativeAOT-fatal and that `EventSource` costs about a
megabyte behind an opt-in feature switch. Neither held on .NET 10 here.

---

## Decisions

### D1. Give the existing channels something to say, and add only the one that was missing

Console and the Windows event log stay exactly as the framework wires them. What is added is a
**rolling file**, a minimum level of `Information`, and log events worth reading.

**Rationale.** The file is the channel a user can send. The console dies with the terminal; the event
log is awkward to export and, before the source is registered, is filed under `.NET Runtime`. It is
also the only channel that exists identically in all three hosts — service, foreground and embedded.

The file provider is written here rather than taken as a dependency: `Microsoft.Extensions.Logging`
has no file provider, and none of ZLogger, Serilog.Sinks.File or NReco.Logging.File declares
NativeAOT support for this target framework. Two hundred lines against a package to re-verify on
every upgrade is the better trade.

Registering it as an `ILoggerProvider` rather than logging directly is what makes the *framework's*
messages land in the file — Kestrel's bind failures and unhandled request exceptions are exactly
what a support ticket needs, and the daemon does not write those itself.

### D2. Two files, because two accounts write them

A service logs to `%ProgramData%\Rodel.Inference\logs\`; a foreground or embedded run logs to
`%LOCALAPPDATA%`. `rin doctor` prints both and marks each.

**Rationale.** A service's own `%LOCALAPPDATA%` resolves under `C:\Windows\ServiceProfiles`, which is
the same reason the discovery note moved to `%ProgramData%` in ADR 0009 — and the log has the same
audience, somebody who has to find it and send it. One shared file would be worse than two: LM
Studio [#69](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/69) is every account on a
machine writing to one path, where the first to start owns the file and the rest fail silently.

`doctor` printing both is not hedging. It always runs as the user, so printing only its own path
would point at the wrong file precisely when the service is the thing being diagnosed.

### D3. Capped at 8 MB and five generations, and appended rather than truncated

**Rationale.** Both upstream behaviours are failure modes in opposite directions. ollama rolls only
when the server restarts, and says so in its own source (`// TODO consider rotation based on size or
time, not just every server invocation`), so a daemon left up for a month has one arbitrarily large
file. llama.cpp opens its log with `"w"` at every start (`common/log.cpp`), which throws away the run
that just crashed — the one run anybody wants.

A write failure is swallowed and reported, never thrown. A daemon that will not run because it cannot
keep a diary is worse than one that runs and says so; ollama
[#2147](https://github.com/ollama/ollama/issues/2147) is a service that crash-looped 151 times over a
directory it could not create.

Writes are synchronous and flushed under a lock. A background drain would be faster and would lose the
last lines before a crash, which is the one moment the file exists for.

### D4. ETW through the built-in provider, not a bespoke `EventSource`

One line — `AddEventSourceLogger()` — measured at 42.5 KB and verified with `dotnet-trace` against the
published NativeAOT binary.

**Rationale.** The built-in provider already carries every `ILogger` message, so a custom
`EventSource` would be a second name for the same events plus a GUID nobody knows. It also emits
nothing until a session subscribes, so the cost when unused is the 42.5 KB and no more.

### D5. Register the event source at install, and treat failing to as cosmetic

**Rationale.** Measured: without the registration the framework falls back to a generic source and
every entry is attributed to `.NET Runtime` — present and readable, but impossible to filter for. The
key is under `HKLM`, and `rin service install` is the only elevated moment this product has. It is
removed at uninstall, because a stale source offers a filter for something that can no longer write.

Failing to register is reported and not fatal: the entries still arrive.

### D6. A worker that was not enrolled in its job object says so

`ProcessJob.Create()` and `Assign()` returned a null and a bool that **both call sites discarded**. A
worker with no job holding it was indistinguishable from a protected one.

**Rationale.** This is the failure mode ADR 0012 records for payload verification, in a second place:
a guarantee that cannot be observed can stop applying without anyone noticing. Both now return the
reason, and the reason is logged as a warning naming the process and the Win32 error.

Worth recording alongside it: ollama uses **no job object at all** for its inference workers
(`llm/llama_server.go` is a bare `cmd.Start()` and `cmd.Process.Kill()`), while using one correctly
elsewhere in the same repository for its agent's shell subprocesses. Its symptom is
[#7927](https://github.com/ollama/ollama/issues/7927) — ghost `ollama_llama_server` processes holding
full VRAM allocations after the parent died, cleared by hand or by rebooting.

Two limits are now documented on the type rather than hidden. The child is enrolled after
`Process.Start` returns, so a grandchild spawned in that window escapes;
`PROC_THREAD_ATTRIBUTE_JOB_LIST` closes that and needs a raw `CreateProcess`. .NET 11 exposes both as
`ProcessStartInfo.KillOnParentExit` and would replace the whole file — this project targets
`net10.0`, so not yet.

The job is deliberately created **without** `JOB_OBJECT_LIMIT_BREAKAWAY_OK`, which .NET's own
equivalent job sets. That job supervises whatever a caller chose to start; this one supervises one
known executable that never asks to break away, and allowing an escape would weaken the only
guarantee it exists to give for no measured benefit.

### D7. Never log prompt or completion content, and provide no switch that would

**Rationale.** A debugging option that persists conversation content to disk outlives the debugging
session. ollama has `OLLAMA_DEBUG_LOG_REQUESTS`, which writes full request bodies to temp files; the
option is not the interesting part, the existence of the artefact is.

---

## Consequences

Measured cost of the whole feature: 22,601,728 → 22,717,952 bytes, **+113.5 KB (+0.51 %)**. Tests go
from 794 to 805.

Two defects were found by *using* the thing rather than by testing it, and both are fixed here:

- A model load that failed during payload resolution logged nothing at all from the backend, because
  the only launch-failure event sat after `Process.Start`. It now covers the whole of
  `StartWorkerAsync`.
- `InferenceError.Detail` was being dropped at four call sites, which took the reason away from the
  **client** as well as the log. A real failure reported `'…' failed to start.` while the backend had
  already said `Release b10156 publishes no asset named 'llama-b10156-bin-win-cuda-13.3-x64.zip'`.
  This project already has a pitfall entry against exactly this, written for the embeddings surface;
  it recurred on the load path.

One thing this work observed and did not fix: an orphaned `llama-server.exe` was found on the
development machine, parented to a process that no longer existed. It predates these changes and
could not be inspected without elevation, but it is the failure this design point exists to prevent
and is a reason to keep the enrolment warning loud.

Also observed and deliberately out of scope: the newest upstream release publishes no CUDA 13.3
Windows asset, and the daemon fails the load rather than falling back to an already-installed payload.
That is a payload-resolution decision, not a diagnostics one — but it is the bug that made this
feature prove itself.
