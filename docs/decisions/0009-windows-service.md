# ADR 0009 — A Windows service is viable, and the measurement is the reason

**Status:** Accepted
**Date:** 2026-07

## Context

The NuGet package added in ADR 0008 attaches to a running service when there is one and hosts the
engine in-process when there is not. Hosting in-process is the fallback, not the goal: two
applications open at the same time should share one resident copy of a model. But nothing made a
service *be* running. `rin serve` is a foreground process that dies with its terminal, so the
sharing path only happened when somebody remembered to start it.

The obvious answer — register the daemon with the Service Control Manager — is the one both
comparable products decline. Ollama ships no service installer, and its maintainer answers
[#4658](https://github.com/ollama/ollama/issues/4658) with "we do not currently offer an installer
that registers a system service. You can use NSSM"; its Windows story is a per-user tray application
launched from the Startup folder (`app/cmd/app/app_windows.go:38-40,242-275`). Microsoft's own
Foundry Local runs in the user's context rather than through the SCM.

The usual explanation is that a service runs in session 0, where a WDDM display GPU is unreachable —
`cudaGetDeviceCount` returning zero inside a service while the same code sees the card from an
interactive logon is a well-documented report.

If that were true here, this feature would be actively wrong: it would present as a resident service
that silently runs everything on the CPU.

## The measurement

`llama-bench -p 32 -n 16 -r 1`, llama.cpp b10107, gemma-embedding 0.3B Q8_0, RTX 4090:

| Context | Session | Account | Backend | prefill t/s | decode t/s |
|---|---|---|---|---|---|
| Interactive | 1 | user | **CUDA** | 5111 | 598 |
| Service context | 0 | `NT AUTHORITY\SYSTEM` | **CUDA** | 5194 | 635 |
| Service context | 0 | `NT AUTHORITY\LocalService` | **CUDA** | 4545 | 613 |

And end to end through the real service, installed and started by the SCM:

```
> curl.exe -s http://127.0.0.1:11923/health
{"service":"rodel-inference","accelerators":["CUDA0: NVIDIA GeForce RTX 4090"]}

> curl.exe -s http://127.0.0.1:11923/ps
{"models":[{"model":"hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0","device_memory_bytes":{"CUDA0":5102339357}}]}
```

Session 0 is not the barrier, and least privilege is not either.

**What was not measured:** an interactive session was logged on throughout, which is precisely the
condition the upstream reports say matters. The "nobody is logged in" case cannot be measured without
logging out, and it is not assumed either way — see D3.

## Decisions

### D1. The daemon is hosted by the SCM, and installing it is an explicit act

`builder.Services.AddWindowsService()`, never `builder.Host.UseWindowsService()`: the latter throws
under ASP.NET Core minimal hosting, which is
[dotnet/runtime#69212](https://github.com/dotnet/runtime/issues/69212). It is a no-op outside the
SCM, so one binary is still both the foreground `rin serve` and the service. It publishes clean
under NativeAOT.

Nothing installs itself. A background service that appears unasked is ollama
[#8783](https://github.com/ollama/ollama/issues/8783), closed and then reopened as
[#14237](https://github.com/ollama/ollama/issues/14237) because people kept asking; an explicitly
typed `rin service install` is not that.

### D2. `LocalService`, not `LocalSystem`, because it was measured

A daemon that executes downloaded native binaries should not hold the most privileged account on the
machine. The usual argument against least privilege here is that a hardened account is *more* likely
to lose the GPU; the table above says otherwise, so there is no trade to make.

Access granted at install is deliberately asymmetric:

| Path | Access | Why |
|---|---|---|
| models | read | The daemon serves what is already in the store and never pulls into it |
| runtimes | write | A backend payload it does not have is fetched on first use |
| `%ProgramData%\Rodel.Inference` | write | Where it records the endpoint |

A daemon that cannot write to the model store cannot be talked into filling the system disk with one.

### D3. The accelerator is probed at run time and published, never assumed

`/health` carries an `accelerators` array. Null means the probe has not finished or could not run;
empty means it ran and found nothing — a distinction that matters, because "running on CPU" is
otherwise indistinguishable from inference that is mysteriously ten times slower. `rin doctor` prints
what the *service* sees, which is a different question from what the current console session sees.

The probe starts only after `StartAsync` has returned. Anything slow before the host signals running
is what the SCM kills at thirty seconds with Error 1053
([dotnet/runtime#77861](https://github.com/dotnet/runtime/issues/77861)), and probing devices
launches a child process.

### D4. Paths are baked into the service's command line

A service's working directory is `System32`, it sees machine-scope environment variables only, and
its `%LOCALAPPDATA%` is inside its own profile — so a daemon left to resolve its own defaults
downloads models into `C:\Windows\System32\config\systemprofile`, invisible to the user and filling
the system disk. That is ollama [#2551](https://github.com/ollama/ollama/issues/2551), 39 reactions.

`rin service install` resolves the paths *as the installing user* and writes them into the command
line, which is already the highest tier of the existing precedence list. This deliberately avoids
inventing a machine-wide configuration file: no new tier means nothing new can disagree with
anything, and it is the same move `rin config set --home` made — ambiguity settled when a value is
written cannot come back when it is read.

The cost is drift: a user who moves their store afterwards has a service still serving the old one.
That is made visible rather than prevented — `rin doctor` reports what the service is actually
using, because nobody being able to tell which setting is in effect is the failure class of ollama
[#14347](https://github.com/ollama/ollama/issues/14347).

### D5. The discovery note moved to `%ProgramData%`

ADR 0008 put `daemon.json` beside the user's `config.json`. That breaks the moment the daemon is a
service: it logs on as `LocalService`, whose `%LOCALAPPDATA%` is under `C:\Windows\ServiceProfiles`,
so the note would be written where no client could read it — leaving an installed service
undiscoverable by exactly the clients it exists to serve.

It is now `%ProgramData%\Rodel.Inference\daemon.json`, created and granted at install. Writing it can
fail for an unprivileged process, and that is tolerated: a client that finds no note falls back to
the well-known port.

### D6. Two commands, and neither of them is `start`

`rin service install` and `rin service uninstall`. `Start-Service` and `Stop-Service` already exist
and already work; a wrapper would save one line of typing and add two commands to keep working.
Installation prints them.

There is no `rin service status` either. `rin doctor` already answers "what is the state of this
machine", and adding a second place to ask would create two answers that can disagree.

Uninstall stops the service first and waits for it. A registration deleted while the process lives
leaves the daemon holding the port and its workers holding device memory — Foundry Local
[#146](https://github.com/microsoft/Foundry-Local/issues/146). Models are left alone; removing a
service is not a statement about several gigabytes of weights.

### D7. `serve` checks that the store is readable, not writable

The daemon serves what is already in the store and never pulls into it (ADR 0005), so writability was
always the wrong question — and it is the question that broke the service: the account had read,
the writability probe wrote a file, it failed, `serve` returned before starting the host, and the
SCM reported a thirty-second timeout that pointed at nothing.

`StorePaths.CheckReadable` is the check `serve` uses. `rin run`, which does download, keeps
`CheckWritable`.

### D8. An executable inside a user profile is refused up front

A service account reaches `Program Files` because it belongs to `BUILTIN\Users`, and a user profile
grants that group nothing. Registering from a profile succeeds and then fails to start with "Access
is denied", naming no file. Install checks and refuses with the remedy instead.

## Consequences

- The service is pinned at install time, so moving the store requires re-running install. Visible in
  `rin doctor` rather than silent.
- The daemon cannot pull models. A model the service does not have must be fetched with `rin run`
  by a user, which is what ADR 0005 already required of it.
- `daemon.json` moved, so a client from before this change looks in the wrong place. Both halves of
  the discovery path read the same constant and shipped together, so nothing in the field diverges.
- A loopback service is reachable by every logged-in user. This is not a change: loopback TCP has
  never been session-scoped, so a user-run `rin serve` was equally reachable. No rule was added,
  because no new exposure was introduced — **reasoned, not measured**, after a probe designed to
  confirm it produced an ambiguous result.

## What the measurement changed

The research this design started from concluded "conditionally viable", on the strength of an NVIDIA
forum thread and the architecture choices of two comparable products. Measuring took twenty minutes
and reversed it. The three defects that followed — an `sc.exe` argument boundary, an unreadable
executable path, and a writability check that was the wrong question — were each invisible to unit
tests, to the AOT smoke test and to `--help`, and each was found by installing the service for real.

## What was deleted after it worked

- `ServiceControl.Exists` and `ServiceControl.IsRunning`. Both were `Describe` asked with less
  information, and replacing "is it running" with "is it not stopped" is also more correct: it
  covers a service that is paused or still starting.
- The branch that suppressed the startup banner when hosted by the SCM. It changed nothing
  observable, and behaviour that differs by host is behaviour nobody can reproduce from the other
  side — the same objection ADR 0008 D11 raises against a setting honoured in one mode and ignored
  in the other. `WindowsServiceHost.IsService` went with it, having no other caller.
