# ADR 0011 — The tray watches the daemon, and never owns it

- **Status:** Accepted
- **Date:** 2026-07-26
- **Supersedes:** none
- **Related:** ADR 0008 (dual-mode SDK), ADR 0009 (Windows service), ADR 0010 (run attach)

## Context

Everything this project does is reachable only from a terminal. `rin ps` says what is loaded,
`rin doctor` says what the machine can do, and a user who installed the Windows service has no way
to notice that it loaded a model. The daemon has no desktop presence at all.

A notification-area icon is the one layer that needs no terminal. It is also, in this category of
tool, the component whose failures are most reliably reported — because it is the part users can
see. The upstream issue trackers record which decisions were wrong, and they are lopsided in a way
that decided most of what follows.

## Decisions

### D1. The tray is a second executable, not a `rin` subcommand

`rin.exe` is a console-subsystem binary. Launching a console binary from Explorer or from a logon
entry allocates a console window, and hiding it afterwards still flashes one at every sign-in.
Making `rin.exe` a GUI-subsystem binary fixes that and breaks the command line: a GUI process
returns the shell prompt immediately and its output then interleaves with whatever is typed next.
Windows 11 24H2 added `consoleAllocationPolicy=detached`, which would solve it properly, but making
the CLI depend on an OS build is a worse trade than a second binary.

Measured cost: `rin-tray.exe` publishes at **5.54 MB** against `rin.exe`'s **20.09 MB**, so a full
install goes from 20.09 to 25.63 MB. `rin.exe` itself did not change size.

### D2. Raw Win32, because every managed UI stack is ruled out by NativeAOT

Measured in this repository rather than assumed:

| Option | Result |
|---|---|
| Windows Forms `NotifyIcon` | **`NETSDK1175`, build fails.** Trimming is disabled in the SDK for WinForms, and NativeAOT requires trimming |
| WPF | `NETSDK1168`, same reason |
| WinUI 3 | no notification-area API at all, and needs the Windows App SDK runtime |
| Avalonia `TrayIcon` | genuinely AOT-capable, but a minimal AOT Avalonia binary is ~15 MB compressed — it would roughly double the install |
| Raw Win32 via `LibraryImport` | publishes clean, zero trim or AOT warnings |

So: hand-written `[LibraryImport]` declarations against `shell32`/`user32`/`kernel32`, and a
`static` `[UnmanagedCallersOnly]` window procedure reached as a function pointer, because NativeAOT
cannot marshal a managed delegate to native code. Nothing is generated and nothing is referenced:
every call lands in an operating-system DLL, so there is no managed dependency and therefore no
bytes beyond the stubs.

### D3. The tray observes and controls; it never owns a daemon

**This is the decision the rest hang from.** The tray does not start a daemon, does not supervise
one, and does not stop one on the way out. The only lifetime it touches is the Windows service,
whose ownership belongs to the Service Control Manager either way.

The alternative is what ollama does, and it is instructive. Its tray runs `ollama serve` as a
supervised child, restarts it one second after any exit, stops it on Quit, and on a port conflict
enumerates every other `ollama.exe` and `taskkill /F /T`s the ones running a server
(`app/server/server_windows.go`, `reapServers`). Users filed it from **both** directions: quitting
the tray left the server running ([#3623](https://github.com/ollama/ollama/issues/3623),
[#2710](https://github.com/ollama/ollama/issues/2710)), and killing the server got it resurrected
([#14761](https://github.com/ollama/ollama/issues/14761)). Podman Desktop takes the other lane
deliberately — quitting the app leaves the engine running — and that is the lane this project is
already in: ADR 0008 and ADR 0010 exist so that *one* resident copy is shared by every application,
and a tray that took the daemon with it would undo exactly that.

The structural payoff is that "was this daemon started by the tray?" stops being an input. What is
left is two observations — what the SCM says, and what answered at the endpoint — and exiting
becomes an **invariant** rather than a case analysis: *leaving the tray never changes what is
running*, in every state there is. That is asserted over the whole input space rather than case by
case.

### D4. The decision is a pure function; the UI only renders it

`TrayStatePolicy.Describe(TrayObservation) -> TrayView`, in the shape `RunPlacementPolicy` already
established. `ServicePresence` (5 values) x `DaemonPresence` (3 values) is a total function, and
every cell is asserted with no service, no daemon, no icon and no desktop.

`DaemonPresence` has three values, not two, for the same reason `/health` reports an identity at
all (ADR 0008): "nothing is listening" and "something is listening and it is not ours" are
different facts with different remedies. This machine has a live example — an older build answers
`/health` with an empty body, from before the handshake existed — and the tray deliberately does
not recognise it.

The **icon follows `DaemonPresence` alone**. It answers "can this machine serve a request right
now", which is a question about the daemon; the service only decides what the menu can *do*.

### D5. Start and stop raise a permission prompt

The tray runs as the logged-on user, the service is machine-wide, and the SCM refuses the request.
Three answers exist and every product facing this picks one: elevate on demand (PowerToys' "Restart
as administrator"), install a privileged helper with a narrow channel (Docker Desktop's
`com.docker.service` over a gated named pipe), or display read-only state and print the command.

This takes the first. The tray exists to be the layer that needs no terminal, so answering a click
with "open an elevated PowerShell" would defeat the feature; a permanent privileged helper is a
large, permanent surface bought for two verbs. It shells out to `sc.exe` through
`ShellExecuteExW("runas")`, so no new CLI surface is invented — ADR 0009's finding that
`Start-Service` already exists and works is untouched. Dismissing the prompt is reported as a
decision, not an error.

### D6. Run-at-logon is off until asked for, and Windows has the last word

`HKCU\...\Run`, written only when the menu item is clicked. A Startup-folder shortcut needs
`IShellLink`, which is COM, which under NativeAOT means source-generated COM or hand-built vtables
— real work for nothing. Task Scheduler was rejected for a different reason: an entry made there
does not appear in Settings, Startup Apps, so the user cannot find or switch off the thing they
went looking for.

The evidence for defaulting to off is one-sided. ollama
[#162](https://github.com/ollama/ollama/issues/162) — "Don't automatically start on startup" — has
120 reactions and is still open; [#8783](https://github.com/ollama/ollama/issues/8783) was closed
and then reopened as [#14237](https://github.com/ollama/ollama/issues/14237) because people kept
asking; LM Studio [#209](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/209) is 29
reactions on an updater re-adding itself every release.

When the user disables the entry in Settings, Windows leaves the `Run` value alone and records the
decision in `StartupApproved\Run`. The tray reads that key, reports
`turned off in Windows Startup Apps`, and **does not** rewrite `Run` — doing so is LM Studio
[#303](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/303), an application that
reactivates itself after being switched off.

### D7. The icon refreshes on a timer; residency only when the menu opens

Two questions, two rates. Whether a daemon is answering decides the icon, so it is asked every five
seconds and the icon is never stale for long — a status display that is only correct once you click
it is Jan [#8517](https://github.com/janhq/jan/issues/8517), a model shown as loaded while device
memory was empty. What it is *holding* is only visible inside the menu, so `/ps` is asked when the
menu opens and never otherwise.

### D8. The Shell command sequence is a seam, because it is where trays break

`ITrayShell` is two methods, and the test is a recording double asserting the exact `NIM_*`
sequence. Three rules live behind it, none discoverable from the API's shape, all borrowed from
`Sprout`'s tray (`src/Sprout/Windowing/Tray/`), which had already paid for them:

- The callback window is a hidden **top-level** `WS_POPUP | WS_EX_TOOLWINDOW`, never
  `HWND_MESSAGE`. `TaskbarCreated` is a broadcast and message-only windows are excluded from
  broadcasts, so the icon would vanish for good the first time Explorer restarted.
- **`NIM_SETVERSION(4)` after every successful `NIM_ADD`**, including the recovery re-add. The
  version is not persistent and `NIM_MODIFY` does not carry it. ollama never selects it at all.
- A **stable GUID** identity, with a defensive `NIM_DELETE` before adding, and a `NIM_DELETE` on
  the way out. A handle-and-id pair changes every run, so Windows forgets the user's decision to
  promote the icon out of the overflow area; a missing delete leaves the ghost entries of Jan
  [#2305](https://github.com/janhq/jan/issues/2305).

### D9. `--status` prints the observation and the menu

A tray's entire output is a picture on somebody else's desktop, so "it is showing the wrong thing"
has nothing to attach to a report. `--status` prints the observation and then renders the real menu
builder, so the output cannot drift from what is on screen. It is also how the whole pipeline —
observe, decide, render — is verified on a machine with nobody at it, since a Win32 popup menu
cannot be opened by a process that does not own the foreground.

## Gap analysis against `repos\ollama`'s `app/`

ollama's tray has **no tests at all** — there is no `app/wintray/*_test.go`. Everything it does is
verified by running it. That is the gap this design closes: the Shell command sequence, the
callback decoding, the icon selection and the whole decision surface are asserted headlessly here,
because the failures they cause (an icon that never comes back after an Explorer restart, a menu
anchored on no monitor) are invisible until they happen on somebody else's machine.

Feature by feature, the differences are deliberate: no "View logs" (there are no log files), no
"Open UI"/"Settings" (there is no GUI, by scope), no update item (there is no updater yet), and no
first-run balloon (nothing starts this tray without being asked). In the other direction, ollama's
tray shows no status and no residency, has no start or stop, and never selects
`NOTIFYICON_VERSION_4`.

## Rejected

- **"Open logs".** This project writes no log files; the daemon logs to its console at warning
  level, and a service's console goes nowhere. A menu item pointing at a directory with no logs in
  it is ollama [#11378](https://github.com/ollama/ollama/issues/11378), "View logs opens a blank
  command line". It comes back when there is something to open.
- **Refusing to start the service when something already answers.** This shipped, and real-machine
  verification disproved it within the hour: a stopped service has removed its discovery note, so
  the endpoint the tray is watching is only the *default* one, while the service may have been
  installed against another port entirely — as it was on the test machine. The guard was reasoning
  about a port the service does not necessarily use, and gave a confident, wrong explanation.
  Knowing better would mean reading the registered command line and parsing a port out of it, a
  rule that would exist only to justify the guard. Deleted; the SCM reports a bind failure and the
  icon keeps telling the truth.
- **Unloading a single model from the menu.** Asked for upstream
  ([ollama #12764](https://github.com/ollama/ollama/issues/12764)), but it needs a control-plane
  route that does not exist, and keep-alive already does it. **MISSING-NICHE**, deferred.
- **A first-run notification balloon.** ollama shows "Ollama is running / Click here to get
  started" once (`app/wintray/messages.go`), and it earns its place there because *their installer*
  starts the tray silently — Windows 11 puts a new icon in the overflow area, so a user who did not
  ask for it would never find it. Nothing here starts the tray without being told to, so the
  balloon would answer a question nobody has, and it would need a "have I shown this yet" flag and
  somewhere to keep it. **MISSING-NICHE**, deferred until something starts the tray on the user's
  behalf.
- **An update item in the menu.** ollama swaps the icon and inserts "An update is available" /
  "Restart to update". There is no update mechanism here yet; this belongs with distribution.
  **MISSING-NICHE**, deferred.
- **"Open UI" and "Settings...".** ollama has these because it ships a webview GUI. Chat is
  `rin run` and the NuGet package, and configuration is `rin config`.
- **A settings window, and an update check.** `rin config` and the distribution work respectively.
- **`rin service install` from the menu.** A one-off machine-level act with an existing command;
  the disabled Start row names it instead.

## Consequences

- A second executable ships, and the install grows 20.09 -> 25.63 MB.
- `DaemonResidency` moved from the Server's OpenAI DTOs into `Core`, beside `DaemonIdentity`: it is
  part of this project's own control plane, and it now has three readers — the daemon, the CLI and
  the tray. `rin.exe` did not change size.
- `DaemonEndpoint.WindowsServiceName` holds the SCM name, because two executables must agree on it.
- The tray is a per-user process watching a machine-wide daemon. On a machine with two users signed
  in, each gets a tray and both watch the same daemon; the single-instance mutex is per-session for
  that reason.
