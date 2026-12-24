# Source tree

Where a new file belongs, and why the boundaries are where they are.

## Projects

### `src/Rodel.Inference.Abstractions`

The stable ABI floor. Downstream applications bind to these contracts, so this project takes **no
dependency outside the BCL** — anything added here propagates to every consumer of the NuGet core
package.

Contains only contracts and the data they exchange: `IInferenceRuntime`, `IInferenceWorker`,
`InferenceEvent`, `InferenceRequest`, `ModelId`, `ModelCapabilities`, `HardwareProfile`.

The one exception to "contracts only" is `ProcessJob`, an **internal** Windows Job-Object helper that
ties a worker's process tree to the control plane's lifetime. It lives here — not in either backend —
because both the llama.cpp and the ONNX Runtime backends launch worker processes and need identical
supervision, and the ONNX backend must never depend on the llama.cpp backend. It is reached through
`InternalsVisibleTo` for all runtimes and the tests, adds no public API, and keeps the zero-dependency
rule (it uses only `kernel32` P/Invokes).

**Does not contain** implementations, I/O, or anything that needs configuration.

### `src/Rodel.Inference.Core`

Orchestration that is independent of any particular backend: the content-addressed model store,
the scheduler, worker supervision, daemon discovery and the machine-fit planner.

**Not** the protocol translators — those live in `Server/Protocols/`, because rendering a wire format
is the daemon's job and ADR 0005 makes each surface a separate renderer rather than a shared helper.

Depends on Abstractions plus the `Microsoft.Extensions` DI, logging and options abstractions —
never on a concrete backend.

### `src/Rodel.Inference.Runtime.LlamaCpp`

One backend. Resolves which upstream llama.cpp release payload matches the machine, acquires it,
launches `llama-server`, and adapts its HTTP surface to the canonical event stream.

Depends on Abstractions and `Rodel.Inference.Payloads`, and **not** on Core. That is load-bearing: an
adapter for a Core abstraction — `IModelHeaderReader`, for instance — cannot live here, and belongs
in the Server, which references both.

### `src/Rodel.Inference.Runtime.OnnxRuntimeGenAI`

The second backend, and the reason the rule above is written down. It reports what a machine can run
ONNX models on (the NPU probe, D1–D13 of ADR 0022) and, as of ADR 0022 D14, runs generation on a
CUDA GPU: a version-locked ORT + GenAI payload tuple, a stdio worker child that loads one model and
serves it (`Worker/`), and the `OnnxGenAiRuntime` that supervises it. The generation library is loaded
only in the worker child, never in the control plane. It has the same shape as its sibling and the
same dependencies (Abstractions and `Rodel.Inference.Payloads`, **not** Core, and not the llama.cpp
backend), so a type useful to both belongs in Core or Abstractions rather than in either of them.

### `src/Rodel.Inference.Runtime.AudioCpp`

The speech-synthesis backend. It acquires a digest-verified audio.cpp Windows payload, launches
`audiocpp_server` as a one-model loopback worker, and adapts complete WAV responses to the canonical
speech contract. It loads no native library into the control plane; cancellation terminates the
worker tree because upstream cannot cancel a running native inference call.

The backend is generic over audio.cpp model families. Acquisition admits official Qwen3-TTS
Safetensors directories and a provenance-pinned IndexTTS 2.5 standalone package whose license,
derivative notice and conversion chain are model layers. Another family still needs its own
structural resolver, licence handling and parity tests. Like the other runtimes, it depends on
Abstractions and `Rodel.Inference.Payloads`, never Core or a sibling backend.

### `src/Rodel.Inference.Payloads`

What the backends must agree about when they fetch a native payload: the release catalogue and
the digest verification. Extracted from `Runtime.LlamaCpp` when the ONNX backend arrived, because
the alternative was either a second copy of the verification rules or a backend referencing a
sibling backend.

Depends on nothing but the BCL — deliberately not even Abstractions, so the one thing that must
never differ between two backends cannot acquire a reason to.

### `src/Rodel.Inference`

The package a .NET application adds to hold a local conversation. `InferenceEngine` attaches to a
running service or hosts the control plane in the calling process, and hands out
`Microsoft.Extensions.AI` `IChatClient` and `IEmbeddingGenerator` implementations.

The only **library** allowed to reference a concrete backend, because Embedded mode has to construct
one. Everything it publishes is an interface or a small record; the engine, the two sessions and the
adapters are internal.

Depends on Abstractions, Core, the concrete runtimes and `Microsoft.Extensions.AI.Abstractions` —
which adds no NuGet dependency of its own on net10.

### `src/Rodel.Inference.Server`

The `rin` executable: ASP.NET Core control plane and CLI in one binary, published with
NativeAOT. This is the only project that composes the object graph for a daemon.

### `src/Rodel.Inference.Markdown`

Non-packable CommonMark + GFM parser and AST helper vendored for terminal Markdown rendering in
`Rodel.Inference.Server` without pulling GUI dependencies. Never referenced by packable library
projects. See [`src/Rodel.Inference.Markdown/README.md`](../src/Rodel.Inference.Markdown/README.md).

### `src/Rodel.Inference.Tray`

The `rin-tray` executable: a Windows notification-area icon that reports whether a daemon is
answering and what it is holding, and can start or stop the Windows service.

A **second** executable rather than a `rin tray` subcommand, and the reason is the subsystem.
`rin.exe` is a console application, so launching it from Explorer or from a logon entry allocates a
console window; making it a GUI-subsystem binary would remove the flash and break the command line,
because a GUI process returns the shell prompt immediately.

It depends on `Core` only — daemon discovery, the identity handshake and the residency shape — and
reaches the notification area through hand-written `[LibraryImport]` declarations. It composes no
scheduler and hosts no engine: it observes a daemon and never owns one.

### `src/Rodel.Inference.Worker.Onnx`

The `rin-onnx-worker` executable: the standalone child process the ONNX Runtime GenAI backend
supervises, published with NativeAOT.

A **third** executable, and the reason is process isolation crossed with where the host lives. The
ONNX Runtime GenAI library is loaded in-process, so it must run in a worker child (ADR 0001 D2); the
llama.cpp backend gets that child for free from upstream's `llama-server`, but ONNX Runtime ships only
a library, so this project *is* the child. `rin.exe` can host it by relaunching itself, but an
arbitrary NuGet consumer running an Embedded engine cannot — relaunching the consumer's own process
with a hidden switch is wrong — so the worker is a separate binary, located from the resolved package
assets and packed per-RID under the facade package's `runtimes/<rid>/native/` (ADR 0022 D19).

It does exactly one thing: `OnnxGenAiWorkerHost.Run` when handed the worker switch, and a refusal
otherwise. It depends only on `Rodel.Inference.Runtime.OnnxRuntimeGenAI`; nothing from `Core` or the
llama.cpp backend. It is a console-subsystem binary because it speaks a stdio protocol — the opposite
of the tray, which is a GUI-subsystem binary for the opposite reason.

### `tests/Rodel.Inference.Tests`

Headless tests. Anything that needs a real model or a real GPU belongs in a separate integration
project, not here.

## Rules

**Group by sub-feature, not by technical kind.** A folder is named for what its files are *about*
(`Store/`, `Scheduling/`, `Protocols/`), never `Models/`, `Services/` or `Helpers/`. Data types and
enums live **with** the feature that uses them, not in a shared bucket.

**Namespaces stay flat under organizational sub-folders.** A file in `Core/Store/` still declares
`namespace Rodel.Inference.Core`. Deepening the namespace turns a reorganization into an API break,
whereas a flat namespace makes it a pure `git mv`. `IDE0130` (folder≠namespace) is suggestion-level
and stays below the warning gate.

**Collect interface seams in `Abstractions/` only at two or more.** A lone interface stays at its
area root; do not create a folder for one file.

**Split a file that outgrows roughly 1000 lines** into same-named `partial` siblings by sub-feature
(`ControlPlane.Hosting.cs`, `ControlPlane.Models.cs`). Cite a member by its symbol with the bare
primary file as the class anchor — the partials share the class. Anything whose **order** is
behaviour stays in the primary file: `ControlPlane.cs` keeps every route registration, in sequence,
because middleware ordering and catch-all precedence are not visible in a diff that moves them.

**Every packable project carries `PublicAPI.Shipped.txt` and `PublicAPI.Unshipped.txt`.** They sit
at the project root, are wired by `Directory.Build.targets` on `IsPackable`, and are the reason a
removal or a signature change fails the build rather than a consumer (ADR 0024).

**Protocol adapters get one file per protocol.** OpenAI Chat Completions, OpenAI Responses and
Anthropic Messages each translate the canonical stream independently; sharing code between them
tends to make one protocol's quirk leak into another.

## Where does a new file go?

| The file… | goes in |
|---|---|
| declares a contract downstream code implements or consumes | `Abstractions/` |
| is a data type exchanged across that contract | `Abstractions/`, beside the contract |
| decides *which* model runs *where* | `Core/`, `Scheduling/` |
| reads or writes the model store | `Core/`, `Store/` |
| translates the canonical stream to or from a wire format | `Server/`, `Protocols/` |
| knows a backend's command line, HTTP shape or payload naming | that backend's project |
| verifies a downloaded native payload, or reads a release catalogue | `Payloads/` |
| adapts a backend's format to an abstraction declared in `Core` | `Server/` — a backend project cannot see `Core` |
| is the API a NuGet consumer binds to, or adapts to `Microsoft.Extensions.AI` | `Rodel.Inference/` |
| composes the object graph or defines an endpoint | `Server/` |
| decides what the notification area shows, or touches Win32 | `Tray/` |
| needs a real model or GPU to run | an integration test project, not `tests/Rodel.Inference.Tests` |
