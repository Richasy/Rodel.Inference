# Source tree

Where a new file belongs, and why the boundaries are where they are.

## Projects

### `src/Rodel.Inference.Abstractions`

The stable ABI floor. Downstream applications bind to these contracts, so this project takes **no
dependency outside the BCL** — anything added here propagates to every consumer of the NuGet core
package.

Contains only contracts and the data they exchange: `IInferenceRuntime`, `IInferenceWorker`,
`InferenceEvent`, `InferenceRequest`, `ModelId`, `ModelCapabilities`, `HardwareProfile`.

**Does not contain** implementations, I/O, or anything that needs configuration.

### `src/Rodel.Inference.Core`

Orchestration that is independent of any particular backend: the content-addressed model store,
the scheduler, worker supervision, and the canonical-stream-to-protocol translation helpers.

Depends on Abstractions plus the `Microsoft.Extensions` DI, logging and options abstractions —
never on a concrete backend.

### `src/Rodel.Inference.Runtime.LlamaCpp`

One backend. Resolves which upstream llama.cpp release payload matches the machine, acquires it,
launches `llama-server`, and adapts its HTTP surface to the canonical event stream.

A second backend (ONNX Runtime for NPUs) will be a sibling project with the same shape. If a type
here would be useful to that sibling, it belongs in Core or Abstractions instead.

### `src/Rodel.Inference`

The package a .NET application adds to hold a local conversation. `InferenceEngine` attaches to a
running service or hosts the control plane in the calling process, and hands out
`Microsoft.Extensions.AI` `IChatClient` and `IEmbeddingGenerator` implementations.

The only **library** allowed to reference a concrete backend, because Embedded mode has to construct
one. Everything it publishes is an interface or a small record; the engine, the two sessions and the
adapters are internal.

Depends on Abstractions, Core, Runtime.LlamaCpp and `Microsoft.Extensions.AI.Abstractions` — which
adds no NuGet dependency of its own on net10.

### `src/Rodel.Inference.Server`

The `rodel-inference` executable: ASP.NET Core control plane and CLI in one binary, published with
NativeAOT. This is the only project that composes the object graph for a daemon.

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
(`Scheduler.Placement.cs`, `Scheduler.Eviction.cs`). Cite a member by its symbol with the bare
primary file as the class anchor — the partials share the class.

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
| translates the canonical stream to or from a wire format | `Core/`, `Protocols/` |
| knows a backend's command line, HTTP shape or payload naming | that backend's project |
| is the API a NuGet consumer binds to, or adapts to `Microsoft.Extensions.AI` | `Rodel.Inference/` |
| composes the object graph or defines an endpoint | `Server/` |
| decides what the notification area shows, or touches Win32 | `Tray/` |
| needs a real model or GPU to run | an integration test project, not `tests/Rodel.Inference.Tests` |
