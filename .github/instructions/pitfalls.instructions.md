---
applyTo: "src/**,tests/**,build/**"
---

# Pitfalls Index (Rodel.Inference)

The full verbatim DO / DON'T archive (35 sections, 2,770 lines) lives in
[`docs/pitfalls-reference.md`](../../docs/pitfalls-reference.md). Read the relevant section(s)
before modifying that subsystem, and append newly discovered reproducible gotchas there (with a
one-line *why*, source path, and upstream issue link).

## Top Non-Negotiable Traps

- **MTP test runner**: Never pass `--nologo` to `dotnet test`; MTP forwards it to the test app and
  reports zero tests (exit 5). Use bare `dotnet test Rodel.Inference.slnx`.
- **No global MSBuild overrides**: Never pass `-p:PublishAot=true`, `-p:BaseOutputPath=...`, or
  `-p:BaseIntermediateOutputPath=...` on CLI; they apply globally across every project.
- **Process isolation**: Never load native inference libraries (`libllama`, ONNX Runtime, `audio.cpp`)
  into the control plane. Unload = kill whole worker process tree (Job Object) and await exit.
- **Loopback HTTP**: Always use `LoopbackHttp` (`UseProxy = false`) for local daemon/worker calls;
  .NET does NOT implicitly bypass `HTTP_PROXY`/`ALL_PROXY` for `127.0.0.1`.
- **NativeAOT JSON**: Never use reflection `JsonSerializer.Serialize`/`SerializeToElement` or
  nullable `JsonElement?` in source-generated contexts; use `UnsafeRelaxedJsonEscaping` on wire.
- **Explicit wiring & real fixtures**: Never hide missing wiring behind default parameters (e.g.,
  `--mmproj`, `Build`); derive GGUF/hardware test fixtures from real artifacts, never guesses.
- **Public API & packable boundary**: Update `PublicAPI.{Shipped,Unshipped}.txt` on packable
  projects; never reference non-packable projects (`Rodel.Inference.Markdown`) from packable ones.

## Section Map (`docs/pitfalls-reference.md`)

- **Build / C# / Analyzers / Contracts / Public API**: `Build & tooling`, `C# language`,
  `Analyzers`, `Pinning a contract`, `Deleting from a public API`
- **Workers / Diagnostics / Scheduling / Hosting**: `Native worker supervision`,
  `Diagnostics and logging`, `Scheduling`, `Windows service hosting`,
  `A CLI that shares a service`, `A tray icon`, `A GUI-subsystem executable`, `A named configuration`
- **Protocols & Media**: `Protocol compatibility`, `The Anthropic Messages surface`,
  `The OpenAI Responses surface`, `Service discovery & the client package`,
  `Microsoft.Extensions.AI adapters`, `Multimodal input`
- **Network / Payloads / Discovery / Store**: `Proxies, mirrors and restricted networks`,
  `Backend payload integrity`, `Choosing which backend build runs`, `An interactive chooser`,
  `Model discovery and the index`, `Model store`
- **Inspection / Memory / CLI UX**: `Model inspection & memory estimation`,
  `Showing a model's reasoning`, `Sliding-window attention is a second, larger version of the same error`,
  `Reporting what a run cost`, `Rendering a model's answer`, `Laying out console output`
- **ONNX & Speech Backends**: `A second backend, and hardware nobody testing owns`,
  `The ONNX Runtime GenAI generation worker`, `Making an ONNX model a product, not just a worker`,
  `An audio.cpp speech worker`
