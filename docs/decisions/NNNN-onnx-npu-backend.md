# ADR NNNN — A second backend is proven on hardware nobody has

Status: Accepted
Date: 2026-07-28

## Context

Three of this project's four differentiating claims are built. The fourth — running models on a
Windows neural processor, through ONNX Runtime — is the one nothing else in the .NET ecosystem
offers, and it is the one whose hardware the developer does not own.

That last fact is not an inconvenience to work around. It is the constraint that shapes the design,
because a decision that can only be exercised on a Snapdragon X Copilot+ PC is a decision that is
never exercised.

Two premises were checked before anything was built, and both moved.

**"llama.cpp is blank on Windows NPUs" is no longer simply true.** `ggml-openvino` runs GGUF on
Intel CPUs, GPUs *and* NPUs, and upstream ships `llama-b10155-bin-win-openvino-2026.2.1-x64.zip`
(76.8 MB) every day. `ggml-hexagon` exists for Qualcomm, but its Windows path needs the Hexagon SDK,
a from-source build, and the HTP operator libraries placed in a `.cat` signed with a trusted
certificate or the machine put into test-signing — and there is no prebuilt win-arm64 Hexagon asset.
AMD XDNA has no ggml backend at all. So the claim narrows and hardens: **ONNX Runtime earns its
place for Qualcomm and AMD neural processors**, not as a blanket statement about llama.cpp.

**The ONNX artifact ecosystem's centre of mass is not generation.** Measured on the Hugging Face
API: ONNX-tagged repositories sorted by downloads are overwhelmingly encoders —
`sentence-transformers/all-MiniLM-L6-v2` at 253 million, `cross-encoder/ms-marco-MiniLM-L6-v2` at
87 million, `BAAI/bge-m3` at 35 million — while `microsoft/Phi-4-mini-instruct-onnx` has 512.
Generative NPU repositories barely exist: the most-downloaded QNN repository on the hub has 25
downloads. Meanwhile the demand is unambiguous on the other side: ollama's NPU requests total
roughly 500 reactions across [#5186](https://github.com/ollama/ollama/issues/5186) (163),
[#11199](https://github.com/ollama/ollama/issues/11199) (158),
[#3004](https://github.com/ollama/ollama/issues/3004) (110) and
[#5360](https://github.com/ollama/ollama/issues/5360) (81), and none of it is served.

## Decisions

### D1 — Every hardware-dependent decision is a pure function of a capture

`OnnxProbe` is a serializable document describing one machine: its neural processors, the execution
providers the runtime offers, the device each provider is paired with, the payload that answered,
and anything that went wrong. `EpSelector.Select` takes that document and returns a choice with a
reason.

A capture is taken once on real hardware, pasted back as a fixture, and every decision is then
asserted deterministically on a machine with no NPU. This is the whole reason the type exists; a
selector that read the machine directly would be reachable only on hardware the tests cannot assume,
which is indistinguishable from being untested.

It asks everything in one pass, deliberately. Being sent back to borrow a Copilot+ PC a second time
because a field was missing is the failure this is shaped to avoid.

### D2 — An installed-but-undrivable neural processor is a finding, never a fall back

When a machine has an NPU and the runtime offers no provider for it, the answer is
`NpuPresentButUnusable` and no provider is chosen. It is not the CPU provider with a note in a log.

The per-vendor provider is a separate component from the runtime, delivered over Windows Update, and
papering over its absence is Foundry Local
[#792](https://github.com/microsoft/Foundry-Local/issues/792) — a tracking issue whose own summary
is that NPU variants are filtered out of the catalog, a run resolves to a CPU build, and it
"appears to work". This is the same shape as the rule already in this repository: a payload that
enumerates no devices is a rejected candidate, not proof of a CPU-only machine.

A pinned provider the machine does not offer is refused for the same reason. Upstream's own
per-provider steering cannot be relied on — `backend_type` is silently ignored for QNN
([onnxruntime-genai #1963](https://github.com/microsoft/onnxruntime-genai/issues/1963),
[#1728](https://github.com/microsoft/onnxruntime-genai/issues/1728)) — and Qualcomm's own runner
clamps context to 4096 while ignoring `--nctx` entirely
([qualcomm/GenieX #1138](https://github.com/qualcomm/GenieX/issues/1138)).

### D3 — Presence comes from the driver registrations, not from DXCore

Windows registers neural processors under the `ComputeAccelerator` setup class
(`{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}`, "Neural processors" in Device Manager). Each installed
device leaves a numbered subkey carrying `DriverDesc`, `ProviderName`, `DriverVersion`, `DriverDate`
and `MatchingDeviceId`. Reading those loads nothing, cannot fault, and yields the driver version.

DXCore's `DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML` is the answer usually given. It needs
`dxcore.dll`, which is absent on some Windows SKUs — ONNX Runtime 1.22 took a hard dependency on it
and broke outright ([onnxruntime #24771](https://github.com/microsoft/onnxruntime/issues/24771)) —
and it does not report a driver version, which is the first thing #792's own reporting template asks
for.

Measured on a machine with no NPU: the class key exists and holds no device subkeys. "The class
exists" is therefore not a presence test; the subkeys are.

### D4 — Nothing that loads ONNX Runtime runs in a process that has to stay up

ADR 0001 D2's red line was easy for llama.cpp, whose upstream ships a server. ONNX Runtime is an
in-process library with no out-of-process mode, so the isolation has to be built.

`rin probe` launches this same executable as a short-lived child (`--onnx-probe-worker`) which loads
the runtime, enumerates, writes the capture to standard output and exits. A child that dies takes
nothing with it.

The evidence is specific, not analogical. onnxruntime-genai
[#1830](https://github.com/microsoft/onnxruntime-genai/issues/1830) is an
`AccessViolationException` inside `OgaTokenizerEncode` terminating a .NET process after an hour of
QNN inference — and an access violation is not catchable in .NET. onnxruntime
[#25670](https://github.com/microsoft/onnxruntime/issues/25670) is a provider library faulting in a
TLS callback during `LoadLibrary`, before any API call is made at all.

Two further facts follow from the same tracker and will shape the inference work: unloading has to
mean process exit, because `Dispose()` left 0.8 GB of NPU memory behind and the third load threw
([#1773](https://github.com/microsoft/onnxruntime-genai/issues/1773), with the same family open five
times over); and an NPU is not reliably available even when idle, because `WorkloadsSessionHost`
claims it after minutes of inactivity
([#1806](https://github.com/microsoft/onnxruntime-genai/issues/1806)).

### D5 — A worker binary, not a bundled runtime

Measured, because the received wisdom is that a native ML library cannot be used this way:

| Question | Measurement |
|---|---|
| `Microsoft.ML.OnnxRuntimeGenAI` under NativeAOT | publishes clean, **0 IL2026/IL3050**, runs, reaches native |
| Managed binding packages | `…GenAI.Managed` 0.29 MB, `…OnnxRuntime.Managed` — neither carries a `runtimes/` folder |
| Native cost on win-x64 | `onnxruntime.dll` 13.45 MB + `onnxruntime-genai.dll` 5.93 MB |
| Natives from a separate directory | bare AOT binary → `DllNotFoundException`; after `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` + `AddDllDirectory` → loads, **transitive dependencies included** |
| `rin.exe` after this change | 20.09 → **23.09 MB** |

So the managed binding is referenced and the native libraries are a downloaded, digest-verified
payload. Bundling them would add tens of megabytes to every install including machines that will
never run an ONNX model, and would tie the runtime version to a rebuild of this repository.

The loader search path is used rather than `NativeLibrary.SetDllImportResolver`, because a resolver
intercepts managed P/Invokes only and the generator library loads the runtime library itself,
natively.

### D6 — Payload acquisition stops being one backend's private business

`Rodel.Inference.Payloads` now owns what is not about any one backend: `PayloadVerification`,
`ReleaseCatalog`, `PayloadFetcher` and `PayloadRecord`. Two copies of a security check drift, and a
second release-asset DTO in a second assembly is the `CS0104` this repository has already paid for.
ADR 0012's rules are unchanged and now apply from one place.

`rin-payload.json` holds a list of assets, because an ONNX Runtime payload will be composed of more
than one archive. The single-asset spelling is still read: changing the shape without that would
turn every already-verified payload on disk into one reporting "cannot say", which is the security
check going quiet — the exact failure the record exists to prevent (Foundry Local
[#906](https://github.com/microsoft/Foundry-Local/issues/906)).

Verified end to end on this machine: `onnxruntime-win-x64-1.28.0.zip` downloaded, its SHA-256
compared against the `digest` the release API published, extracted, loaded by the child, and the
digest printed back by `rin probe`.

### D7 — `runtimes` is the root; each backend takes a directory under it

The configured runtimes path defaulted to `…\runtimes\llama`, so the second backend's payload would
have landed inside the first backend's directory. It is now `…\runtimes`, with `llama` and `onnx`
beneath it — which leaves the llama.cpp payload exactly where it has always been for anyone using
the default. A configured path relocates one level down and is refetched.

No second setting was added. Two backends' native payloads are the same kind of thing under the same
integrity rules, and a second configurable location would be a second answer to a question that
already has one.

### D8 — Deferred, with the reason recorded

**Embeddings and reranking on ONNX Runtime.** The generation library has no embedding API at all —
its `Embedding` block is the input projection for multimodal models, not an output vector — so this
is a separate path over the bare runtime, not a variation of the generation one. The ecosystem data
in the Context argues it is the larger prize; it is not the NPU claim, and it is a second body of
code. Deferred deliberately, not overlooked.

**Intel NPUs through llama.cpp's OpenVINO backend.** Adding one entry to the existing
`LlamaCppPayloadResolver` candidate list would very likely reach an Intel NPU with GGUF and no ONNX
at all. It belongs to the llama.cpp backend, not this one, and mixing two backends' changes into one
feature would make both harder to review.

**Where the vendor execution providers come from.** Measured: the GitHub release archives contain no
provider — `onnxruntime-win-arm64-1.28.0.zip` holds `onnxruntime.dll` and headers and nothing named
`Qnn`. The NuGet package `Microsoft.ML.OnnxRuntime.QNN` (92.1 MB) carries the entire self-contained
Hexagon stack, including `QnnHtp.dll`, `libQnnHtpV73Skel.so`, `libQnnHtpV81Skel.so` and the signed
`.cat` files — which would let this project ship the provider itself and structurally avoid #792's
root cause. But nuget.org exposes no per-package digest through the V3 endpoints that resolve (the
catalog leaf 404s), only an in-package repository signature, which is same-channel by ADR 0012's own
test unless signature verification is implemented. Recorded here as the open question it is, to be
answered when a model actually has to run on an NPU.

## Consequences

`rin probe` reports what a machine can do and prints why. Until a capture arrives from real NPU
hardware, every NPU code path in this repository is exercised by constructed fixtures — which is a
statement about coverage, not a claim of correctness. The first real capture is expected to change
something, and the design is arranged so that it can.
