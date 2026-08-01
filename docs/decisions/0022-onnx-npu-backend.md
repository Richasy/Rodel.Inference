# ADR 0022 — A second backend is proven on hardware nobody has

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

Upstream's own per-provider steering cannot be relied on either — `backend_type` is silently ignored
for QNN ([onnxruntime-genai #1963](https://github.com/microsoft/onnxruntime-genai/issues/1963),
[#1728](https://github.com/microsoft/onnxruntime-genai/issues/1728)) — and Qualcomm's own runner
clamps context to 4096 while ignoring `--nctx` entirely
([qualcomm/GenieX #1138](https://github.com/qualcomm/GenieX/issues/1138)).

### D2a — And "nobody asked" is a fourth answer, not a variant of the third

An empty provider list is produced by four different situations, and only one of them is a statement
about the hardware: no payload was installed; a payload was installed and would not load; the child
that would have asked produced nothing; or the runtime answered and offered nothing. The capture
carries an explicit `status`, and the selector consults it before saying anything about a neural
processor.

This was wrong when first written. With only the device list to go on, an uninstalled payload on a
Copilot+ PC reported `NpuPresentButUnusable` — a confident accusation against a vendor provider on a
machine nothing had examined, which is the same defect this ADR's D2 exists to prevent, committed
inside the fix for it.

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

**The vendor token is text, not a number.** A PCI device names its vendor in hexadecimal
(`PCI\VEN_8086&DEV_7D1D`); a block on a system-on-chip is enumerated by ACPI and names it
symbolically, and the Qualcomm Hexagon NPU on a Snapdragon X Elite is `ACPI\VEN_QCOM&DEV_0D0A`,
installed by `qcnspmcdm8380.inf`. The first version of this parser read hexadecimal digits only, so
it stopped at the `Q` and reported no vendor at all — for the single device this backend exists to
reach — and its test passed because the test invented a numeric Qualcomm identifier. A fixture for
hardware nobody has seen is worth exactly as much as the identifier it was checked against.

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

**Corrected by measurement on real hardware — this payload is not the runtime that reaches a neural
processor.** See D9. The downloaded release remains the fallback, and the loader mechanism above is
exactly what makes swapping the runtime possible.

### D6 — Payload acquisition stops being one backend's private business

`Rodel.Inference.Payloads` now owns what is not about any one backend: `PayloadVerification`,
`ReleaseCatalog`, `PayloadFetcher` and `PayloadRecord`. Two copies of a security check drift, and a
second release-asset DTO in a second assembly is the `CS0104` this repository has already paid for.
ADR 0012's rules are unchanged and now apply from one place.

`rin-payload.json` holds a list of assets, because an ONNX Runtime payload will be composed of more
than one archive. The older single-asset spelling is **not** read: three public properties kept for
ever on a shared package, to save one reinstall on one pre-release machine, is a permanent cost
bought with nothing. It was written, defended in a commit message, and deleted on review.

Verified end to end on this machine: `onnxruntime-win-x64-1.28.0.zip` downloaded, its SHA-256
compared against the `digest` the release API published, extracted, loaded by the child, and the
digest printed back by `rin probe`.

### D6a — What the review changed

The design was reviewed adversarially before the pull request, and four findings changed the code
rather than the prose. They are recorded because each is the kind of defect that survives a green
test suite:

- The Qualcomm vendor token was parsed as hexadecimal, behind a test that invented a numeric
  Qualcomm identifier (D3).
- An empty device list was read as a statement about hardware regardless of whether anything had
  asked (D2a).
- `rin probe --json --install` wrote download progress to standard output before the document,
  corrupting the artifact on the one run — the first, on a machine with no payload — where it
  matters most.
- The child's two streams were drained sequentially with no timeout and no kill on cancellation,
  which deadlocks the moment the child fills the pipe nobody is reading.

Three things were deleted outright: a pinned-provider parameter no caller used, host memory fields
nobody read (and which measured `free == total` on an active machine), and the payload record
compatibility shim above.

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
test unless signature verification is implemented.

**Answered by the first real machine — see D9.** Neither route was needed: Windows Update had already
delivered the provider. Shipping it ourselves is therefore not a trade-off worth making, because it
would replace a Microsoft-signed package the platform keeps current with a copy this repository would
have to chase. What remains open is what a machine with a neural processor and *no* delivered
provider should do, and the answer for now is what it already does: say so, and refuse to pretend the
CPU is the same thing.

### D9 — The vendor provider is delivered by Windows, so it is not downloaded and ADR 0012 does not apply

D8 recorded "where the vendor execution providers come from" as the open question. The first machine
with a neural processor answered it: **they were already installed.** Windows Update had delivered
them as Microsoft-signed MSIX packages, each declaring `PackageIntegrity Enforcement="on"` in its own
manifest:

```
MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8        1.8.68.0   RyzenAILight + VitisAI
MicrosoftCorporationII.WinML.NVIDIA.TRT-RTX.EP.1.8 1.8.24.0   NvTensorRTRTX
WindowsWorkload.EP.AMD.VitisAI.1.8                 1.8.58.0   VitisAI
WindowsWorkload.WinMLShared.5.2                    1.2607.837.0  ONNX Runtime 1.23.5 + DirectML
```

ADR 0012 governs bytes this project fetches. Nothing is fetched here, so the rule is not relaxed —
it does not apply. The platform's own signing and enforcement is a stronger guarantee than a digest
read from a REST API, and it is enforced by the component that installed the bytes rather than by
us. What ADR 0012 *does* carry over is its observability rule: `rin probe` names the package and
version that supplied each provider, and `rin doctor` names the packages Windows delivered, because
an attribution nobody can see is one that can stop being true silently.

**Which ONNX Runtime answers decides how much of this works**, which is why the capture records it
separately from the payload. Measured on an AMD Ryzen AI 9 HX 370 with the same three provider
packages:

| | upstream release 1.28.0 | Windows ML runtime 1.23.5 |
|---|---|---|
| execution providers built in | CPU, Azure | CPU, **DirectML** |
| graphics processors seen before any registration | none | Radeon 890M **and** RTX 5060 |
| `onnxruntime_providers_ryzenai.dll` | registers, NPU visible | registers, NPU visible |
| `onnxruntime_providers_vitisai.dll` | **fails**, error 1114 | registers, NPU visible |
| `onnxruntime_providers_nv_tensorrt_rtx.dll` | **fails**, error 1114 | registers, RTX 5060 visible |
| process exit | **`STATUS_STACK_BUFFER_OVERRUN`** | **0** |

The vendor providers are built against the runtime Windows ships with them. So the Windows ML
runtime is preferred when it is present, the downloaded payload is the fallback, and the capture
says which answered — a machine that quietly ran on a CPU because the wrong runtime was loaded is
the failure this whole backend exists to avoid.

A provider's own directory must be added to the loader search path before registering it. Without
it the NVIDIA provider fails naming `tensorrt_rtx_1_3.dll`, a file sitting beside it in the same
package folder.

### D10 — Packages are found through the package repository, never by listing a directory

`C:\Program Files\WindowsApps` **denies enumeration** to an ordinary process while permitting a known
file inside a package to be opened — measured both ways. So the paths have to come from somewhere
else. They come from the per-user package repository under `HKCU`, which lists every installed
package with its root folder, and each candidate's own `AppxManifest.xml` then declares what it
publishes: the provider's name, its public folder and its library file.

**Reading the declaration rather than recognising vendor libraries by name is what keeps this free of
vendor knowledge.** Measured across 443 installed packages: the extension test matched exactly the
three execution provider packages, while the obvious structural alternative — "a package containing
an `onnxruntime.dll`" — matched thirty-six, including Teams, Photos and eleven copies of the Windows
App SDK. The scan costs 360–500 ms and loads nothing, so `rin doctor` can report it.

The one thing that cannot be discovered structurally is the shared runtime package, which declares
only `Framework`. It is matched by identity name, the result is verified by loading, and the capture
reports it — so a name that stops matching degrades to the downloaded payload visibly.

### D11 — A registration that kills the process is attributed to the provider that caused it

Registering `onnxruntime_vitisai_ep.dll` — a Microsoft-signed library Windows Update installed —
**terminates the process with `STATUS_STACK_BUFFER_OVERRUN`**. Not an exception: .NET cannot catch it,
and a `try`/`catch` around the call is decoration. This is ADR 0001 D2's red line demonstrated by the
platform itself rather than argued from upstream issues.

Because the probe already runs in a child, the fault is survivable — but only if it can be
*attributed*, or the machine with the neural processor is precisely the machine that gets no capture
at all. The child therefore prints a marker naming each provider and flushes it **before** attempting
the registration; the parent reads the markers, and when the child dies without answering it excludes
the provider named by the last marker and runs the child again. Bounded by the number of providers,
one retry in practice, and the excluded provider is recorded in the capture with the reason.

The distinction is kept sharp: on this machine one provider ends the process and another refuses with
`Access is denied`. Reporting the second as the first was an actual defect during development, caused
by a `catch` filter that did not name `OnnxRuntimeException` — the exception then went unhandled, and
an unhandled exception is indistinguishable from a native fault when all you have is an exit code.

**No deduplication rule was added.** Three packages made five declarations of which three named
`VitisAIExecutionProvider`; the runtime offered that provider exactly once and reported the redundant
registration as an ordinary error. A rule for choosing between them would exist only to disambiguate
something the runtime already decides.

### D12 — A model runs, and the runtime that carries the provider is not always the one that loads it
The point of the probe is to predict whether a model can run, so a model was run. Measured on the AMD
machine: `amd/Qwen2.5-Coder-7B-Instruct_rai_1.8.0_npu_16K` (9.32 GB, 43 files) loads in **9.7 s** and
generates at **≈9.8 tokens per second** on the neural processor, confirmed against Task Manager's NPU
utilisation. Enumeration is not execution, and until this ran the claim was that ONNX Runtime
*reported* a neural processor.

Two facts fell out of it that the enumeration could not have shown.

**There is no silent CPU fallback here, and that is a property of the model.** Its `genai_config.json`
carries `provider_options: [{"RyzenAI": {…}}]`, so without that provider registered the load fails
outright with `Error 126` rather than quietly running somewhere slower. The failure mode ADR D2 was
written against does not arise for this class of model; D2 still stands for the case it was written
for, which is a model that *has* a CPU variant.

**The ONNX IR version is a second, independent axis.** The model declares IR 13, and:

| runtime | version | max IR accepted | loads this model |
|---|---|---|---|
| bundled with onnxruntime-genai 0.14.1 | 1.23 (built 2025-09) | 11 | no |
| delivered by Windows ML | 1.23.5 (built 2026-03) | **11** | no |
| upstream release | **1.28.0** | **13** | **yes** |

So the runtime that carries the execution provider a model needs can be the runtime that refuses to
load it. D9 preferred the Windows ML runtime on the evidence of which providers would *register*;
that evidence was real and incomplete, because registering a provider and loading a model are
different questions and this repository had only asked the first.

**The ceiling is measured, not tabulated.** It is `ONNX_NAMESPACE::Version::IR_VERSION`, a constant
compiled into the runtime (`onnxruntime/core/graph/model.cc`), and no C API reports it —
`Graph_GetOnnxIRVersion` reports what a *model* declares. A version-to-ceiling table would be a
second source of truth that upstream can invalidate without telling anyone, so `rin probe` offers the
runtime a hand-built eighty-byte model at each IR version and reports the highest it accepts. The
other half is free: `ir_version` is field 1 of `ModelProto`, so a model's requirement is the first two
bytes of the file and needs neither a protobuf library nor a read of a multi-gigabyte artifact.

What this does **not** yet do is choose a runtime using both axes. The comparison is now reportable —
`accepts models up to ONNX IR 11` against a model declaring 13 — and acting on it belongs with the
inference path, where a model is actually being loaded.

The ceiling also turns out to be a published chain rather than a quirk, which is worth recording
because it means a machine's answer is predictable before it is measured:

| ORT | pins ONNX | `IR_VERSION` | ships as |
|---|---|---|---|
| 1.23.x | v1.18.0 | **11** | Windows ML 1.8.x |
| 1.24.x | v1.20.1 | **13** | Windows ML 2.x |
| 1.28.x | v1.22.0 | **13** | upstream release |

Verified from `cmake/deps.txt` on each release branch and `onnx/onnx.proto` at each tag. The
measurement is kept anyway: a table is a second source of truth that upstream can invalidate without
telling anyone, and the measurement costs milliseconds.

### D13 — One discovery mechanism covers every vendor, and one thing it cannot see

The question the AMD machine could not answer alone is whether Intel and Qualcomm need code of their
own. Checked against Microsoft's own documentation and the `winml-cli` sources:

| | AMD | Intel | Qualcomm |
|---|---|---|---|
| catalog package | `…WinML.AMD.NPU.EP.1.8` | `…WinML.Intel.OpenVINO.EP.1.8` | `…WinML.Qualcomm.QNN.EP.1.8` / `.QNN.EP.2` |
| OEM package | `WindowsWorkload.EP.AMD.VitisAI.1.8` | `WindowsWorkload.EP.Intel.OpenVINO.1.8` | — |
| provider name | `VitisAIExecutionProvider` | `OpenVINOExecutionProvider` | `QNNExecutionProvider` |
| same manifest contract | yes | yes | yes |

**So discovery needs nothing per vendor**, which is the payoff for reading each package's own
declaration rather than recognising libraries by name. It also confirms a decision that looked
arbitrary: the scan does not filter package names at all, and Intel is delivered through *two*
families — an implementation that filtered on the `MicrosoftCorporationII.WinML.` prefix would find
Intel's NPU on some machines and not others. This repository already sees both families on the AMD
machine, because `WindowsWorkload.EP.AMD.VitisAI.1.8` is the same OEM channel.

**Model acquisition needs per-vendor knowledge and there is no way around it.** The three are
different artifacts in different repositories: AMD ships pre-compiled `dd_metastate_*` state with
`provider_options: [{"RyzenAI": …}]`; Qualcomm ships an EPContext model plus a context binary
compiled for a specific Snapdragon SKU, keyed `"QNN"`; Intel ships an ordinary `model.onnx` keyed
`"OpenVINO"` with `device_type: "NPU"`, which is the only one of the three where one artifact also
runs on that vendor's CPU and GPU. No single artifact runs on all three, so "which variant does this
machine need" is a real question the model layer has to answer — and it is exactly what the
`EpSelection` outcome is for.

**Execution needs nothing per vendor.** `onnxruntime-genai` dispatches on the provider key inside the
model's own `genai_config.json`, and the model and its config are inseparable.

**What the scan cannot do is see an execution provider that has never been installed.** Windows ML's
`ExecutionProviderCatalog` enumerates providers whose hardware is present but whose package has not
arrived, and `EnsureReadyAsync` can trigger the download. Reading the package repository is blind to
that state, which is likely the *normal* state for a new Qualcomm or Intel machine that has never run
an AI workload — and this repository would report it as `NpuPresentButUnusable`, correctly and with
no remedy.

Not closed here, deliberately. The download path is unreliable in its own right — WindowsAppSDK
[#6072](https://github.com/microsoft/WindowsAppSDK/issues/6072) is `EnsureAndRegisterCertifiedAsync`
returning `NotPresent` on hardware it recognises — and Qualcomm additionally needs a Hexagon driver
that Windows Update does not deliver at all (Foundry Local
[#67](https://github.com/microsoft/Foundry-Local/issues/67)). Reaching it means taking a WinRT
dependency this backend has so far avoided. It is recorded as the next question, with a machine
required to answer it.

## Consequences

`rin probe` reports what a machine can do and prints why, and on the first machine with a neural
processor it now reports the neural processor.

**The prediction below was written before any NPU hardware existed for this project, and the hardware
confirmed it exactly, then went further.** It is left standing because it is the record of what was
guessed against what was measured.

> The first Snapdragon capture is expected to change something. Known in advance: only the plain
> runtime is fetched today, and it carries no vendor execution provider (D8), so a machine whose
> provider has not been separately delivered will report `NpuPresentButUnusable` — correctly, and
> without yet being able to do anything about it. Only a `win-x64` AOT publish is gated, so a
> `win-arm64` build has never been produced; that is the next thing to add.

The machine was an AMD Ryzen AI 9 HX 370 rather than a Snapdragon, and it reported exactly
`NpuPresentButUnusable`. What was not anticipated is that the remedy was already on the machine: the
providers had been delivered by Windows Update and needed only to be found and registered (D9, D10).
Registering them moved the same machine from one usable device to seven — including both graphics
processors, which the downloaded runtime could not see either.

Three things the hardware changed rather than confirmed:

- The downloaded, digest-verified payload is the *fallback* runtime, not the primary one (D9). This
  reverses part of D5, which was reasoned correctly from what could be measured without an NPU.
- A signed, platform-delivered execution provider can terminate the process on registration (D11).
  Process isolation stopped being an argument from upstream issue trackers and became the thing that
  produced a capture at all.
- `System.Text.Json` leaves an absent collection null rather than at its property initializer, so a
  capture written by an older build broke the first reader that expected a list. Every list on the
  capture is now guarded where it is assigned — which is what makes "taken once, pasted back,
  asserted for ever after" true rather than aspirational.

Still open: `win-arm64` has never been published, and no model has run. The AMD generative models are
pre-compiled per Ryzen AI version and there are three of them at the version this machine's provider
reports, so the inference work has a narrow target to aim at and should not assume a wide one.

> **Update (2026-07-29) — inference was priced and deferred, and this is what it costs.**
>
> Inference was scoped as the next feature, researched, and stopped before implementation. Recorded
> here rather than as a to-do, because the reasons are about the shape of the problem and will not
> change by waiting.
>
> **Measured, so it need not be measured again.**
>
> - `microsoft/onnxruntime-genai` release assets carry a populated `digest`, so ADR 0012 applies to
>   a generation payload unchanged. `onnxruntime-genai-0.14.0-win-x64.zip` is 16.0 MB and holds
>   `onnxruntime-genai.dll` (6.2 MB), headers and a pdb — and **no `onnxruntime.dll`**. It binds to
>   whatever runtime is on the loader path, which is exactly what D9's resolution already produces.
> - **The `-winml` asset is mispackaged upstream.** It extracts to a directory named
>   `onnxruntime-genai-0.14.0-win-x64-**cuda**` and carries `onnxruntime-genai-cuda.dll`. An
>   extractor that derives the payload directory from the asset name would install the CUDA build
>   while believing it had installed the Windows ML one.
> - Only `Microsoft.ML.OnnxRuntimeGenAI.Managed` is referencable: 0.29 MB, managed-only. The full
>   `Microsoft.ML.OnnxRuntimeGenAI` is **199 MB**, because it carries the Linux and mobile natives.
> - **The managed binding publishes clean under NativeAOT.** Measured with `OgaHandle`, `Config`,
>   `Model`, `Tokenizer`, `TokenizerStream`, `GeneratorParams`, `Generator` and `Sequences` all
>   reachable: zero IL warnings, a 0.96 MB binary that runs and exits 0. Its `[DllImport]` interop
>   reads like an AOT problem and is not one. So the worker stays `rin.exe` — the same executable
>   `--onnx-probe-worker` already is — and no second binary is needed.
> - The generation library has **no embeddings API, no token accounting and no cancellation token**.
>   Termination is `SetRuntimeOption("terminate_session", "1")` set from another thread, and
>   disposing a running generator from another thread is an access violation. Usage would be
>   `TokenCount()` read before and after.
> - `Tokenizer.ApplyChatTemplate(template, messages, tools, add_generation_prompt)` takes the Jinja
>   template as a **caller-supplied string**. It does not read `tokenizer_config.json`, so the
>   control plane would own template resolution — including for tools, which the template renders.
>
> **Why it is deferred.**
>
> - **There are three model layouts, not one, and nothing declares which a machine needs.** The
>   standard layout puts a self-contained variant in a subdirectory —
>   `microsoft/Phi-4-mini-instruct-onnx` ships `cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4`
>   (4.57 GB) and `gpu/gpu-int4-rtn-block-32` (3.18 GB). AMD's are flat repositories carrying a
>   `model.bin` beside hundreds of `dd_metastate_*` pre-compiled kernels, 40–50 GB for one model.
>   Qualcomm's are pipelines of eight EPContext shells over four `weight_sharing_model_*.serialized.bin`.
>   The only thing that says which provider a directory needs is its own `genai_config.json`; no
>   repository publishes a machine-readable map from hardware to variant. Foundry Local answers this
>   with a server-side catalog, and [#882](https://github.com/microsoft/Foundry-Local/issues/882) is
>   that catalog returning 43 CPU-only variants on a Snapdragon X Elite whose QNN provider loads.
> - **The model store would have to make an exception for it.** Hugging Face publishes SHA-256 only
>   for LFS-tracked files. Measured: `amd/Qwen2.5-Coder-7B-Instruct_rai_1.8.0_npu_16K/genai_config.json`
>   is not LFS and carries only a git blob SHA-1, while the same file in
>   `microsoft/Phi-4-mini-instruct-onnx` is LFS and carries `lfs.oid`. A GGUF model is one or a few
>   large files that are always LFS; an ONNX model is a directory of thirty small files and two large
>   ones. "No digest, no install" — reaffirmed for backend payloads in ADR 0012 — meets its first
>   real counterexample here, and the answer has to be designed rather than assumed.
> - **The hardware that would verify it is not here.** The development machine is an Intel i9-10900X
>   with a Quadro P620, and `rin probe` reports `CPUExecutionProvider` alone. A backend verified only
>   on the CPU provider would be verified on the one path llama.cpp already serves better, while the
>   NPU claim — the entire reason this backend exists — stayed a fixture.
>
> **One thing the development machine did settle.** D11 is not AMD-specific. Registering
> `MicrosoftCorporationII.WinML.NVIDIA.TRT-RTX.EP.1.8`'s provider fails with error 1114 and takes the
> child process down with `0xC0000409`, on a machine with no neural processor at all; the parent
> excluded it and the second attempt produced a capture. A second vendor, a second silicon family,
> the same fatal registration and the same recovery.

### D14 — Inference exists, as a CUDA-first slice, and the launch target is explicit

Status: Accepted. Date: 2026-08-01.

The 2026-07-29 note above priced inference and deferred it. It is now built as the internal worker
and runtime foundation (PR A): a machine with a CUDA GPU can load an ONNX Runtime GenAI model in a
supervised worker and generate. The NPU path (D2–D13) is unchanged and dormant; this slice is CUDA
first because that is the hardware this project has, and it is the path a worker/runtime seam can be
proven on before the neural processor is reachable.

**Verified on an RTX 4090.** The official ORT 1.28 CUDA 12 release, the GenAI 0.15 CUDA release and
`microsoft/Phi-3-mini-4k-instruct-onnx` `cuda-int4-rtn-block-32` load and run CUDA-only with
`Config.ClearProviders(); AppendProvider("cuda"); device_id=0; enable_cuda_graph=0`. First load
2594.4 ms, TTFT 4.4 ms, 180.54 tok/s; warm load 1375.0 ms, TTFT 2.7 ms, 254.89 tok/s. The native
directories are both archives' `lib` folders on the loader search path — the GenAI `lib` carries
`onnxruntime-genai.dll` and `onnxruntime-genai-cuda.dll`, the ORT `lib` carries `onnxruntime.dll` and
its provider libraries.

**The CUDA 12 versus 13 choice is behavioural, never a driver-version table.** The same machine's
display driver reports a UMD of 13.3 while the installed toolkit is 12.9, and the CUDA 13 ORT build's
provider imports `cublas64_13.dll`, which is absent — so CUDA 13 fails to load and CUDA 12 runs. A
driver-version table would have chosen the broken one. The runtime therefore offers `cuda13`, `cuda12`
then `cpu` as candidates and lets a load probe pick the one that actually comes up; a failure moves to
the next tuple, and every reason is kept for the error raised when none works. This is D12's "a model
runs" measured on a second silicon family, and it reaffirms ADR 0016 D4's refusal of a driver table.

**ORT and GenAI are one version-locked payload tuple, never resolved independently.** The generation
library and the runtime it calls are released in lockstep and only tested together, so a tuple pins
ORT 1.28.0 and GenAI 0.15.0 as one decision. This is a *composite* payload — two digest-verified
archives installed into one directory whose install record lists both — kept separate from the
`rin probe` ONNX Runtime store by an `onnxgenai-` prefix, so `rin probe --install` is unaffected. The
native directories are discovered from the archives' contents, not composed from asset names, because
upstream's GenAI archive extracts to a directory whose name does not always match the asset (the
`-winml` asset lands in a `-cuda` directory).

**This corrects D5's "the worker stays `rin.exe`".** That the same executable *can* host the worker is
true and is what PR A ships — the Server relaunches itself with a hidden `--onnx-genai-worker` switch,
framework-dependent passing the managed assembly and NativeAOT passing nothing, exactly as
`ProbeCommand` does. But "the same `rin.exe` is sufficient" is too strong: the launch target is now an
explicit value the runtime is given, not a hard-coded self-relaunch. The Server self-hosts for manual
validation now; the NuGet SDK's Embedded mode (ADR 0008) still needs a *packaged* worker binary,
which PR B supplies as a different launch target through the same seam. The managed GenAI binding
publishes clean under NativeAOT despite its `[DllImport]` interop (measured: `rin.exe` grew to
28.38 MB), so no second executable is needed to host the worker — but the seam is what keeps that a
choice rather than an assumption.

**Device memory is measured by NVML from the worker, and "unknown" is not "zero".** WDDM exposes no
per-process device usage, so the worker reads NVML free memory before and after `Model` construction
and reports the positive delta as the load's device footprint — a measurement, when it is positive.
NVML is `nvml.dll`, driver-shipped in System32, and it can be absent or refuse; a missing reading or a
non-positive delta is reported as **unknown**, never as a measured zero. This propagates to a new
`DeviceMemoryKnown` flag on `WorkerMetrics` and `ResidentModel`: the scheduler excludes an
unknown-footprint resident from *automatic* eviction candidates — unloading it to make room cannot be
shown to free any — while still expiring it by keep-alive and unloading it on explicit demand. The
canonical device is `CUDA0`, which is NVML index 0 on the single-accelerator machine this slice
targets; NVML's PCI ordering versus CUDA's compute-capability ordering is a PR B concern for
multi-GPU hosts, documented rather than hidden. For the admission budget, NVML failing means the
runtime returns a profile with no device — "no budget" — and the scheduler's honest no-plan path
launches rather than planning against an invented number.

**The first slice is single-flight, by decision rather than omission.** A worker loads one model once
and stays alive across sequential requests; the parent serialises `InferAsync` with a semaphore, and
the worker still runs each generation on its own task so a cancel can reach the active generator.
Cancellation is `Generator.SetRuntimeOption("terminate_session", "1")` set on the active per-request
generator under a lock — never a concurrent `Dispose` (upstream `test/c_api_tests.cpp:936`) — and if
the worker does not stop within a bounded grace its tree is killed and it is marked unhealthy. An end
of stream with no terminal frame is a crash, not a completion. `EmbedAsync` and `RerankAsync` throw
precise not-supported errors, tool-bearing and media requests are refused locally rather than dropped,
and only `Chat` and `Completion` are claimed — constrained output (`OutputConstraint`) is deferred, so
`StructuredOutput` is not advertised. Unload is process exit, because `Dispose()` on a GenAI model
leaves device memory behind and the next load grows (onnxruntime-genai
[#1773](https://github.com/microsoft/onnxruntime-genai/issues/1773)) — the same conclusion the
llama.cpp `--sleep-idle-seconds` measurement already forced.

**`ProcessJob` moved to the abstractions floor.** Both backends launch worker processes and both need
the same Job-Object supervision, and the ONNX backend must never depend on the llama.cpp backend — so
`ProcessJob` is now an internal helper in `Rodel.Inference.Abstractions` with `InternalsVisibleTo` for
both runtimes and the tests, preserving zero dependencies and no public API.

### D14a — What the PR A review changed

Status: Accepted. Date: 2026-08-01.

A review of the PR A slice found several places where a decision worked but was not defensible, and
several correctness gaps behind passing tests. Each is corrected here.

**The memory estimate is an incomplete lower bound, not a padded prediction.** The first version
summed three terms, the third of which — `hidden_size × context × 2` — was an *invented* compute
coefficient, admitted in its own comment as unmeasured. This repository forbids shipping such a
coefficient (ADR 0003 D1; the llama.cpp compute term was measured against three real loads before it
shipped). So the compute term is now reported as **zero** and the estimate carries a new
`MemoryEstimate.IsComplete = false`. The transient working set of an exported ONNX graph is unknown
until it is measured on hardware this project does not yet have, and stating that honestly is better
than a number that reads as precise. An incomplete estimate is not a fit decision: `SchedulerPolicy`
never evicts against it or claims it fits — it returns the same honest Load/no-plan outcome as the
null-hardware path — and `ModelFitPlanner` offers no numeric remedy from it, because every remedy is
a smaller number searched against a total known to be too low. `IsComplete` defaults to true, so the
llama.cpp estimator, which prices every term, is unchanged.

**A payload is complete only when every native library the tuple needs is present.** `Find` accepted
a directory holding *either* generic library; it now requires **both** `onnxruntime.dll` and
`onnxruntime-genai.dll`, and an accelerated tuple additionally requires
`onnxruntime_providers_cuda.dll` and `onnxruntime-genai-cuda.dll` — without them a CUDA load fails
deep inside a real worker rather than at install. Completeness is validated in the staging directory
*before* publish, and the install record is written into staging too, so the published directory is
complete the instant it appears and a rejected extraction leaves no install directory for the next
run to mistake for a working one.

**The probe touches native on every path and measures the IR ceiling.** The CPU probe previously
returned ready without loading anything, so a broken CPU payload looked usable. The probe now loads
the plain CPU ONNX Runtime path (to measure the IR ceiling through `OnnxDeviceEnumerator.MeasureIrCeiling`)
and P/Invokes the generation library through a safe `Utils.GetCurrentGpuDeviceId()` call, so a tuple
whose `onnxruntime-genai.dll` is missing or built against a different ONNX Runtime is rejected in the
short-lived probe rather than seconds into a real load. The CUDA provider still behaviourally loads.
`StartWorkerAsync` reads the model's declared IR version once and, for each candidate, rejects it
with an exact reason — *the model declares ONNX IR 13, but this runtime accepts at most IR 11* —
before constructing a `Model`, falling through to the next candidate and preserving every reason.

**Chat is claimed only when a chat template exists.** Capabilities were hard-coded to
`Chat | Completion`. Chat is now derived from a non-empty `chat_template` in a `tokenizer_config.json`
at the exact model root; a model without one is `Completion` only. Correspondingly the worker no
longer catches a template failure and concatenates the raw message text — a model with no chat
template answering a chat request is an explicit request failure, not a plausible-but-wrong prompt
passed off as an answer.

**The model root is the directory itself, and its size cannot be under-counted.** The inspector no
longer recurses to find a `genai_config.json` in a subdirectory — a parent holding several variants
would otherwise load an arbitrary one the caller never named — and `TotalSize` now fails explicitly
on a file it cannot read rather than omitting it, because a silently omitted file under-counts the
footprint and lets a model that does not fit be reported as one that does.

**Worker ownership transfers only on a ready frame.** The startup handshake leaked the process and
its Job handle when the caller cancelled mid-handshake: ownership passed to the channel only on the
happy path, and cancellation propagated without killing the tree. The handshake is now a seam that
runs a discard — kill the tree, dispose the process, job and stderr drain — on every path except a
ready frame, asserted deterministically with fakes. The stderr drain is bounded to a short tail
rather than accumulating for the worker's life, and its task is owned and observed rather than
dropped: on success the channel holds it and drains for the worker's lifetime; on failure it is
awaited after the kill, so it is never unobserved and never deadlocks.

**The stop-sequence scan is bounded.** A stop spanning several token fragments leaked its prefix,
because the scanner emitted everything up to the current end and searched the whole output on each
token. It now withholds only the longest suffix that could still become a stop, emits everything
before it, and flushes the withheld text when generation ends without a match — bounded by the
longest stop, not by the output length.

### D14b — A secure loader means CUDA dependencies must be added explicitly

Status: Accepted. Date: 2026-08-01.

D14a's completeness check verified that the payload's own libraries were present, and D14's
behavioural probe verified that the provider loaded. A first real hidden-worker run on the RTX 4090
showed both were necessary and neither was sufficient: model inspection succeeded, then **both** the
CUDA 13 and CUDA 12 candidates failed in the provider probe with
`OrtSessionOptionsAppendExecutionProvider_Cuda: Failed to load shared library`, and the CPU candidate
then failed correctly because the model's `genai_config.json` requires CUDA. The separate verified
proof had succeeded only because it added **three** native search directories — the ONNX Runtime
`lib`, the GenAI `lib`, and `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin` — while the
worker added only the first two.

**The official ORT archive does not carry the CUDA toolkit.** Inspected PE imports: the CUDA 13
provider imports `cublas64_13.dll` and `cublasLt64_13.dll`; the CUDA 12 provider imports
`cublas64_12.dll` and `cublasLt64_12.dll`. The machine has `CUDA_PATH=…\v12.9` with the CUDA 12
libraries and no CUDA 13 libraries at all — so CUDA 12 could load if its toolkit `bin` were on the
search path, and CUDA 13 genuinely cannot load on this machine. A driver whose reported UMD is 13.3
does **not** imply a CUDA 13 toolkit is installed; this is the same lesson D14 recorded for the tuple
choice, now recorded for the dependency it implies.

**Why the toolkit `bin` is not found automatically.** `OnnxNativeLoader` deliberately calls
`SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`, which removes the broad process `PATH`
so a payload cannot pick up an arbitrary DLL from anywhere on the machine. That is a security
property worth keeping, and it is exactly why the CUDA runtime libraries — which live outside the
payload — must be added *explicitly* rather than relied upon to be on `PATH`. Restoring the broad
`PATH` search would undo the secure loader and is refused.

**The resolver is behavioural and searches only trusted CUDA roots.** For a CUDA tuple it reads the
required libraries by the tuple's toolkit major (cuBLAS and cuBLASLt for 12 or 13 — never a driver
table), then searches, in order: version-specific `CUDA_PATH_V*` variables, `CUDA_PATH`, and the
standard `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*` installations (bounded and filtered) —
never the whole `PATH`, and with no user-configurable knob. A directory qualifies only when it holds
every required library; the first qualifying one is added to the worker's `--native` arguments
alongside the payload directories. A CUDA tuple whose toolkit is absent is refused **before a process
is spawned**, with a candidate-specific reason that names the missing libraries and, when a
different-major toolkit is present, says so — turning `Failed to load shared library` into *the CUDA
13 build imports `cublas64_13.dll`, and only `cublas64_12.dll` is installed*. The CPU tuple adds
nothing. The dependency directories are launch arguments only: they never enter the payload's native
directory set or its install record, so completeness and integrity stay about the archive alone.

**The real parent-to-worker path found one more byte that an in-memory protocol test cannot.** After
CUDA 12 loaded, the first inference command was rejected with `0xE9 is an invalid start of a value`.
Launching the worker directly and writing the same JSON from Python worked byte for byte: the
difference was `ProcessStartInfo.StandardInputEncoding = Encoding.UTF8`, whose stream writer emits a
UTF-8 byte-order mark before its first payload. That preamble became part of the first line-delimited
JSON frame. The pipe now uses `new UTF8Encoding(false)` explicitly, and a test pins that its preamble
is empty.

The same run exposed the other half: stdout had been set to UTF-8, but `Console.In` still used the
Windows console input code page. JSON punctuation is ASCII and survived, so a Chinese prompt was
silently decoded into different valid text rather than rejected. Both parent and child now set input
and output to the same no-BOM UTF-8 encoding; a real non-ASCII worker frame is part of the manual
gate because an in-memory serializer test never crosses the console decoder.

With both fixes in place, the production-shaped hidden path — parent runtime, version-locked payload
selection, framework-dependent self-relaunch, Job Object, stdio protocol, canonical events — loaded
the same Phi-3 model through the CUDA 12 candidate and completed normally. A raw worker capture
reported **3,596,578,816 bytes** of device allocation from the NVML load delta and generated eight
tokens in **34.37 ms** (about **233 tok/s**); the parent path streamed a 48-token answer and a normal
terminal frame. CUDA 13 was rejected before launch because its required toolkit libraries were
absent, so this also verifies the behavioural fallback rather than only the worker once selected.

---

## Update — 2026-08-01 — the product integration (PR B)

PR A ended with the backend able to load a CUDA model behind a hidden switch. This slice makes an
ONNX Runtime GenAI variant a first-class model: pulled, listed, shown, fitted and run through the
same CLI, served by the daemon, and used through the Embedded/Client SDK — under the *same* model
reference grammar and the *same* protocol surfaces. It changes no history above; these are additions.

### D15 — One scheduler, a runtime per format, and one resident table across both

The scheduler no longer holds a single runtime. It holds a `format → runtime` registry and chooses
the backend from `ModelArtifacts.Format`; the single-runtime constructor stays for the tests and a
single-backend deployment, routing every format to one runtime exactly as before. One resident table
spans both backends, so keep-alive, explicit unload and cross-backend eviction remain coherent — a
llama.cpp CUDA worker and an ONNX CUDA worker contend for the same device, and canonical `CUDA0`
means that one device in this single-GPU slice. A worker's reuse and failure keys carry its runtime
id, so two backends can never reuse or be confused for each other's worker, and a resident records
its `Backend` so `/ps` stays explainable. PR A's rules survive intact: an incomplete ONNX estimate is
a floor that cannot justify an eviction or an admission, and a resident whose device footprint is
unknown (NVML unavailable) is never an automatic victim. Multi-GPU canonical mapping is deferred, not
invented.

### D16 — Format is recorded, source digests are verified, and an ONNX model is a presented directory

`ModelManifest` gains an explicit `Format` and an `OnnxRoot`; a manifest written before they existed
has neither key and deserializes as GGUF with unchanged behaviour, so the backend is never inferred
from a file extension at load time. A GGUF weights file is LFS-backed and carries a content SHA-256,
but the small files an ONNX variant is made of — `genai_config.json`, the tokenizer, the inert
`.py` — are ordinary Git blobs, and Hugging Face publishes only their Git object id. So `ModelFile`
carries either the LFS SHA-256 or the Git blob SHA-1 (`oid`), the tree is read at the **immutable
commit** (never mutable `main`) so those ids describe fixed content, and a non-LFS file is verified
against `SHA1("blob {size}\0" + bytes)` exactly as Git computes it, from the TLS-authenticated tree
API. Only after that passes is the file re-hashed to the SHA-256 the store addresses by; a SHA-1
never reaches a blob path, and `ModelLayer` records both the local digest and the source digest when
they differ. An ONNX model is then presented as a directory — its own `OnnxDirectory`, not
`SplitModel` — laying each blob out under its exact relative path with hard links, identity derived
from the sorted set of (relative path, local digest) so two names for the same file set share one
directory. Materializing is a write, so it happens at pull time, keeping `LocalService` read-only
(ADR 0009). Every remote path is validated against traversal, drive letters, rooted paths and empty
segments before it touches disk.

### D17 — A variant is named, never chosen

An ONNX repository declares itself by carrying one or more `genai_config.json` files; a GGUF
repository never does, which is what routes between the two and leaves GGUF quantization selection
byte-for-byte unchanged. The variant a caller wants is named by the existing reference **tag**, which
is the variant's leaf directory (`hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32`) —
the reference grammar is unchanged and a tag still carries no slash. With several variants and no
tag, the reference is refused with the leaves listed; the choice is never made on hardware or
popularity, the same stance a short name takes. `ModelResolution` carries the variant as its own
typed shape rather than overloading the GGUF shard/projector fields, so no field silently means two
things. A `.py` under the root is stored as inert content and never executed. ModelScope is
unchanged; ONNX is HF-first in this slice.

### D18 — The provider in the config is a requirement, and an NPU model is refused, not downgraded

A vendor-compiled model names its execution provider in `genai_config.json`, and that provider is a
requirement. A `cuda` model may use the CUDA 12/13 tuples only and **never** falls through to the CPU
tuple — the silently-slower failure Foundry Local
[#792](https://github.com/microsoft/Foundry-Local/issues/792) and ollama
[#14258](https://github.com/ollama/ollama/issues/14258) both record. A CPU/empty-provider model uses
the CPU tuple only. A model that requires a vendor NPU provider (`dml`, `qnn`, `VitisAI`, `OpenVINO`)
is refused **before any payload is fetched**, with a precise reason naming the hardware that still
needs validation — NPU **detection** stays (D1–D13), NPU **inference** does not, until it is
validated on real hardware. An NPU model is never silently run on CUDA or the CPU instead. Because
the ONNX compute working set is not priced, `rin fit` and `rin run` label the ONNX memory a **lower
bound** and print no fits / does-not-fit verdict and no numeric remedies for it — a floor cannot
support either, and the worker is the authority on what it can place.

### D19 — A third executable, because Embedded mode cannot host the worker

The ONNX Runtime GenAI library is loaded in-process, so it must live in a worker child (D4). The
llama.cpp backend gets that child for free from upstream's `llama-server`; ONNX Runtime ships only a
library, so the worker is *ours* to host. `rin.exe` can host it by relaunching itself — its `Program`
routes the worker switch — but an arbitrary NuGet consumer of `Rodel.Inference` running an **Embedded**
engine cannot: relaunching the consumer's own application with a hidden switch is the
`ProcessPath`-is-`dotnet` trap `ProbeCommand` already documents, aimed at the wrong process. So the
worker ships as a **third executable**, `rin-onnx-worker` — a NativeAOT console binary that does only
`OnnxGenAiWorkerHost.Run` when handed the worker switch and refuses everything else, loading no native
code otherwise (measured: **3.31 MB**, published clean with zero IL warnings, `--help` prints a
refusal and exits 64 without loading the generation library). It is analogous to the tray being a
separate executable (ADR 0011), but for the opposite reason: the tray is separate because of the GUI
subsystem, this because of process isolation and where the host lives. It is located from the
resolved package assets — beside the application, or under `runtimes/<rid>/native/` — never from
`PATH` or an installed service; a consumer that cannot find it gets a precise missing-worker error at
load, not a wrong process. A NativeAOT binary cannot be built inside another project's `publish` or
`pack`, so it is published separately and injected through the `$(RinOnnxWorkerBinary)` property: the
Server publish places it beside `rin.exe` (measured 28.86 → 32.17 MB combined, +11%), and the facade
package packs it under `runtimes/win-x64/native/`, both no-ops when the property is unset so the
ordinary cross-platform build and dev-time pack stay green. `build/pack-onnx-worker.ps1` drives and
verifies the whole flow; no binary is committed.

### D20 — The product path was run, and identity belongs to the directory

Status: Accepted. Date: 2026-08-01.

The integration was not accepted on unit tests or on the hidden worker. The public path pulled
`microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32` at commit
`5f5f794c1c23c9d5ee142af85df02a6cc52d6945`: **2.1 GB, 10 files**. Three LFS files matched their
published SHA-256; seven ordinary Git blobs matched their immutable-tree SHA-1 and were then stored
under locally computed SHA-256. The directory materialized as hard links, and `rin list`, `show`,
`fit` and `run` all read it through the ONNX backend. The CLI loaded in 2.4 seconds, reported a
3.3 GB NVML allocation, and generated. A daemon then served the same resident model through OpenAI
Chat Completions, OpenAI Responses and Anthropic Messages; the protocol-specific length finish
reasons and usage all survived the canonical stream.

**A directory model's digest is the directory identity.** The first implementation put
`manifest.GetModelLayer().Digest` in `ModelId`, which for this model is the 306-byte
`added_tokens.json`. `/ps` consequently presented that small file's hash as the identity of 2.1 GB
of model content. It now uses the same SHA-256 over the complete sorted
`(relative path, local digest)` set that names the presented directory:
`sha256:d44bf990e7dc1ed6fe2479f1bd948e98802771588637eec16a6c0e54949df030`.
The first-file check in `fit` and `show` was corrected at the same time: every layer must still be in
the CAS, just as `ModelLocator` already required.

**The hardware probe is model-aware where a provider is part of the artifact.** A model-independent
probe is still the right answer for service health and for llama.cpp. It is wrong for an ONNX CPU
variant: probing CUDA and painting the lower bound onto `CUDA0` describes a device the worker will
never use. `IInferenceRuntime` therefore has a separate `ProbeModelHardwareAsync` defaulting to the
ordinary probe; the ONNX runtime overrides it, reads the provider requirement first, and probes only
that family. An unsupported QNN/VitisAI/OpenVINO/DirectML model is refused before a probe or payload
download.

**A common option is not automatically a supported option.** The exported graph fixes the provider,
context allocation and cache representation, and the first worker ignored `ContextLength`,
`GpuLayers`, batch, device, parallel and KV-cache options while the plan priced some of them. The
CUDA-first slice now accepts only the default generation load plus scheduler-side keep-alive.
`--ctx`, `--gpu-layers`, `--parallel`, non-F16 cache, explicit devices and embedding/rerank purposes
are refused before worker launch. Per-request sampling and `max_tokens` remain supported.

**A mixed repository keeps GGUF addressable.** Detecting any `genai_config.json` originally routed
the whole repository to ONNX. Resolution now sends only an exact variant-leaf tag to ONNX; an
existing GGUF quantization, including the no-tag preference order, stays on the old path. A tag that
names both formats is refused as ambiguous. Tags themselves are one name and reject slash or
backslash before they reach manifest path construction.

**Packaging is tested by consuming, not inspecting.** The first packaging script packed only the
facade and found the worker entry inside it, while the resulting package could not restore because
its five project-reference packages were absent from the feed. The gate now packs every packable
project, then an external application restored `Rodel.Inference` from that feed and ran the model in
forced **Embedded** mode using the worker under `runtimes/win-x64/native`. The same package then ran
in **Client** mode against a published daemon whose worker was beside `rin.exe`. Both completed, and
stopping either owner left no worker process.
