// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// What one real machine with a neural processor reported, asserted as data.
/// </summary>
/// <remarks>
/// <para>
/// <b>These are captures, not constructions.</b> Both were taken with <c>rin probe --json</c> on an
/// ASUS ProArt P16 (AMD Ryzen AI 9 HX 370, XDNA2 neural processor, Radeon 890M, GeForce RTX 5060,
/// Windows 11 build 26310) and pasted back unedited. Until they existed, every NPU path in this
/// repository was exercised by fixtures somebody invented — and the review before the first pull
/// request found one of those to be wrong in a way that would have failed on the only hardware it
/// was written for.
/// </para>
/// <para>
/// The pair is the point. They differ in one respect — whether the execution providers Windows had
/// already delivered were registered — and that one difference moves the machine from "an NPU
/// nothing can reach" to "an NPU chosen to run the model".
/// </para>
/// </remarks>
[TestClass]
public sealed class RyzenAiCaptureTests
{
    /// <summary>
    /// The machine before the delivered providers were registered.
    /// </summary>
    /// <remarks>
    /// The upstream ONNX Runtime release, loaded and asked. It offers the CPU and nothing else: not
    /// the neural processor, and not either of the two graphics processors this machine has.
    /// </remarks>
    private const string BeforeRegistration = """
        {
          "schema_version": 1,
          "captured_at": "2026-07-28T13:13:34.53659+00:00",
          "machine": {
            "operating_system": "Microsoft Windows 10.0.26310",
            "os_architecture": "X64",
            "process_architecture": "X64",
            "processor_count": 24
          },
          "status": "Enumerated",
          "neural_processors": [
            {
              "description": "NPU Compute Accelerator Device",
              "vendor": "Amd",
              "vendor_id": 4130,
              "provider": "AMD",
              "driver_version": "32.0.203.314",
              "driver_date": "10-10-2025",
              "hardware_id": "PCI\\VEN_1022&DEV_17F0"
            }
          ],
          "payload": {
            "id": "win-x64",
            "version": "1.28.0",
            "directory": "C:\\Users\\u\\AppData\\Local\\Rodel.Inference\\runtimes\\onnx\\onnxruntime-1.28.0-win-x64",
            "assets": [
              {
                "name": "onnxruntime-win-x64-1.28.0.zip",
                "digest": "sha256:abef733dacbe2f571547a7150b479b5cb9cc0df22f96c24983a42cadb1b4f8bc",
                "size_bytes": 78796801
              }
            ]
          },
          "available_providers": [ "AzureExecutionProvider", "CPUExecutionProvider" ],
          "devices": [
            {
              "execution_provider": "CPUExecutionProvider",
              "execution_provider_vendor": "Microsoft",
              "device_type": "Cpu",
              "device_vendor": "AMD",
              "device_vendor_id": 4130,
              "device_id": 7,
              "description": "AMD Ryzen AI 9 HX 370 w/ Radeon 890M",
              "metadata": { "Description": "AMD Ryzen AI 9 HX 370 w/ Radeon 890M" },
              "provider_metadata": { "version": "1.28.0" }
            }
          ],
          "problems": []
        }
        """;

    /// <summary>
    /// The same machine after the providers Windows delivered were registered.
    /// </summary>
    /// <remarks>
    /// Seven pairings, from a runtime that came from Windows rather than from a download. Both
    /// entries carrying a <c>problem</c> are real and they are different kinds of failure: one
    /// library ends the process outright, which no <c>catch</c> can observe, and the other refuses
    /// with a reason.
    /// </remarks>
    private const string AfterRegistration = """
        {
          "schema_version": 1,
          "captured_at": "2026-07-28T14:16:39.1453925+00:00",
          "machine": {
            "operating_system": "Microsoft Windows 10.0.26310",
            "os_architecture": "X64",
            "process_architecture": "X64",
            "processor_count": 24
          },
          "status": "Enumerated",
          "neural_processors": [
            {
              "description": "NPU Compute Accelerator Device",
              "vendor": "Amd",
              "vendor_id": 4130,
              "provider": "AMD",
              "driver_version": "32.0.203.314",
              "driver_date": "10-10-2025",
              "hardware_id": "PCI\\VEN_1022&DEV_17F0"
            }
          ],
          "runtime": {
            "source": "WindowsMl",
            "version": "1.23.5",
            "directory": "C:\\Program Files\\WindowsApps\\WindowsWorkload.WinMLShared.5.2_1.2607.837.0_x64__8wekyb3d8bbwe",
            "package": "WindowsWorkload.WinMLShared.5.2"
          },
          "execution_provider_packages": [
            {
              "provider": "RyzenAILightExecutionProvider",
              "package": "MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8",
              "package_version": "1.8.68.0",
              "library_path": "C:\\Program Files\\WindowsApps\\MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8_1.8.68.0_x64__8wekyb3d8bbwe\\ExecutionProvider\\onnxruntime_providers_ryzenai.dll"
            },
            {
              "provider": "VitisAIExecutionProvider",
              "package": "MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8",
              "package_version": "1.8.68.0",
              "library_path": "C:\\Program Files\\WindowsApps\\MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8_1.8.68.0_x64__8wekyb3d8bbwe\\ExecutionProvider\\onnxruntime_providers_vitisai.dll"
            },
            {
              "provider": "VitisAIExecutionProvider",
              "package": "MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8",
              "package_version": "1.8.68.0",
              "library_path": "C:\\Program Files\\WindowsApps\\MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8_1.8.68.0_x64__8wekyb3d8bbwe\\ExecutionProvider\\onnxruntime_vitisai_ep.dll",
              "problem": "Registering this provider terminated the probe process, so it was excluded. The provider cannot be used on this machine."
            },
            {
              "provider": "NvTensorRTRTXExecutionProvider",
              "package": "MicrosoftCorporationII.WinML.NVIDIA.TRT-RTX.EP.1.8",
              "package_version": "1.8.24.0",
              "library_path": "C:\\Program Files\\WindowsApps\\MicrosoftCorporationII.WinML.NVIDIA.TRT-RTX.EP.1.8_1.8.24.0_x64__8wekyb3d8bbwe\\ExecutionProvider\\onnxruntime_providers_nv_tensorrt_rtx.dll"
            },
            {
              "provider": "VitisAIExecutionProvider",
              "package": "WindowsWorkload.EP.AMD.VitisAI.1.8",
              "package_version": "1.8.58.0",
              "library_path": "C:\\Program Files\\WindowsApps\\WindowsWorkload.EP.AMD.VitisAI.1.8_1.8.58.0_x64__8wekyb3d8bbwe\\ExecutionProvider\\onnxruntime_providers_vitisai.dll",
              "problem": "OnnxRuntimeException: [ErrorCode:Fail] Error loading \"onnxruntime_providers_vitisai.dll\" which is missing. (Error 5: \"Access is denied.\")"
            }
          ],
          "available_providers": [ "DmlExecutionProvider", "CPUExecutionProvider" ],
          "devices": [
            {
              "execution_provider": "CPUExecutionProvider",
              "execution_provider_vendor": "Microsoft",
              "device_type": "Cpu",
              "device_vendor": "AMD",
              "device_vendor_id": 4130,
              "device_id": 7,
              "description": "AMD Ryzen AI 9 HX 370 w/ Radeon 890M",
              "metadata": { "Description": "AMD Ryzen AI 9 HX 370 w/ Radeon 890M           " },
              "provider_metadata": { "version": "1.23.5" }
            },
            {
              "execution_provider": "DmlExecutionProvider",
              "execution_provider_vendor": "Microsoft",
              "device_type": "Gpu",
              "device_vendor": "Advanced Micro Devices, Inc.",
              "device_vendor_id": 4098,
              "device_id": 5390,
              "description": "AMD Radeon(TM) 890M Graphics",
              "metadata": { "DxgiVideoMemory": "475 MB", "Discrete": "0" },
              "provider_metadata": { "version": "1.23.5" }
            },
            {
              "execution_provider": "DmlExecutionProvider",
              "execution_provider_vendor": "Microsoft",
              "device_type": "Gpu",
              "device_vendor": "NVIDIA",
              "device_vendor_id": 4318,
              "device_id": 11545,
              "description": "NVIDIA GeForce RTX 5060 Laptop GPU",
              "metadata": { "DxgiVideoMemory": "7899 MB", "Discrete": "1" },
              "provider_metadata": { "version": "1.23.5" }
            },
            {
              "execution_provider": "RyzenAILightExecutionProvider",
              "execution_provider_vendor": "AMD",
              "device_type": "Npu",
              "device_vendor": "AMD",
              "device_vendor_id": 4130,
              "device_id": 6128,
              "description": "NPU Compute Accelerator Device",
              "metadata": { "LUID": "104292" },
              "provider_metadata": { "version": "1.6.0" }
            },
            {
              "execution_provider": "RyzenAILightExecutionProvider",
              "execution_provider_vendor": "AMD",
              "device_type": "Gpu",
              "device_vendor": "Advanced Micro Devices, Inc.",
              "device_vendor_id": 4098,
              "device_id": 5390,
              "description": "AMD Radeon(TM) 890M Graphics",
              "metadata": { "DxgiVideoMemory": "475 MB", "Discrete": "0" },
              "provider_metadata": { "version": "1.6.0" }
            },
            {
              "execution_provider": "VitisAIExecutionProvider",
              "execution_provider_vendor": "AMD",
              "device_type": "Npu",
              "device_vendor": "AMD",
              "device_vendor_id": 4130,
              "device_id": 6128,
              "description": "NPU Compute Accelerator Device",
              "metadata": { "LUID": "104292" },
              "provider_metadata": { "version": "1.23.2" }
            },
            {
              "execution_provider": "NvTensorRTRTXExecutionProvider",
              "execution_provider_vendor": "NVIDIA",
              "device_type": "Gpu",
              "device_vendor": "NVIDIA",
              "device_vendor_id": 4318,
              "device_id": 11545,
              "description": "NVIDIA GeForce RTX 5060 Laptop GPU",
              "metadata": { "DxgiVideoMemory": "7899 MB", "Discrete": "1" },
              "provider_metadata": { "version": "1.23.2" }
            }
          ],
          "problems": []
        }
        """;

    [TestMethod]
    public void BeforeRegistration_ReportsANeuralProcessorNothingCanReach()
    {
        // Measured, not imagined. The ADR predicted this outcome for the first real NPU machine and
        // the machine produced exactly it: the hardware is installed, the runtime that was asked
        // offers nothing for it, and saying "CPU" here would be the Foundry Local #792 failure.
        var probe = OnnxProbeDocument.Read(BeforeRegistration);
        var selection = EpSelector.Select(probe);

        Assert.AreEqual(EpSelectionOutcome.NpuPresentButUnusable, selection.Outcome);
        Assert.IsFalse(selection.Chosen);
        StringAssert.Contains(selection.Reason, "NPU Compute Accelerator Device", StringComparison.Ordinal);
    }

    [TestMethod]
    public void BeforeRegistration_SeesNeitherGraphicsProcessorEither()
    {
        // The upstream release archive carries no hardware provider at all, which is why swapping
        // the runtime rather than adding a provider is what changed this machine's answer. A
        // machine with two graphics processors saw neither.
        var probe = OnnxProbeDocument.Read(BeforeRegistration);

        Assert.AreEqual(1, probe.Devices.Count);
        Assert.AreEqual(OnnxDeviceType.Cpu, probe.Devices[0].DeviceType);
    }

    [TestMethod]
    public void AfterRegistration_ChoosesTheNeuralProcessor()
    {
        var probe = OnnxProbeDocument.Read(AfterRegistration);
        var selection = EpSelector.Select(probe);

        Assert.AreEqual(EpSelectionOutcome.Npu, selection.Outcome);
        Assert.AreEqual("RyzenAILightExecutionProvider", selection.Device?.ExecutionProvider);
        Assert.AreEqual(0x17F0, selection.Device?.DeviceId);
    }

    [TestMethod]
    public void AfterRegistration_NamesTheRuntimeThatAnswered()
    {
        // Which ONNX Runtime answered decides whether a vendor provider loads at all, so it is
        // recorded rather than inferred from a directory. On this machine the answer is a runtime
        // Windows delivered, not the one that was downloaded - and the downloaded one is still
        // installed, which is why the two are separate fields.
        var probe = OnnxProbeDocument.Read(AfterRegistration);

        Assert.AreEqual(OnnxRuntimeSource.WindowsMl, probe.Runtime?.Source);
        Assert.AreEqual("1.23.5", probe.Runtime?.Version);
        Assert.AreEqual("WindowsWorkload.WinMLShared.5.2", probe.Runtime?.Package);
    }

    [TestMethod]
    public void AfterRegistration_DistinguishesAProviderThatRefusedFromOneThatKilledTheProcess()
    {
        // Two failures that look identical in the device list and are not the same thing. One
        // library answered with a reason; the other ended the process, which .NET cannot catch and
        // which only a child process and a flushed marker can attribute. Collapsing them would
        // report a diagnosable refusal as an unexplained crash, and did once before this assertion
        // existed.
        var probe = OnnxProbeDocument.Read(AfterRegistration);
        var failed = probe.ExecutionProviderPackages.Where(p => p.Problem is not null).ToList();

        Assert.AreEqual(2, failed.Count);

        var fatal = failed.Single(p => p.LibraryPath.EndsWith("onnxruntime_vitisai_ep.dll", StringComparison.Ordinal));
        StringAssert.Contains(fatal.Problem!, "terminated the probe process", StringComparison.Ordinal);

        var refused = failed.Single(p => p.Package == "WindowsWorkload.EP.AMD.VitisAI.1.8");
        StringAssert.Contains(refused.Problem!, "Access is denied", StringComparison.Ordinal);
    }

    [TestMethod]
    public void AfterRegistration_OffersOneProviderForTwoDifferentProcessors()
    {
        // The reason a capture records provider-and-device pairings rather than devices. The same
        // provider drives the neural processor and the integrated graphics processor on this
        // system-on-chip, and which of them runs the model is exactly the choice that must not be
        // left to a default.
        var probe = OnnxProbeDocument.Read(AfterRegistration);
        var ryzen = probe.Devices
            .Where(d => d.ExecutionProvider == "RyzenAILightExecutionProvider")
            .ToList();

        Assert.AreEqual(2, ryzen.Count);
        CollectionAssert.AreEquivalent(
            new[] { OnnxDeviceType.Npu, OnnxDeviceType.Gpu },
            ryzen.Select(d => d.DeviceType).ToArray());
    }

    [TestMethod]
    public void AfterRegistration_RoundTripsThroughTheDocument()
    {
        // The capture is the deliverable of a visit to hardware nobody else has. If it cannot
        // survive being written and read back, it is not an artifact.
        var probe = OnnxProbeDocument.Read(AfterRegistration);
        var again = OnnxProbeDocument.Read(OnnxProbeDocument.Write(probe));

        Assert.AreEqual(probe.Devices.Count, again.Devices.Count);
        Assert.AreEqual(probe.Runtime, again.Runtime);
        CollectionAssert.AreEqual(
            probe.ExecutionProviderPackages.ToArray(),
            again.ExecutionProviderPackages.ToArray());
    }

    [TestMethod]
    public void ACaptureWithoutTheProviderFieldsStillReads()
    {
        // The first capture was taken by an earlier build that had no notion of a delivered
        // provider. Reading it has to keep working, because the whole value of a capture is that it
        // outlives the run that produced it.
        var probe = OnnxProbeDocument.Read(BeforeRegistration);

        Assert.AreEqual(0, probe.ExecutionProviderPackages.Count);
        Assert.IsNull(probe.Runtime);
        Assert.AreEqual(OnnxProbeStatus.Enumerated, probe.Status);
    }

    [TestMethod]
    public void ACaptureMissingAnyListStillReads()
    {
        // Not a hypothetical. System.Text.Json leaves an absent collection null rather than at the
        // property initializer's empty list, so every list on the capture had to be guarded where
        // it is assigned. Reading a capture written by an older build is the whole point of having
        // a document, and it broke on the first field that was added after one was taken.
        var stripped = """
            {
              "schema_version": 1,
              "captured_at": "2026-07-28T13:13:34.53659+00:00",
              "machine": {
                "operating_system": "Microsoft Windows 10.0.26310",
                "os_architecture": "X64",
                "process_architecture": "X64",
                "processor_count": 24
              },
              "status": "NoRuntime"
            }
            """;

        var probe = OnnxProbeDocument.Read(stripped);

        Assert.AreEqual(0, probe.NeuralProcessors.Count);
        Assert.AreEqual(0, probe.ExecutionProviderPackages.Count);
        Assert.AreEqual(0, probe.AvailableProviders.Count);
        Assert.AreEqual(0, probe.Devices.Count);
        Assert.AreEqual(0, probe.Problems.Count);
        Assert.AreEqual(EpSelectionOutcome.NotProbed, EpSelector.Select(probe).Outcome);
    }

    [TestMethod]
    public void TheReasonsPrintedInTheDocumentationAreTheReasonsTheCodeProduces()
    {
        // The documentation quotes these sentences verbatim, and a docs page that disagrees with the
        // code is this repository's recorded failure: a printed precedence table once claimed the
        // opposite of what the resolver did, and both had been written carefully.
        var probe = OnnxProbeDocument.Read(BeforeRegistration);

        StringAssert.Contains(
            EpSelector.Select(probe).Reason,
            "is installed, but the runtime offers no execution provider for it.",
            StringComparison.Ordinal);

        var unprobed = probe with { Status = OnnxProbeStatus.NoRuntime };
        StringAssert.Contains(
            EpSelector.Select(unprobed).Reason,
            "No ONNX Runtime is available, so nothing has been asked what this machine offers.",
            StringComparison.Ordinal);
        StringAssert.Contains(
            EpSelector.Select(unprobed).Reason,
            "rin probe --install",
            StringComparison.Ordinal);
    }
}
