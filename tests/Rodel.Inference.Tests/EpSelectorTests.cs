// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// Choosing an execution provider from what a machine reported.
/// </summary>
/// <remarks>
/// <para>
/// This is the test class the whole probe design exists for. The machines the ONNX backend has to
/// be right on — a Snapdragon X Copilot+ PC, an Intel Core Ultra, a Ryzen AI laptop — are not the
/// machine it is developed on, so the choice is a pure function of a capture and the captures are
/// data. Every case below is decided with no NPU anywhere near the test run.
/// </para>
/// <para>
/// The captures are constructed here from what ONNX Runtime's own device enumeration reports; the
/// CPU one mirrors a real capture taken on this machine, which returned exactly one pairing:
/// <c>CPUExecutionProvider</c> on a CPU device with vendor Intel (0x8086) and description
/// "13th Gen Intel(R) Core(TM) i7-13700K".
/// </para>
/// </remarks>
[TestClass]
public sealed class EpSelectorTests
{
    [TestMethod]
    public void Select_PrefersANeuralProcessorOverEverythingElse()
    {
        var selection = EpSelector.Select(Probe(
            devices:
            [
                Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "Some CPU"),
                Device("DmlExecutionProvider", OnnxDeviceType.Gpu, "Some GPU"),
                Device("QNNExecutionProvider", OnnxDeviceType.Npu, "Snapdragon(R) X Elite - NPU"),
            ]));

        Assert.AreEqual(EpSelectionOutcome.Npu, selection.Outcome);
        Assert.AreEqual("QNNExecutionProvider", selection.Device?.ExecutionProvider);
        StringAssert.Contains(selection.Reason, "Snapdragon(R) X Elite - NPU", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Select_ReportsAnUnusableNeuralProcessorRatherThanQuietlyUsingTheCpu()
    {
        // The failure this whole backend is designed against. Foundry Local #792: the provider is
        // delivered separately from the runtime, and when it has not arrived the NPU variants are
        // filtered away and the run "appears to work" on a CPU build. Falling back here would
        // reproduce that exactly - a machine holding working NPU hardware, told nothing.
        var selection = EpSelector.Select(Probe(
            neuralProcessors: [Npu("Intel(R) AI Boost", NpuVendor.Intel, 0x8086)],
            devices: [Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "Some CPU")]));

        Assert.AreEqual(EpSelectionOutcome.NpuPresentButUnusable, selection.Outcome);
        Assert.IsFalse(selection.Chosen);
        StringAssert.Contains(selection.Reason, "Intel(R) AI Boost", StringComparison.Ordinal);
        StringAssert.Contains(selection.Reason, "separate component", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Select_UsesTheGpu_WhenNoNeuralProcessorIsInstalledAtAll()
    {
        // The other half of the same distinction: no NPU present is a different machine from an NPU
        // that cannot be reached, and only one of them has a remedy.
        var selection = EpSelector.Select(Probe(
            devices:
            [
                Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "Some CPU"),
                Device("DmlExecutionProvider", OnnxDeviceType.Gpu, "NVIDIA GeForce RTX 4090"),
            ]));

        Assert.AreEqual(EpSelectionOutcome.Gpu, selection.Outcome);
        Assert.AreEqual("DmlExecutionProvider", selection.Device?.ExecutionProvider);
    }

    [TestMethod]
    public void Select_UsesTheCpu_WhenItIsTheOnlyThingOffered()
    {
        // Mirrors the capture measured on this machine.
        var selection = EpSelector.Select(Probe(
            devices: [Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "13th Gen Intel(R) Core(TM) i7-13700K")]));

        Assert.AreEqual(EpSelectionOutcome.Cpu, selection.Outcome);
        StringAssert.Contains(selection.Reason, "13th Gen Intel(R) Core(TM) i7-13700K", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Select_RefusesToDiagnoseHardwareNothingAsked()
    {
        // The defect this outcome exists for. "No runtime available", "the runtime would not load"
        // and "the runtime answered and offered nothing" all produce an empty device list, and only
        // the last says anything about the machine. Reading the first two as the third would report
        // a confident diagnosis of hardware that was never examined - and with a neural processor
        // present it would specifically accuse the vendor provider of being missing.
        foreach (var status in new[]
        {
            OnnxProbeStatus.NoRuntime,
            OnnxProbeStatus.LoadFailed,
            OnnxProbeStatus.WorkerFailed,
        })
        {
            var selection = EpSelector.Select(Probe(
                status: status,
                neuralProcessors: [Npu("Intel(R) AI Boost", NpuVendor.Intel, 0x8086)]));

            Assert.AreEqual(EpSelectionOutcome.NotProbed, selection.Outcome, status.ToString());
            Assert.IsFalse(selection.Chosen, status.ToString());
        }
    }

    [TestMethod]
    public void Select_ReportsARuntimeThatAnsweredAndOfferedNothing()
    {
        // Distinct from NotProbed: something did ask, and the answer was empty. That is a broken
        // payload, not an unexamined machine.
        var selection = EpSelector.Select(Probe(status: OnnxProbeStatus.Enumerated));

        Assert.AreEqual(EpSelectionOutcome.NothingOffered, selection.Outcome);
    }

    [TestMethod]
    public void Select_IsReproducible_WhenTwoProvidersOfferTheSameKindOfDevice()
    {
        // Two providers can drive the same silicon, and one provider is offered separately for
        // several devices. Whichever is chosen, it must not depend on the order the runtime happened
        // to enumerate them in: a choice that is not reproducible cannot be tested or explained,
        // which is the reasoning this repository already applies to eviction order (ollama #10185).
        var a = Device("QNNExecutionProvider", OnnxDeviceType.Npu, "A", deviceId: 1);
        var b = Device("QNNExecutionProvider", OnnxDeviceType.Npu, "B", deviceId: 2);
        var c = Device("VitisAIExecutionProvider", OnnxDeviceType.Npu, "C", deviceId: 3);

        var forwards = EpSelector.Select(Probe(status: OnnxProbeStatus.Enumerated, devices: [a, b, c]));
        var backwards = EpSelector.Select(Probe(status: OnnxProbeStatus.Enumerated, devices: [c, b, a]));

        Assert.AreEqual(forwards.Device, backwards.Device);
    }

    private static OnnxProbe Probe(
        OnnxProbeStatus status = OnnxProbeStatus.Enumerated,
        IReadOnlyList<NpuDevice>? neuralProcessors = null,
        IReadOnlyList<OnnxEpDevice>? devices = null) =>
        new()
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows", "X64", "X64", 8),
            Status = status,
            NeuralProcessors = neuralProcessors ?? [],
            Devices = devices ?? [],
        };

    private static NpuDevice Npu(string description, NpuVendor vendor, int vendorId) =>
        new(description, vendor, vendorId, null, null, null, null);

    private static OnnxEpDevice Device(
        string provider,
        OnnxDeviceType type,
        string description,
        int deviceId = 0) =>
        new(provider, "Microsoft", type, null, 0, deviceId, description, new Dictionary<string, string>(), new Dictionary<string, string>());
}
