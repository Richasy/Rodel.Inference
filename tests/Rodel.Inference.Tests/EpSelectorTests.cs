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
    public void Select_DistinguishesAnEmptyEnumerationFromACpuOnlyMachine()
    {
        // No providers at all means the native payload is missing or failed to load. Reporting that
        // as "this machine runs on its CPU" would send somebody to buy hardware they already have.
        var selection = EpSelector.Select(Probe());

        Assert.AreEqual(EpSelectionOutcome.NothingEnumerated, selection.Outcome);
        StringAssert.Contains(selection.Reason, "native payload", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Select_IsReproducible_WhenTwoProvidersOfferTheSameKindOfDevice()
    {
        // Two providers can drive the same silicon. Whichever is chosen, it must not depend on the
        // order the runtime happened to enumerate them in: a choice that is not reproducible cannot
        // be tested or explained, which is the reasoning this repository already applies to
        // eviction order (ollama #10185).
        var forwards = EpSelector.Select(Probe(devices:
        [
            Device("QNNExecutionProvider", OnnxDeviceType.Npu, "A"),
            Device("VitisAIExecutionProvider", OnnxDeviceType.Npu, "B"),
        ]));

        var backwards = EpSelector.Select(Probe(devices:
        [
            Device("VitisAIExecutionProvider", OnnxDeviceType.Npu, "B"),
            Device("QNNExecutionProvider", OnnxDeviceType.Npu, "A"),
        ]));

        Assert.AreEqual(forwards.Device?.ExecutionProvider, backwards.Device?.ExecutionProvider);
    }

    [TestMethod]
    public void Select_HonoursAPinnedProvider()
    {
        var selection = EpSelector.Select(
            Probe(devices:
            [
                Device("QNNExecutionProvider", OnnxDeviceType.Npu, "NPU"),
                Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "CPU"),
            ]),
            preferred: "CPUExecutionProvider");

        Assert.AreEqual(EpSelectionOutcome.Cpu, selection.Outcome);
        Assert.AreEqual("CPUExecutionProvider", selection.Device?.ExecutionProvider);
    }

    [TestMethod]
    public void Select_RefusesAPinnedProviderTheMachineDoesNotOffer()
    {
        // Silently running somewhere else answers a different question than the one asked. Upstream
        // does exactly that with its own per-provider steering - backend_type is ignored for QNN,
        // onnxruntime-genai #1963 and #1728 - and the result is a user who believes they are on the
        // NPU and is not.
        var selection = EpSelector.Select(
            Probe(devices: [Device("CPUExecutionProvider", OnnxDeviceType.Cpu, "CPU")]),
            preferred: "QNNExecutionProvider");

        Assert.IsFalse(selection.Chosen);
        StringAssert.Contains(selection.Reason, "QNNExecutionProvider", StringComparison.Ordinal);
        StringAssert.Contains(selection.Reason, "CPUExecutionProvider", StringComparison.Ordinal);
    }

    private static OnnxProbe Probe(
        IReadOnlyList<NpuDevice>? neuralProcessors = null,
        IReadOnlyList<OnnxEpDevice>? devices = null) =>
        new()
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows", "X64", 8, 0, 0),
            NeuralProcessors = neuralProcessors ?? [],
            Devices = devices ?? [],
        };

    private static NpuDevice Npu(string description, NpuVendor vendor, int vendorId) =>
        new(description, vendor, vendorId, null, null, null, null);

    private static OnnxEpDevice Device(string provider, OnnxDeviceType type, string description) =>
        new(provider, "Microsoft", type, null, 0, 0, description, new Dictionary<string, string>(), new Dictionary<string, string>());
}
