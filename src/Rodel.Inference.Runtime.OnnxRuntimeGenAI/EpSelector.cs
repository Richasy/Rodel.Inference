// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Why an execution provider was chosen, or why none could be.</summary>
public enum EpSelectionOutcome
{
    /// <summary>A provider was chosen and it drives a neural processor.</summary>
    Npu,

    /// <summary>A provider was chosen and it drives a graphics processor.</summary>
    Gpu,

    /// <summary>Nothing but the CPU provider was on offer, and it was chosen.</summary>
    Cpu,

    /// <summary>
    /// A neural processor is installed, but no execution provider was offered for it.
    /// </summary>
    /// <remarks>
    /// A distinct outcome rather than a fall back to CPU, because the remedy is completely
    /// different and because presenting it as CPU is the failure itself. See
    /// <see cref="EpSelector"/>.
    /// </remarks>
    NpuPresentButUnusable,

    /// <summary>The runtime answered and offered nothing at all.</summary>
    NothingOffered,

    /// <summary>
    /// Nothing asked the runtime, so what this machine offers is unknown rather than absent.
    /// </summary>
    /// <remarks>
    /// Separate from <see cref="NothingOffered"/> on purpose. An uninstalled or unloadable payload
    /// produces the same empty device list as a runtime that genuinely offers nothing, and calling
    /// either of the first two the third is a confident statement about hardware that was never
    /// examined.
    /// </remarks>
    NotProbed,
}

/// <summary>
/// Which execution provider a machine should run on, and why.
/// </summary>
/// <param name="Outcome">What kind of answer this is.</param>
/// <param name="Device">The chosen pairing, or null when none was chosen.</param>
/// <param name="Reason">One sentence, naming the evidence the decision was made on.</param>
/// <remarks>
/// The reason is a value rather than a log line because a machine that quietly ran on the CPU is
/// indistinguishable from one that had no choice, and it is the difference a user needs.
/// </remarks>
public sealed record EpSelection(EpSelectionOutcome Outcome, OnnxEpDevice? Device, string Reason)
{
    /// <summary>Whether a provider was chosen.</summary>
    public bool Chosen => Device is not null;
}

/// <summary>
/// Chooses the execution provider for a machine, as a pure function of what it reported.
/// </summary>
/// <remarks>
/// <para>
/// <b>Pure on purpose, and this is the load-bearing design decision of the ONNX backend.</b> The
/// machines this has to be right on — a Snapdragon X Copilot+ PC, an Intel Core Ultra, a Ryzen AI
/// laptop — are not the machine it is developed on. Making the choice a function of an
/// <see cref="OnnxProbe"/> means a capture taken once on real hardware becomes a fixture, and every
/// subsequent decision is asserted deterministically with no NPU present. A selector that read the
/// machine directly would be reachable only on hardware the tests cannot assume, which is the same
/// as being untested.
/// </para>
/// <para>
/// <b>Never a policy, always a named device.</b> ONNX Runtime offers an automatic selection policy;
/// this does not use it. Upstream's own per-provider steering is unreliable — <c>backend_type</c>
/// is ignored for QNN, which is onnxruntime-genai
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1963">#1963</see> and
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1728">#1728</see> — and a policy
/// that resolves differently on two machines cannot be explained to the person on the second one.
/// </para>
/// <para>
/// <b>An unusable neural processor is a finding, not a fall back.</b> When a machine has an NPU and
/// the runtime offers no provider for it, this reports
/// <see cref="EpSelectionOutcome.NpuPresentButUnusable"/> rather than silently returning the CPU
/// provider. That silent substitution is Foundry Local
/// <see href="https://github.com/microsoft/Foundry-Local/issues/792">#792</see>, whose own summary
/// is that running a model "appears to work" while the NPU variant had been filtered away — and it
/// is the same shape as this repository's existing rule that a payload enumerating no devices is a
/// rejected candidate rather than proof of a CPU-only machine.
/// </para>
/// </remarks>
public static class EpSelector
{
    /// <summary>
    /// Chooses a provider for a probed machine.
    /// </summary>
    /// <param name="probe">What the machine reported.</param>
    /// <returns>The choice and the reason for it.</returns>
    public static EpSelection Select(OnnxProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);

        // Asked first, because an empty device list says nothing about the hardware until it is
        // known that something asked. "No payload", "the payload would not load" and "the runtime
        // answered and offered nothing" all look identical from the list alone, and only the last
        // of them is a statement about this machine's neural processor.
        if (probe.Status is not OnnxProbeStatus.Enumerated)
        {
            return new EpSelection(
                EpSelectionOutcome.NotProbed,
                Device: null,
                probe.Status switch
                {
                    OnnxProbeStatus.NoRuntime =>
                        "No ONNX Runtime is available, so nothing has been asked what this "
                        + "machine offers. Install one with: rin probe --install",
                    OnnxProbeStatus.LoadFailed =>
                        "An ONNX Runtime is available and could not be loaded, so what this "
                        + "machine offers is unknown rather than absent.",
                    _ =>
                        "The child process that asks the runtime produced no answer, so what this "
                        + "machine offers is unknown rather than absent.",
                });
        }

        // Ordered by what the device is, not by what the provider is called. Two providers can
        // drive the same silicon, and the question that matters is which processor runs the model.
        if (Best(probe, OnnxDeviceType.Npu) is { } npu)
        {
            return new EpSelection(
                EpSelectionOutcome.Npu,
                npu,
                $"{npu.ExecutionProvider} drives {Describe(npu)}, the fastest processor offered.");
        }

        if (probe.NeuralProcessors.Count > 0)
        {
            var names = string.Join(", ", probe.NeuralProcessors.Select(device => device.Description));
            return new EpSelection(
                EpSelectionOutcome.NpuPresentButUnusable,
                Device: null,
                $"{names} is installed, but the runtime offers no execution provider for it. "
                + "The per-vendor provider is a separate component from the runtime; until it is "
                + "present this machine cannot run a model on its neural processor.");
        }

        if (Best(probe, OnnxDeviceType.Gpu) is { } gpu)
        {
            return new EpSelection(
                EpSelectionOutcome.Gpu,
                gpu,
                $"{gpu.ExecutionProvider} drives {Describe(gpu)}; no neural processor is installed.");
        }

        if (Best(probe, OnnxDeviceType.Cpu) is { } cpu)
        {
            return new EpSelection(
                EpSelectionOutcome.Cpu,
                cpu,
                $"{cpu.ExecutionProvider} is the only provider offered; this machine runs models on "
                + $"{Describe(cpu)}.");
        }

        return new EpSelection(
            EpSelectionOutcome.NothingOffered,
            Device: null,
            "The runtime answered and offered no execution provider at all, which is a broken "
            + "payload rather than a machine with no processor.");
    }

    /// <summary>
    /// Picks the best pairing of a given kind.
    /// </summary>
    /// <remarks>
    /// Ties are broken by provider name and then by the device's own identifiers, so the answer
    /// does not depend on enumeration order. One provider is offered separately for several
    /// devices, so the provider name alone is not a total order. A choice that is not reproducible
    /// cannot be tested or explained — the reasoning this repository already applies to eviction
    /// order.
    /// </remarks>
    private static OnnxEpDevice? Best(OnnxProbe probe, OnnxDeviceType type) =>
        probe.Devices
            .Where(device => device.DeviceType == type)
            .OrderBy(device => device.ExecutionProvider, StringComparer.Ordinal)
            .ThenBy(device => device.DeviceVendorId)
            .ThenBy(device => device.DeviceId)
            .ThenBy(device => device.Description ?? string.Empty, StringComparer.Ordinal)
            .FirstOrDefault();

    private static string Describe(OnnxEpDevice device)
    {
        var name = device.Description is { Length: > 0 } description
            ? description
            : device.DeviceVendor is { Length: > 0 } vendor
                ? vendor + " " + device.DeviceType.ToString().ToUpperInvariant()
                : device.DeviceType.ToString().ToUpperInvariant();

        return $"{name} ({device.DeviceType.ToString().ToUpperInvariant()})";
    }
}
