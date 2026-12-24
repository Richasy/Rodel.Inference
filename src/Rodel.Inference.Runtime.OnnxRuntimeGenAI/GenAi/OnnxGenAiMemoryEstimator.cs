// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Predicts what loading an ONNX Runtime GenAI model will cost.
/// </summary>
/// <remarks>
/// <para>
/// <b>A documented lower bound, not a complete estimate.</b> Two terms are priced exactly: the
/// model's on-disk bytes (which the runtime maps into memory) and an F16 key/value cache sized from
/// the declared geometry and the requested context. The transient compute working set is <em>not</em>
/// priced: it depends on the graph the exported model uses, which this backend does not read, and no
/// measurement of it exists on the hardware this project has. This repository forbids shipping an
/// invented coefficient in place of a measurement, so the compute term is reported as zero and the
/// estimate is marked <see cref="MemoryEstimate.IsComplete"/> = <see langword="false"/> rather than
/// padded with a guess.
/// </para>
/// <para>
/// An incomplete estimate is a floor, and the scheduler and fit planner are required to treat it as
/// one: no eviction is planned against it, no fit is claimed from it, and no numeric remedy is
/// offered from it. The worker is the authority on what it can place, exactly as on a machine that
/// reported no device budget at all.
/// </para>
/// <para>
/// <b>Placement follows the selected payload, not a per-layer offload.</b> ONNX Runtime GenAI runs a
/// model on one execution provider — the whole model on CUDA, or the whole model on the CPU — with
/// no partial-offload knob, so the estimate places everything on the device when the hardware
/// reports one and everything in host memory otherwise.
/// </para>
/// </remarks>
internal static class OnnxGenAiMemoryEstimator
{
    /// <summary>Bytes one F16 key or value element costs.</summary>
    private const ulong F16Bytes = 2;

    /// <summary>
    /// Estimates a load.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options to evaluate.</param>
    /// <param name="hardware">The target hardware.</param>
    /// <returns>The predicted footprint and where it lands, marked as an incomplete lower bound.</returns>
    public static MemoryEstimate Estimate(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(hardware);

        var context = options.ContextLength is > 0
            ? (ulong)options.ContextLength.Value
            : (ulong)model.TrainedContextLength;

        var weights = model.FileSizeBytes;

        // The key/value cache at F16. KvElementsPerToken already sums K and V across every attention
        // block, so this is the whole cache at the requested context. ONNX Runtime GenAI holds one
        // cache for the sequence; the single-flight slice runs one sequence, so context is not
        // divided.
        var kvCache = model.KvElementsPerToken * context * F16Bytes;

        // The transient compute allocation is unknown until measured, so it is reported as zero and
        // the estimate is declared incomplete rather than filled with a guessed coefficient.
        var total = weights + kvCache;

        // Whole model on the device when the hardware reports one, whole model on the host otherwise.
        var onDevice = hardware.Devices.Count > 0;

        return new MemoryEstimate(
            WeightsBytes: weights,
            KvCacheBytes: kvCache,
            ComputeBufferBytes: 0,
            DeviceBytes: onDevice ? total : 0,
            HostBytes: onDevice ? 0 : total,
            GpuLayers: onDevice ? model.BlockCount : 0)
        {
            IsComplete = false,
        };
    }
}
