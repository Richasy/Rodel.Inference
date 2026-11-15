// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>What a suggested change asks the user to give up.</summary>
public enum FitRemedyKind
{
    /// <summary>Serve fewer tokens of history.</summary>
    ContextLength,

    /// <summary>Store the attention cache at reduced precision.</summary>
    KvCacheType,

    /// <summary>Run part of the model on the CPU.</summary>
    PartialOffload,
}

/// <summary>
/// One way to make a model fit, priced.
/// </summary>
/// <param name="Kind">Which lever this pulls.</param>
/// <param name="Options">The load options that produce this outcome.</param>
/// <param name="Estimate">What those options are predicted to cost.</param>
/// <param name="Summary">A one-line description of the change, for display.</param>
/// <param name="Cost">What the user gives up in exchange.</param>
public sealed record FitRemedy(
    FitRemedyKind Kind,
    ModelLoadOptions Options,
    MemoryEstimate Estimate,
    string Summary,
    string Cost);

/// <summary>
/// The outcome of pricing a load, with alternatives when it does not fit.
/// </summary>
/// <param name="Requested">The options that were asked for.</param>
/// <param name="Estimate">What the requested options are predicted to cost.</param>
/// <param name="Remedies">
/// Ordered alternatives, least disruptive first. Empty when the request already fits, and also
/// empty when no single change is enough — which is itself an answer worth showing.
/// </param>
public sealed record FitPlan(
    ModelLoadOptions Requested,
    MemoryEstimate Estimate,
    IReadOnlyList<FitRemedy> Remedies)
{
    /// <summary>Whether the requested options fit without spilling to the CPU.</summary>
    public bool Fits => Estimate.IsComplete && Estimate.FitsFullyOnDevices;
}

/// <summary>
/// Prices a load and, when it does not fit, says what would.
/// </summary>
/// <remarks>
/// <para>
/// This is the moment every competing tool handles worst: a model is pulled, a load is attempted,
/// and the user is told only that it failed. The scheduler already computes exact footprints, so
/// turning that into advice costs one extra pass over three levers.
/// </para>
/// <para>
/// It is deliberately backend-neutral. It reaches the estimator only through
/// <see cref="IInferenceRuntime.EstimateMemory"/>, so the ONNX backend gets the same advice without
/// the ordering being written twice, and so the whole engine is testable against a scripted fake.
/// </para>
/// <para>
/// The ordering is not arbitrary. It follows llama.cpp's own troubleshooting guidance, which lists
/// the levers "in order from least to most disruptive": context length first, then, as a last
/// resort, moving layers to the CPU. Partial offload is last because it is the one that costs
/// throughput rather than capability, and ollama
/// <see href="https://github.com/ollama/ollama/issues/17099">#17099</see> measures that cost at
/// roughly sevenfold when a tenth of a model spills.
/// </para>
/// <para>
/// Reducing concurrency is deliberately <em>not</em> offered. It reads like a memory lever and is
/// not one: llama.cpp divides a single <c>--ctx-size</c> allocation among slots rather than giving
/// each its own, so fewer slots buy per-sequence context, not free memory. Offering it would be
/// advice that does not work.
/// </para>
/// </remarks>
public static class ModelFitPlanner
{
    /// <summary>Context lengths a remedy will propose, largest first.</summary>
    /// <remarks>
    /// Powers of two, and never below 2048: a context so short that the model cannot hold a
    /// conversation is not a remedy, it is a different product. A caller that genuinely wants less
    /// can still ask for it directly.
    /// </remarks>
    private static readonly int[] ContextSteps = [65536, 32768, 16384, 8192, 4096, 2048];

    /// <summary>
    /// Prices the requested load and collects the alternatives that would fit.
    /// </summary>
    /// <param name="runtime">The backend that prices a configuration.</param>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The options the caller asked for.</param>
    /// <param name="hardware">The target hardware.</param>
    /// <returns>The plan.</returns>
    public static FitPlan Plan(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(hardware);

        var estimate = runtime.EstimateMemory(model, options, hardware);
        if (estimate.FitsFullyOnDevices)
        {
            return new FitPlan(options, estimate, []);
        }

        // An incomplete estimate is a lower bound with a term the backend could not price. Every
        // remedy is a smaller number searched against that same too-low total, so any it produced
        // would be advice derived from a footprint known to be wrong. Report the estimate and offer
        // nothing.
        if (!estimate.IsComplete || !estimate.IsPlacementKnown)
        {
            return new FitPlan(options, estimate, []);
        }

        return new FitPlan(options, estimate, [.. Search(runtime, model, options, hardware, estimate)]);
    }

    /// <summary>
    /// Finds the least disruptive single change to a configuration that has already failed to load.
    /// </summary>
    /// <param name="runtime">The backend that prices a configuration.</param>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The options that failed.</param>
    /// <param name="hardware">The target hardware.</param>
    /// <returns>The next step down, or null when no single change is available.</returns>
    /// <remarks>
    /// The same ladder as <see cref="Plan"/>, in the same order, entered without its short circuit.
    /// <see cref="Plan"/> stops when the request is predicted to fit, because there is nothing to
    /// advise; a caller here has evidence that the prediction was wrong and needs the next rung
    /// anyway. Sharing the search rather than writing a second one is the point: two ladders would
    /// eventually disagree about which change is least disruptive.
    /// </remarks>
    public static FitRemedy? NextStepDown(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(hardware);

        var estimate = runtime.EstimateMemory(model, options, hardware);

        // No numeric remedy from an incomplete estimate: the ladder searches against a total the
        // backend could not fully price, so a step it returned would be advice built on a floor
        // rather than the real footprint.
        return estimate.IsComplete && estimate.IsPlacementKnown
            ? Search(runtime, model, options, hardware, estimate).FirstOrDefault()
            : null;
    }

    private static IEnumerable<FitRemedy> Search(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware,
        MemoryEstimate estimate)
    {
        if (FindContextRemedy(runtime, model, options, hardware) is { } context)
        {
            yield return context;
        }

        if (FindKvCacheRemedy(runtime, model, options, hardware) is { } cache)
        {
            yield return cache;
        }

        if (FindOffloadRemedy(runtime, model, options, hardware, estimate) is { } offload)
        {
            yield return offload;
        }
    }

    private static FitRemedy? FindContextRemedy(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware)
    {
        var current = options.ContextLength is { } requested and > 0 ? requested : model.TrainedContextLength;

        foreach (var candidate in ContextSteps)
        {
            if (candidate >= current)
            {
                continue;
            }

            var probe = options with { ContextLength = candidate };
            var estimate = runtime.EstimateMemory(model, probe, hardware);
            if (!estimate.FitsFullyOnDevices)
            {
                continue;
            }

            return new FitRemedy(
                FitRemedyKind.ContextLength,
                probe,
                estimate,
                $"--ctx {candidate}",
                $"remembers {candidate} tokens instead of {current}");
        }

        return null;
    }

    private static FitRemedy? FindKvCacheRemedy(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware)
    {
        // Offered after the lossless lever because it trades accuracy, and because it is not the
        // guaranteed win it is assumed to be: it requires flash attention, and the allocator can
        // give the saving straight back (ollama#8181, llama.cpp#22107).
        foreach (var candidate in new[] { KvCacheType.Q8_0, KvCacheType.Q4_0 })
        {
            if (candidate == options.KvCacheType)
            {
                continue;
            }

            var probe = options with { KvCacheType = candidate };
            var estimate = runtime.EstimateMemory(model, probe, hardware);
            if (estimate.KvCacheBytes >= runtime.EstimateMemory(model, options, hardware).KvCacheBytes)
            {
                continue;
            }

            if (!estimate.FitsFullyOnDevices)
            {
                continue;
            }

            var name = candidate == KvCacheType.Q8_0 ? "q8_0" : "q4_0";
            return new FitRemedy(
                FitRemedyKind.KvCacheType,
                probe,
                estimate,
                $"--kv-cache {name}",
                candidate == KvCacheType.Q8_0
                    ? "halves the attention cache, slight quality loss"
                    : "quarters the attention cache, noticeable quality loss");
        }

        return null;
    }

    private static FitRemedy? FindOffloadRemedy(
        IInferenceRuntime runtime,
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware,
        MemoryEstimate requested)
    {
        // The estimator already reports how many layers the budget affords, so there is nothing to
        // search: ask for exactly that. Offering zero layers would be advice to stop using the GPU.
        var layers = requested.GpuLayers;
        if (layers <= 0 || layers >= model.BlockCount)
        {
            return null;
        }

        // The caller may already have asked for this. Repeating their own setting back to them is
        // not a remedy.
        if (options.GpuLayers == layers)
        {
            return null;
        }

        var probe = options with { GpuLayers = layers };
        var estimate = runtime.EstimateMemory(model, probe, hardware);

        // Unlike the other levers this one never reports a full device fit - spilling to the host is
        // the whole point - so what has to be checked instead is that the host can hold the spill.
        // Suggesting an offload that trades a device OOM for a host OOM helps nobody.
        if (estimate.HostBytes > hardware.FreeSystemMemoryBytes)
        {
            return null;
        }

        var onCpu = model.BlockCount - layers;
        return new FitRemedy(
            FitRemedyKind.PartialOffload,
            probe,
            estimate,
            $"--gpu-layers {layers}",
            $"runs {onCpu} of {model.BlockCount} layers on the CPU, much slower");
    }
}
