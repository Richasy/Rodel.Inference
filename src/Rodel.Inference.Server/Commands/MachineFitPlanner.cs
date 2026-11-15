// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>Where a model would be placed.</summary>
internal enum FitPlacement
{
    /// <summary>Entirely on accelerators.</summary>
    Device,

    /// <summary>In host memory, because this machine has no accelerator visible.</summary>
    Host,
}

/// <summary>One model-and-quantization priced against this machine.</summary>
/// <param name="Alias">The short name the index carries for it, for recognition only.</param>
/// <param name="Reference">The qualified reference that runs it.</param>
/// <param name="Quantization">Which quantization was priced.</param>
/// <param name="DownloadBytes">What it costs to fetch.</param>
/// <param name="FootprintBytes">What it is predicted to occupy once loaded.</param>
/// <param name="Placement">Where that footprint lands.</param>
/// <param name="ContextLength">The context length it was priced at.</param>
internal sealed record MachineFit(
    string Alias,
    string Reference,
    string Quantization,
    long DownloadBytes,
    ulong FootprintBytes,
    FitPlacement Placement,
    int ContextLength);

/// <summary>
/// Answers "what can this machine run" from the index and the hardware actually present.
/// </summary>
/// <remarks>
/// <para>
/// <b>Ordered by fit, never by merit</b> (ADR 0002 D2). This project has no privileged basis for
/// judging model quality and would have to revise that judgement constantly; feasibility on the
/// user's own hardware is the thing only it can compute. The largest model that still fits comes
/// first, because that is the most capability the machine can hold.
/// </para>
/// <para>
/// <b>A machine with no accelerator is a machine, not an error.</b> llama.cpp runs on the CPU, and
/// most laptops have nothing else; measured on the machine this was written on, an installed and
/// verified CUDA payload still enumerated no devices. Answering "nothing" there would make the
/// feature useless for its largest audience, so a host-memory answer is given and labelled as one.
/// </para>
/// <para>
/// <b>One quantization per model.</b> Listing six quantizations of one model is not six answers, and
/// it would push every other model off the screen. The largest that fits is chosen, which is the
/// best quality of those weights this machine can hold.
/// </para>
/// <para>
/// <b>Nothing is filtered silently.</b> Models excluded for want of memory are counted and said, and
/// so are models the index has no measurements for. Foundry Local
/// <see href="https://github.com/microsoft/Foundry-Local/issues/792">#792</see> is a catalogue that
/// quietly drops the variants a machine cannot use, so an alias resolves to something ten times
/// slower with nothing on screen to explain it.
/// </para>
/// </remarks>
internal static class MachineFitPlanner
{
    /// <summary>The result of pricing every indexed model against one machine.</summary>
    /// <param name="Fits">What runs here, largest first.</param>
    /// <param name="Placement">Where these models would be placed.</param>
    /// <param name="TooLarge">How many models need more memory than this machine has.</param>
    /// <param name="Unmeasured">How many models the index has no header measurements for.</param>
    public sealed record MachineSurvey(
        IReadOnlyList<MachineFit> Fits,
        FitPlacement Placement,
        int TooLarge,
        int Unmeasured);

    /// <summary>
    /// Prices every model in the index against the hardware present.
    /// </summary>
    /// <param name="runtime">The backend that prices a configuration.</param>
    /// <param name="index">The model index.</param>
    /// <param name="hardware">The hardware, with its current free memory.</param>
    /// <param name="contextLength">
    /// The context length to price at. A fixed value rather than each model's trained maximum, so
    /// the column compares like with like.
    /// </param>
    /// <returns>What fits, and what was left out and why.</returns>
    public static MachineSurvey Take(
        IInferenceRuntime runtime,
        ModelIndex index,
        HardwareProfile hardware,
        int contextLength)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(index);
        ArgumentNullException.ThrowIfNull(hardware);

        var placement = hardware.Devices.Count > 0 ? FitPlacement.Device : FitPlacement.Host;

        var fits = new List<MachineFit>();
        var tooLarge = 0;
        var unmeasured = 0;

        foreach (var model in index.Models)
        {
            if (model.Fit is not { } shape)
            {
                unmeasured++;
                continue;
            }

            MachineFit? best = null;

            foreach (var quantization in model.Quantizations.OrderByDescending(q => q.SizeBytes))
            {
                var info = Describe(shape, quantization, contextLength);
                var options = new ModelLoadOptions { ContextLength = contextLength };
                var estimate = runtime.EstimateMemory(info, options, hardware);

                var footprint = placement is FitPlacement.Device ? estimate.DeviceBytes : estimate.TotalBytes;
                var fitsHere = placement is FitPlacement.Device
                    ? estimate.FitsFullyOnDevices
                    : estimate.TotalBytes <= hardware.FreeSystemMemoryBytes;

                if (!fitsHere)
                {
                    continue;
                }

                best = new MachineFit(
                    model.Alias,
                    $"{model.Source}:{model.Repository}",
                    quantization.Tag,
                    quantization.SizeBytes,
                    footprint,
                    placement,
                    Math.Min(contextLength, shape.TrainedContextLength));

                break;
            }

            if (best is null)
            {
                tooLarge++;
            }
            else
            {
                fits.Add(best);
            }
        }

        return new MachineSurvey(
            [.. fits.OrderByDescending(f => f.FootprintBytes).ThenBy(f => f.Alias, StringComparer.Ordinal)],
            placement,
            tooLarge,
            unmeasured);
    }

    /// <summary>
    /// Builds the estimator's input from what the index recorded.
    /// </summary>
    /// <remarks>
    /// The context length is clamped to what the model was trained for: pricing a 40 960-token model
    /// at 131 072 would report a cost for a load that cannot be asked for.
    /// </remarks>
    /// <param name="shape">The model's static facts.</param>
    /// <param name="quantization">The quantization being priced.</param>
    /// <param name="contextLength">The context length to price at.</param>
    /// <returns>The estimator's input.</returns>
    private static ModelInfo Describe(IndexedFit shape, IndexedQuantization quantization, int contextLength) =>
        new(
            shape.Architecture,
            quantization.Tag,
            ParameterCount: null,
            Math.Min(contextLength, shape.TrainedContextLength),
            ModelCapabilities.None,
            (ulong)quantization.SizeBytes,
            shape.BlockCount,
            shape.EmbeddingLength,

            // An index written before the per-block sums existed states only a uniform geometry, so
            // that is what it is priced with — the same answer that build gave, rather than a new
            // one derived from data it never recorded.
            shape.KvElementsPerToken
                ?? (ulong)Math.Max(shape.KeyLength + shape.ValueLength, 0)
                    * (ulong)Math.Max(shape.HeadCountKv, 0)
                    * (ulong)Math.Max(shape.AttentionLayerCount ?? shape.BlockCount, 0),
            shape.SwaKvElementsPerToken,
            shape.SlidingWindow,
            shape.KeyLength,
            shape.ValueLength,
            shape.HeadCountKv,

            // An index written before the hybrid split was recorded says nothing about it, and the
            // reading that matches what that build predicted is "every block holds a cache".
            shape.AttentionLayerCount ?? shape.BlockCount,
            shape.SlidingLayerCount,
            shape.RecurrentStateBytes);
}
