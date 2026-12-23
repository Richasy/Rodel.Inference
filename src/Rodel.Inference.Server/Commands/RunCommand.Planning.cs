// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>What inspecting the model told the run.</summary>
/// <param name="Estimate">The predicted footprint, or null when the model could not be described.</param>
/// <param name="Capabilities">
/// What the model declares. Carried out of the plan because the spinner's label depends on it and
/// the plan is the only place the header is read — inspecting a second time would be a second
/// answer to one question.
/// </param>
internal readonly record struct RunPlan(MemoryEstimate? Estimate, ModelCapabilities Capabilities);

internal static partial class RunCommand
{
    /// <summary>
    /// Shows local fit information during an attached run when matching artifacts are already
    /// present locally, performing strictly read-only inspection and isolating any local store,
    /// manifest, or backend error so the remote attached session is never aborted.
    /// </summary>
    private static async Task<RunPlan> TryShowLocalAttachedPlanAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        InferenceProfile? profile,
        Func<CommandContext, IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime>> createRuntimes,
        CancellationToken cancellationToken)
    {
        if (!reference.IsQualified)
        {
            return new RunPlan(null, ModelCapabilities.None);
        }

        try
        {
            var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
            if (manifest is null)
            {
                return new RunPlan(null, ModelCapabilities.None);
            }

            var artifacts = ModelLocator.TryResolveExistingArtifactsReadOnly(context.Store, manifest);
            if (artifacts is null || artifacts.Format == ModelArtifactFormat.AudioCppDirectory)
            {
                return new RunPlan(null, ModelCapabilities.None);
            }

            var options = profile?.Load ?? new ModelLoadOptions();
            var resolvedDraft = await TryResolveDraftReadOnlyAsync(
                context.Store,
                artifacts,
                options,
                cancellationToken).ConfigureAwait(false);
            if (resolvedDraft is null)
            {
                return new RunPlan(null, ModelCapabilities.None);
            }

            (artifacts, options) = resolvedDraft.Value;

            var runtimes = createRuntimes(context);
            return await ShowFormatPlanAsync(
                runtimes,
                reporter,
                manifest,
                artifacts,
                options,
                skipOnFailure: true,
                cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            // Local fit planning is strictly advisory once attached to a running service. A corrupt
            // local manifest, unmaterialized presentation, missing file, or unsupported local ONNX
            // execution provider must never abort the attached session.
            return new RunPlan(null, ModelCapabilities.None);
        }
    }

    private static async ValueTask<(ModelArtifacts Artifacts, ModelLoadOptions Options)?> TryResolveDraftReadOnlyAsync(
        ModelStore store,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        if (options.Speculation is not { } spec)
        {
            return artifacts.Draft is null ? (artifacts, options) : null;
        }

        LocatedModel? draft = null;
        if (artifacts.Draft is { } files)
        {
            if (spec.DraftModel is not null
                || files.Draft is not null
                || files.HasProjector
                || files.Format != ModelArtifactFormat.Gguf)
            {
                return null;
            }

            draft = await LocalModelFiles.ResolveAsync(files, cancellationToken).ConfigureAwait(false);
        }
        else if (spec.DraftModel is { } draftRef)
        {
            if (!ModelReference.TryParse(draftRef.Name, out var parsed) || !parsed.IsQualified)
            {
                return null;
            }

            draft = await ModelLocator.TryLocateDraftReadOnlyAsync(store, draftRef.Name, cancellationToken).ConfigureAwait(false);
            if (draft is null)
            {
                return null;
            }

            if (draftRef.Digest is not null
                && !string.Equals(draftRef.Digest, draft.Value.Id.Digest, StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }
        }

        if (draft is { } resolved)
        {
            if (resolved.Artifacts.Format != ModelArtifactFormat.Gguf || resolved.Artifacts.HasProjector)
            {
                return null;
            }

            spec = spec with { DraftModel = resolved.Id };
            artifacts = artifacts with { Draft = resolved.Artifacts };
        }

        spec = spec with { MaxDraftTokens = spec.MaxDraftTokens };
        spec.Validate();
        return (artifacts, options with { Speculation = spec });
    }

    private static Task<RunPlan> ShowFormatPlanAsync(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        ConsoleReporter reporter,
        ModelManifest manifest,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken) =>
        ShowFormatPlanAsync(runtimes, reporter, manifest, artifacts, options, skipOnFailure: false, cancellationToken);

    private static Task<RunPlan> ShowFormatPlanAsync(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        ConsoleReporter reporter,
        ModelManifest manifest,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        bool skipOnFailure,
        CancellationToken cancellationToken) =>
        artifacts.Format == ModelArtifactFormat.OnnxGenAiDirectory
            ? ShowOnnxPlanAsync(runtimes[artifacts.Format], reporter, artifacts, options, skipOnFailure, cancellationToken)
            : ShowPlanAsync(
                runtimes[ModelArtifactFormat.Gguf],
                reporter,
                manifest,
                artifacts,
                options,
                skipOnFailure,
                cancellationToken);

    /// <summary>
    /// Reports what the worker actually allocated, against what was predicted.
    /// </summary>
    private static void ShowMeasured(ConsoleReporter reporter, WorkerMetrics metrics, MemoryEstimate? predicted)
    {
        if (metrics.DeviceMemoryBytes.Count == 0)
        {
            return;
        }

        var measured = metrics.DeviceMemoryBytes.Values.Aggregate(0UL, (sum, bytes) => sum + bytes);

        reporter.Blank();
        reporter.Section("Measured", Predictions(predicted));

        var rows = new List<ConsoleRow>();
        foreach (var (device, bytes) in metrics.DeviceMemoryBytes.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(device)),
                ConsoleCell.Right(ConsoleReporter.Format((long)bytes)),
                ConsoleCell.Left("[grey]held[/]")));
        }

        if (predicted is { DeviceBytes: > 0, IsComplete: true, IsPlacementKnown: true } estimate)
        {
            // Stated as a signed difference rather than as two numbers to subtract. An estimator
            // that is quietly wrong is what spilled a tenth of a model to the CPU in ollama #17099,
            // and it is only ever noticed if the gap is put in front of the reader.
            var over = measured > estimate.DeviceBytes;
            var difference = over ? measured - estimate.DeviceBytes : estimate.DeviceBytes - measured;
            var share = difference * 100.0 / estimate.DeviceBytes;

            // A prediction within a tenth is agreement; naming it as a discrepancy would train the
            // reader to ignore the line that matters when it is genuinely wrong.
            var colour = share < 10 ? "grey" : "yellow";
            var against = estimate.FitsFullyOnDevices ? "predicted" : "predicted on device";
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left("[bold]difference[/]"),
                ConsoleCell.Right($"[{colour}]{(over ? "+" : "-")}{ConsoleReporter.Format((long)difference)}[/]"),
                ConsoleCell.Left($"[grey]{share:F0}% {(over ? "more" : "less")} than {against}[/]")));
        }

        reporter.Columns(rows);
    }

    /// <summary>
    /// Names what was predicted, distinguishing the total from the share expected on device.
    /// </summary>
    private static string? Predictions(MemoryEstimate? predicted) => predicted switch
    {
        null or { DeviceBytes: 0 } or { IsPlacementKnown: false } => null,
        { IsComplete: false } floor => $"lower bound {ConsoleReporter.Format((long)floor.TotalBytes)}",
        { FitsFullyOnDevices: true, HostProjectorBytes: 0 } fits => $"predicted {ConsoleReporter.Format((long)fits.TotalBytes)}",
        var split => $"predicted {ConsoleReporter.Format((long)split.TotalBytes)} total, "
            + $"{ConsoleReporter.Format((long)split.DeviceBytes)} of it on device",
    };

    /// <summary>
    /// Shows an ONNX Runtime GenAI model's plan as a documented lower bound.
    /// </summary>
    private static async Task<RunPlan> ShowOnnxPlanAsync(
        IInferenceRuntime runtime,
        ConsoleReporter reporter,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        bool skipOnFailure,
        CancellationToken cancellationToken)
    {
        var glyphs = reporter.Glyphs;

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or FileNotFoundException or DirectoryNotFoundException)
        {
            if (skipOnFailure)
            {
                return new RunPlan(null, ModelCapabilities.None);
            }

            reporter.Blank();
            reporter.Section("Plan", null);
            reporter.Rich($"[yellow]{glyphs.Warn}[/] [grey]not predictable: {Markup.Escape(ex.Message)}[/]");
            return new RunPlan(null, ModelCapabilities.None);
        }

        var hardware = await runtime.ProbeModelHardwareAsync(artifacts, cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");
        var estimate = runtime.EstimateMemory(info, options, hardware);

        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;
        var context = options.ContextLength is > 0 ? options.ContextLength.Value : info.TrainedContextLength;

        reporter.Blank();
        reporter.Section("Plan (lower bound)", $"onnx runtime genai {glyphs.Separator} "
            + $"{Markup.Escape(info.Architecture)} {glyphs.Separator} {MemoryView.Layers(info)} "
            + $"{glyphs.Separator} ctx {context}");
        MemoryView.Write(reporter, estimate, capacity, device is null ? "host memory" : $"free on {device.Id}");

        reporter.Blank();
        reporter.Rich($"[grey]{glyphs.Warn} lower bound only: the ONNX compute working set is not "
            + "priced, so no fit verdict is claimed; the worker places what it can.[/]");
        return new RunPlan(estimate, info.Capabilities);
    }

    private static async Task<RunPlan> ShowPlanAsync(
        IInferenceRuntime runtime,
        ConsoleReporter reporter,
        ModelManifest manifest,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        bool skipOnFailure,
        CancellationToken cancellationToken)
    {
        var glyphs = reporter.Glyphs;

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is GgufFormatException or IOException)
        {
            if (skipOnFailure)
            {
                return new RunPlan(null, ModelCapabilities.None);
            }

            // A model this reader cannot describe can still be one the worker loads, so this
            // degrades to the size we do know rather than failing the run. No capabilities either,
            // which the spinner reads as "generating" — the honest word for a model nothing here
            // could ask about.
            reporter.Blank();
            reporter.Section("Plan", ConsoleReporter.Format(manifest.TotalSizeBytes));
            reporter.Rich($"[yellow]{glyphs.Warn}[/] [grey]not predictable: {Markup.Escape(ex.Message)}[/]");
            return new RunPlan(null, ModelCapabilities.None);
        }

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");

        // An accelerator that is present and about to go unused costs an order of magnitude and is
        // otherwise indistinguishable from the machine being slow — ollama #14258 and #15918. The
        // daemon logs it; an interactive run has no log the reader is watching, and this is exactly
        // the person who needs to know.
        if (hardware.Devices.Count == 0
            && AcceleratorProbe.Detect() is { Count: > 0 } accelerators)
        {
            reporter.Detail($"{string.Join(", ", accelerators)} detected but unusable by this "
                + "backend · rin backend ls");
        }

        var plan = ModelFitPlanner.Plan(runtime, info, options, hardware);
        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;
        if (!plan.Estimate.IsComplete || !plan.Estimate.IsPlacementKnown)
        {
            reporter.Blank();
            reporter.Section("Memory lower bound", Markup.Escape(info.Architecture));
            reporter.Note("The backend cannot predict the full footprint of these options. No fit verdict or eviction is based on this estimate.");
            if (options.MoeExpertCache is { } cache)
            {
                var budget = cache.AutoFit
                    ? (cache.CacheMiB is { } fitMiB ? $"auto-fit ({fitMiB} MiB)" : "auto-fit")
                    : $"{cache.CacheMiB} MiB";
                reporter.Note($"MoE GPU cache budget: {budget}. The worker reports its actual allocation after loading.");
            }

            MemoryView.Write(reporter, plan.Estimate, capacity, "known allocations only");
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        var context = LlamaCppMemoryEstimator.ResolveContextLength(info, options);

        reporter.Blank();
        reporter.Section("Plan", $"{Markup.Escape(info.Architecture)} {glyphs.Separator} "
            + $"{MemoryView.Layers(info)} {glyphs.Separator} ctx {context}");

        // The same picture rin fit draws, from the same estimate. A user who priced this model
        // before running it should recognise it rather than have to re-read it.
        MemoryView.Write(reporter, plan.Estimate, capacity,
            device is null ? "host memory" : $"free on {device.Id}");

        reporter.Blank();
        if (plan.Fits)
        {
            reporter.Success($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers on device");
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        reporter.Warning($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers fit on device, "
            + $"{ConsoleReporter.Format((long)plan.Estimate.SpilledHostBytes)} spills to host memory");

        if (plan.Remedies.Count == 0)
        {
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        reporter.Blank();
        reporter.Section("What you can do", null);
        reporter.Columns(
        [
            .. plan.Remedies.Select(remedy => ConsoleRow.Of(
                ConsoleCell.Left($"[blue]{Markup.Escape(remedy.Summary)}[/]"),
                ConsoleCell.Right(ConsoleReporter.Format((long)remedy.Estimate.DeviceBytes)),
                ConsoleCell.Left($"[grey]{Markup.Escape(remedy.Cost)}[/]"))),
        ]);

        return new RunPlan(plan.Estimate, info.Capabilities);
    }
}
