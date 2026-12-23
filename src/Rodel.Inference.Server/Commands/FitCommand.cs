// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Prices a load and, when it does not fit, prints what would.
/// </summary>
/// <remarks>
/// This is the roadmap's second experience principle made reachable: the scheduler computes exact
/// footprints anyway, so showing them, and the alternatives, replaces the worst moment in every
/// competing tool - a load that fails with nothing but an out-of-memory message.
/// </remarks>
internal static class FitCommand
{
    public static async Task<int> ExecuteAsync(
        string modelReference,
        int? contextLength,
        int? parallelSequences,
        string? modelsDirectory,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            reporter.Failure($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // A short name is refused here too, rather than reported as absent from the store. It is
        // absent, but saying so would advise fetching it — and the fetch would refuse in turn.
        if (!reference.IsQualified)
        {
            var state = await context.Index
                .GetAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);

            reporter.Refusal(ShortNameRefusal.Compose(reference, state, "pull"));
            return 1;
        }

        // Fitting describes a model this machine already holds. Downloading one to answer a question
        // about whether it would fit is the opposite of the point.
        var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null || !manifest.Layers.All(layer => context.Store.Blobs.Contains(layer.Digest)))
        {
            reporter.Failure($"'{reference}' is not in the store.");
            reporter.Detail($"fetch it first with: rin pull {reference}");
            return 1;
        }

        var artifacts = ModelAcquisition.Artifacts(context, manifest);

        if (manifest.IsOnnxDirectory)
        {
            return await FitOnnxAsync(
                    context,
                    reporter,
                    reference,
                    manifest,
                    artifacts,
                    contextLength,
                    parallelSequences,
                    cancellationToken)
                .ConfigureAwait(false);
        }

        if (manifest.IsAudioCppDirectory)
        {
            return await FitAudioCppAsync(
                    context,
                    reporter,
                    reference,
                    artifacts,
                    contextLength,
                    parallelSequences,
                    cancellationToken)
                .ConfigureAwait(false);
        }

        var runtime = new LlamaCppRuntime(
            context.Payloads,
            context.Backend);

        ModelInfo model;
        try
        {
            model = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (GgufFormatException ex)
        {
            reporter.Failure(ex.Message);
            return 1;
        }

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");

        var options = new ModelLoadOptions
        {
            ContextLength = contextLength,
            ParallelSequences = parallelSequences ?? 1,
        };

        var plan = ModelFitPlanner.Plan(runtime, model, options, hardware);
        var resolvedContext = LlamaCppMemoryEstimator.ResolveContextLength(model, options);
        var resolvedSequences = LlamaCppMemoryEstimator.ResolveSequenceCount(options);
        var glyphs = reporter.Glyphs;

        // The device the plan was priced against, so the bars and the verdict describe one budget
        // rather than an aggregate that no single card has to satisfy.
        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;

        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)model.FileSizeBytes));
        reporter.Rich($"[grey]{Markup.Escape(model.Architecture)} {glyphs.Separator} "
            + $"{Markup.Escape(model.Quantization ?? "unknown quantization")} {glyphs.Separator} "
            + $"{MemoryView.Layers(model)} {glyphs.Separator} trained context {model.TrainedContextLength}[/]");
        reporter.Rich($"[grey]{Markup.Escape(Describe(model.Capabilities, glyphs))}[/]");

        reporter.Blank();

        // Both numbers are the resolved ones, not the requested ones. The worker is started without
        // --parallel unless a caller asked for more than one, and llama-server then chooses four
        // slots for itself — so printing the request beside a prediction made from the resolution
        // would put two different sequence counts on one screen.
        reporter.Section("Memory", $"ctx {resolvedContext} {glyphs.Separator} "
            + $"parallel {resolvedSequences} {glyphs.Separator} KV {Describe(options.KvCacheType)}");

        MemoryView.Write(reporter, plan.Estimate, capacity, device is null ? "host memory" : "free");

        reporter.Blank();
        if (device is not null)
        {
            reporter.Section(device.Id, Markup.Escape(device.Name)
                + (device.IsIntegrated ? $" {glyphs.Separator} integrated" : string.Empty));
        }
        else
        {
            reporter.Section("CPU", "no accelerator visible");
        }

        if (!plan.Estimate.IsComplete || !plan.Estimate.IsPlacementKnown)
        {
            reporter.Note("Memory lower bound only; the backend cannot predict the full footprint. Fit is unknown.");
            return 0;
        }

        if (plan.Fits)
        {
            reporter.Success($"fits {glyphs.Separator} {plan.Estimate.GpuLayers}/{model.BlockCount} layers on device");
            reporter.Blank();
            return 0;
        }

        reporter.Failure($"does not fit {glyphs.Separator} {plan.Estimate.GpuLayers}/{model.BlockCount} layers "
            + $"on device {glyphs.Separator} {ConsoleReporter.Format((long)plan.Estimate.SpilledHostBytes)} spills to host");

        reporter.Blank();
        reporter.Section("What you can do", null);

        if (plan.Remedies.Count == 0)
        {
            reporter.Rich("[grey]No single change makes this model fit on this hardware.[/]");
            reporter.Blank();
            return 1;
        }

        // Each remedy is shown as what to type, what it would then cost, and what it costs you —
        // the third column being the one that stops a suggestion reading as a free win.
        var remedies = new List<ConsoleRow>();
        foreach (var remedy in plan.Remedies)
        {
            var fits = remedy.Estimate.DeviceBytes <= capacity;
            remedies.Add(ConsoleRow.Of(
                ConsoleCell.Left($"[blue]{Markup.Escape(remedy.Summary)}[/]"),
                ConsoleCell.Right(ConsoleReporter.Format((long)remedy.Estimate.DeviceBytes)),
                ConsoleCell.Left(fits
                    ? $"[green]{glyphs.Ok} fits[/] [grey]{glyphs.Separator} {Markup.Escape(remedy.Cost)}[/]"
                    : $"[yellow]{glyphs.Warn} still spills[/] [grey]{glyphs.Separator} {Markup.Escape(remedy.Cost)}[/]")));
        }

        reporter.Columns(remedies);
        reporter.Blank();
        return 1;
    }

    /// <summary>
    /// Prices an ONNX Runtime GenAI model as a documented lower bound.
    /// </summary>
    /// <remarks>
    /// The ONNX estimate is incomplete: the transient compute working set is not priced (no
    /// coefficient measured on hardware this project has), so it is a floor. It is labelled as one,
    /// and no fits / does-not-fit verdict and no numeric remedies are printed from it — a floor
    /// cannot support either, and claiming one would be the confident-and-wrong failure this
    /// codebase avoids. The runtime is chosen by format; canonical CUDA0 is the single GPU here.
    /// </remarks>
    private static async Task<int> FitOnnxAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        ModelManifest manifest,
        ModelArtifacts artifacts,
        int? contextLength,
        int? parallelSequences,
        CancellationToken cancellationToken)
    {
        var runtime = context.CreateOnnxRuntime();
        var glyphs = reporter.Glyphs;

        ModelInfo model;
        try
        {
            model = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or FileNotFoundException or DirectoryNotFoundException)
        {
            reporter.Failure(ex.Message);
            return 1;
        }

        var options = new ModelLoadOptions { ContextLength = contextLength };
        if (parallelSequences is not null)
        {
            reporter.Failure(
                "The ONNX Runtime GenAI worker is single-flight; --parallel is a llama.cpp option.");
            return 1;
        }

        var hardware = await runtime.ProbeModelHardwareAsync(artifacts, cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");

        if (OnnxGenAiRuntime.DescribeUnsupportedLoadOptions(options) is { } unsupported)
        {
            reporter.Failure(unsupported);
            return 1;
        }

        var estimate = runtime.EstimateMemory(model, options, hardware);
        var resolvedContext = contextLength is > 0 ? contextLength.Value : model.TrainedContextLength;

        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;

        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)model.FileSizeBytes));
        reporter.Rich($"[grey]onnx runtime genai {glyphs.Separator} {Markup.Escape(model.Architecture)} "
            + $"{glyphs.Separator} {MemoryView.Layers(model)} {glyphs.Separator} trained context "
            + $"{model.TrainedContextLength}[/]");
        reporter.Rich($"[grey]{Markup.Escape(Describe(model.Capabilities, glyphs))}[/]");

        reporter.Blank();
        reporter.Section("Memory (lower bound)", $"ctx {resolvedContext} {glyphs.Separator} weights + f16 KV cache");
        MemoryView.Write(reporter, estimate, capacity, device is null ? "host memory" : "free");

        reporter.Blank();
        if (device is not null)
        {
            reporter.Section(device.Id, Markup.Escape(device.Name));
        }
        else
        {
            reporter.Section("CPU", "no accelerator visible");
        }

        // A floor, not a verdict. The transient compute allocation is not priced, so this cannot say
        // whether the model fits; the worker is the authority on what it can place.
        reporter.Rich($"[grey]{glyphs.Warn} lower bound only: the ONNX compute working set is not "
            + "priced, so this is a floor rather than a fits / does-not-fit verdict.[/]");
        reporter.Blank();
        return 0;
    }

    private static async Task<int> FitAudioCppAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        ModelArtifacts artifacts,
        int? contextLength,
        int? parallelSequences,
        CancellationToken cancellationToken)
    {
        if (contextLength is not null || parallelSequences is not null)
        {
            reporter.Failure("audio.cpp speech models do not accept --ctx or --parallel.");
            return 1;
        }

        var runtime = context.CreateAudioCppRuntime();
        ModelInfo model;
        try
        {
            model = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException
            or InvalidDataException
            or FileNotFoundException
            or DirectoryNotFoundException)
        {
            reporter.Failure(failure.Message);
            return 1;
        }

        var options = new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize };
        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "audio.cpp");
        var estimate = runtime.EstimateMemory(model, options, hardware);
        var glyphs = reporter.Glyphs;

        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)model.FileSizeBytes));
        reporter.Rich($"[grey]audio.cpp {glyphs.Separator} {Markup.Escape(model.Architecture)}[/]");
        reporter.Rich($"[grey]{Markup.Escape(Describe(model.Capabilities, glyphs))}[/]");

        reporter.Blank();
        reporter.Section("Memory (lower bound)", "model files only");
        MemoryView.Write(reporter, estimate, hardware.FreeSystemMemoryBytes, "host memory");

        reporter.Blank();
        reporter.Rich($"[grey]{glyphs.Warn} lower bound only: audio.cpp does not report its graph "
            + "or device allocations, so this is not a fits / does-not-fit verdict.[/]");
        reporter.Blank();
        return 0;
    }

    private static string Describe(KvCacheType type) => type switch
    {
        KvCacheType.Q8_0 => "q8_0",
        KvCacheType.Q4_0 => "q4_0",
        KvCacheType.F8_E4M3 => "f8_e4m3",
        _ => "f16",
    };

    /// <summary>
    /// Names a model's capabilities in words a reader recognises.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The enum's own <c>ToString</c> produces <c>structuredoutput</c>, which is not a phrase; the
    /// flags are spelled out and separated by the same mark the rest of the output uses.
    /// </para>
    /// <para>
    /// Internal rather than private so a test can assert that every declared flag is named here. A
    /// flag with no phrase is a flag nothing in the product can explain, and the one that had none
    /// was also the one nothing could produce — see ADR 0027.
    /// </para>
    /// </remarks>
    /// <param name="capabilities">The capabilities to name.</param>
    /// <param name="glyphs">The glyph set the surrounding output uses.</param>
    /// <returns>The capabilities as a readable phrase.</returns>
    internal static string Describe(ModelCapabilities capabilities, ConsoleGlyphs glyphs)
    {
        if (capabilities is ModelCapabilities.None)
        {
            return "no declared capabilities";
        }

        var names = new List<string>();
        if (capabilities.HasFlag(ModelCapabilities.Chat)) { names.Add("chat"); }

        if (capabilities.HasFlag(ModelCapabilities.Completion)) { names.Add("completion"); }

        if (capabilities.HasFlag(ModelCapabilities.Tools)) { names.Add("tools"); }

        if (capabilities.HasFlag(ModelCapabilities.StructuredOutput)) { names.Add("structured output"); }

        if (capabilities.HasFlag(ModelCapabilities.Reasoning)) { names.Add("reasoning"); }

        if (capabilities.HasFlag(ModelCapabilities.Vision)) { names.Add("vision"); }

        if (capabilities.HasFlag(ModelCapabilities.Audio)) { names.Add("audio"); }

        if (capabilities.HasFlag(ModelCapabilities.Embedding)) { names.Add("embedding"); }

        if (capabilities.HasFlag(ModelCapabilities.Reranking)) { names.Add("reranking"); }

        if (capabilities.HasFlag(ModelCapabilities.SpeechSynthesis)) { names.Add("speech synthesis"); }

        return names.Count == 0
            ? capabilities.ToString().ToLowerInvariant()
            : string.Join($" {glyphs.Separator} ", names);
    }
}
