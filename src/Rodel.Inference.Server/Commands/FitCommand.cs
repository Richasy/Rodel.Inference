using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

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
        if (manifest is null || !context.Store.Blobs.Contains(manifest.GetModelLayer().Digest))
        {
            reporter.Failure($"'{reference}' is not in the store.");
            reporter.Detail($"fetch it first with: rin pull {reference}");
            return 1;
        }

        var artifacts = new ModelArtifacts(
            context.Store.Blobs.GetPath(manifest.GetModelLayer().Digest),
            manifest.ProjectorLayer is { } projector
                ? context.Store.Blobs.GetPath(projector.Digest)
                : null);

        var runtime = new LlamaCppRuntime(
            context.Payloads,
            new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });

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
        var glyphs = reporter.Glyphs;

        // The device the plan was priced against, so the bars and the verdict describe one budget
        // rather than an aggregate that no single card has to satisfy.
        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;

        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)model.FileSizeBytes));
        reporter.Rich($"[grey]{Markup.Escape(model.Architecture)} {glyphs.Separator} "
            + $"{Markup.Escape(model.Quantization ?? "unknown quantization")} {glyphs.Separator} "
            + $"{model.BlockCount} layers {glyphs.Separator} trained context {model.TrainedContextLength}[/]");
        reporter.Rich($"[grey]{Markup.Escape(Describe(model.Capabilities, glyphs))}[/]");

        reporter.Blank();
        reporter.Section("Memory", $"ctx {resolvedContext} {glyphs.Separator} "
            + $"parallel {options.ParallelSequences} {glyphs.Separator} KV {Describe(options.KvCacheType)}");

        var breakdown = new List<ConsoleRow>
        {
            Component("weights", plan.Estimate.WeightsBytes, capacity, glyphs.Primary, glyphs.Empty, "green"),
            Component("KV cache", plan.Estimate.KvCacheBytes, capacity, glyphs.Secondary, glyphs.Empty, "yellow"),
            Component("compute", plan.Estimate.ComputeBufferBytes, capacity, glyphs.Tertiary, glyphs.Empty, "blue"),
        };

        // The total is stated against the budget rather than drawn: when it exceeds the device a bar
        // would simply be full, and "of 22.5 GB free" is the fact that a full bar cannot express.
        var overflows = plan.Estimate.TotalBytes > capacity;
        breakdown.Add(ConsoleRow.Of(
            ConsoleCell.Left("[bold]total[/]"),
            ConsoleCell.Right(overflows
                ? $"[bold red]{ConsoleReporter.Format((long)plan.Estimate.TotalBytes)}[/]"
                : $"[bold]{ConsoleReporter.Format((long)plan.Estimate.TotalBytes)}[/]"),
            ConsoleCell.Left($"[grey]of {ConsoleReporter.Format((long)capacity)} "
                + (device is null ? "host memory" : "free") + "[/]")));

        reporter.Columns(breakdown);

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

        if (plan.Fits)
        {
            reporter.Success($"fits {glyphs.Separator} {plan.Estimate.GpuLayers}/{model.BlockCount} layers on device");
            reporter.Blank();
            return 0;
        }

        reporter.Failure($"does not fit {glyphs.Separator} {plan.Estimate.GpuLayers}/{model.BlockCount} layers "
            + $"on device {glyphs.Separator} {ConsoleReporter.Format((long)plan.Estimate.HostBytes)} spills to host");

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
    /// Builds one row of the memory breakdown: what it is, how much, and how much of the budget.
    /// </summary>
    /// <remarks>
    /// The bar is drawn against the device's free memory rather than against the model's own total,
    /// because the question being answered is "will this fit", not "what fraction of the model is
    /// the cache". Reading it, an oversized KV cache is visible before any number is compared.
    /// </remarks>
    private static ConsoleRow Component(
        string name, ulong bytes, ulong capacity, char fill, char empty, string colour)
    {
        var bar = ConsoleLayout.Bar(bytes, capacity, fill, empty);
        var over = bytes > capacity;
        return ConsoleRow.Of(
            ConsoleCell.Left(name),
            ConsoleCell.Right(over
                ? $"[red]{ConsoleReporter.Format((long)bytes)}[/]"
                : ConsoleReporter.Format((long)bytes)),
            ConsoleCell.Left($"[{(over ? "red" : colour)}]{bar}[/]"));
    }

    private static string Describe(KvCacheType type) => type switch
    {
        KvCacheType.Q8_0 => "q8_0",
        KvCacheType.Q4_0 => "q4_0",
        _ => "f16",
    };

    /// <summary>
    /// Names a model's capabilities in words a reader recognises.
    /// </summary>
    /// <remarks>
    /// The enum's own <c>ToString</c> produces <c>structuredoutput</c>, which is not a phrase; the
    /// flags are spelled out and separated by the same mark the rest of the output uses.
    /// </remarks>
    private static string Describe(ModelCapabilities capabilities, ConsoleGlyphs glyphs)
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

        return names.Count == 0
            ? capabilities.ToString().ToLowerInvariant()
            : string.Join($" {glyphs.Separator} ", names);
    }
}
