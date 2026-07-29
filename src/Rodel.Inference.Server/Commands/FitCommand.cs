using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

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

        Console.WriteLine();
        reporter.Section("Model");
        reporter.Detail($"{reference} · {model.Architecture} · {model.Quantization ?? "unknown"} · "
            + $"{ConsoleReporter.Format((long)model.FileSizeBytes)}");
        reporter.Detail($"{model.BlockCount} layers · trained context {model.TrainedContextLength} · "
            + $"{Describe(model.Capabilities)}");

        reporter.Section("Hardware");
        if (hardware.Devices.Count == 0)
        {
            reporter.Detail("no accelerator visible; everything runs on the CPU");
        }

        foreach (var device in hardware.Devices)
        {
            reporter.Detail($"{device.Id} · {device.Name} · "
                + $"{ConsoleReporter.Format((long)device.FreeMemoryBytes)} free of "
                + $"{ConsoleReporter.Format((long)device.TotalMemoryBytes)}"
                + (device.IsIntegrated ? " · integrated" : string.Empty));
        }

        var options = new ModelLoadOptions
        {
            ContextLength = contextLength,
            ParallelSequences = parallelSequences ?? 1,
        };

        var plan = ModelFitPlanner.Plan(runtime, model, options, hardware);
        var resolvedContext = LlamaCppMemoryEstimator.ResolveContextLength(model, options);

        reporter.Section("Plan");
        reporter.Detail($"ctx {resolvedContext} · parallel {options.ParallelSequences} · "
            + $"KV {Describe(options.KvCacheType)}");
        reporter.Detail($"weights {ConsoleReporter.Format((long)plan.Estimate.WeightsBytes)} + "
            + $"KV {ConsoleReporter.Format((long)plan.Estimate.KvCacheBytes)} + "
            + $"compute {ConsoleReporter.Format((long)plan.Estimate.ComputeBufferBytes)} = "
            + $"{ConsoleReporter.Format((long)plan.Estimate.TotalBytes)}");

        if (plan.Fits)
        {
            reporter.Detail($"{plan.Estimate.GpuLayers}/{model.BlockCount} layers on device · fits");
            Console.WriteLine();
            return 0;
        }

        reporter.Detail($"x {plan.Estimate.GpuLayers}/{model.BlockCount} layers fit on device, "
            + $"{ConsoleReporter.Format((long)plan.Estimate.HostBytes)} would spill to host memory");

        if (plan.Remedies.Count == 0)
        {
            reporter.Section("What you can do");
            reporter.Detail("no single change makes this model fit on this hardware");
            Console.WriteLine();
            return 1;
        }

        reporter.Section("What you can do");
        foreach (var remedy in plan.Remedies)
        {
            reporter.Detail($"{remedy.Summary,-22} {ConsoleReporter.Format((long)remedy.Estimate.DeviceBytes),9}  "
                + remedy.Cost);
        }

        Console.WriteLine();
        return 1;
    }

    private static string Describe(KvCacheType type) => type switch
    {
        KvCacheType.Q8_0 => "q8_0",
        KvCacheType.Q4_0 => "q4_0",
        _ => "f16",
    };

    private static string Describe(ModelCapabilities capabilities) =>
        capabilities is ModelCapabilities.None ? "no declared capabilities" : capabilities.ToString().ToLowerInvariant();
}
