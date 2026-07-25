using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>Lists what the store holds.</summary>
internal static class ListCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        var references = context.Store.List();
        if (references.Count == 0)
        {
            Console.WriteLine("No models stored. Pull one with:");
            Console.WriteLine("  rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");
            return 0;
        }

        Console.WriteLine($"{"NAME",-44} {"SIZE",9}  {"REVISION",-10} LICENCE");

        foreach (var reference in references.OrderBy(r => r.ToString(), StringComparer.Ordinal))
        {
            var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
            if (manifest is null)
            {
                continue;
            }

            var revision = manifest.Revision.Length > 8 ? manifest.Revision[..8] : manifest.Revision;

            Console.WriteLine(
                $"{reference,-44} {ConsoleReporter.Format(manifest.TotalSizeBytes),9}  "
                + $"{revision,-10} {manifest.License ?? "not declared"}");
        }

        return 0;
    }
}

/// <summary>Removes a model, and any content no other name still needs.</summary>
internal static class RemoveCommand
{
    public static async Task<int> ExecuteAsync(string modelReference, CancellationToken cancellationToken)
    {
        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            Console.WriteLine($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        var removed = await context.Store.RemoveAsync(reference, cancellationToken).ConfigureAwait(false);
        if (removed.Count == 0)
        {
            // Zero removed blobs is ambiguous on its own: either the name was unknown, or its
            // content is still reachable from another name.
            var stillKnown = context.Store.List().Any(r => r.ToString() == reference.ToString());
            Console.WriteLine(stillKnown
                ? $"Removed '{reference}'. Its content is shared and was kept."
                : $"'{reference}' is not stored.");

            return 0;
        }

        Console.WriteLine($"Removed '{reference}' and {removed.Count} blob(s).");
        return 0;
    }
}

/// <summary>Reports what this machine can run.</summary>
internal static class DoctorCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        Console.WriteLine();
        Console.WriteLine("  Machine");
        Console.WriteLine($"    {Environment.ProcessorCount} logical processors · "
            + $"{System.Runtime.InteropServices.RuntimeInformation.OSArchitecture} · "
            + $"{System.Runtime.InteropServices.RuntimeInformation.OSDescription}");

        Console.WriteLine("  Store");
        Console.WriteLine($"    models    {context.Paths.Models}");
        Console.WriteLine($"    runtimes  {context.Paths.Runtimes}");
        Console.WriteLine($"    {context.Store.List().Count} model(s), "
            + $"{context.Store.Blobs.List().Count} blob(s)");

        // Reachability is measured rather than inferred from locale or address: it answers the
        // question that actually matters, and guessing at a user's location would be presumptuous.
        Console.WriteLine("  Registries");
        foreach (var source in context.Sources)
        {
            var latency = await source.ProbeAsync(cancellationToken).ConfigureAwait(false);
            Console.WriteLine(latency is { } elapsed
                ? $"    {source.Id,-12} {elapsed.TotalMilliseconds,6:F0} ms"
                : $"    {source.Id,-12} unreachable");
        }

        Console.WriteLine("  Backend");
        var accelerators = Runtime.LlamaCpp.AcceleratorProbe.Detect();
        var candidates = Runtime.LlamaCpp.LlamaCppPayloadResolver.Resolve(
            accelerators,
            architecture: Runtime.LlamaCpp.AcceleratorProbe.ProcessArchitecture);

        Console.WriteLine($"    accelerators {(accelerators.Count == 0 ? "none detected" : string.Join(", ", accelerators))}");
        Console.WriteLine($"    candidates   {string.Join(", ", candidates)}");

        try
        {
            var build = await context.Payloads.GetLatestBuildAsync(cancellationToken).ConfigureAwait(false);
            var installed = context.Payloads.FindBest(candidates, build);

            Console.WriteLine($"    llama.cpp {build}");
            Console.WriteLine(installed is null
                ? "    not installed yet; it is fetched on first run"
                : $"    installed at {installed.Directory}");
        }
        catch (HttpRequestException)
        {
            Console.WriteLine("    release feed unreachable; a previously installed backend still works");
        }

        // Devices come from the installed payload rather than from a vendor library, so the free
        // figures are the ones the loader itself will see.
        Console.WriteLine("  Devices");
        var runtime = new Runtime.LlamaCpp.LlamaCppRuntime(
            context.Payloads,
            new Runtime.LlamaCpp.LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.Runtimes.Path });

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false);
        if (hardware is null || hardware.Devices.Count == 0)
        {
            Console.WriteLine("    none visible; install a backend and re-run to enumerate");
        }
        else
        {
            foreach (var device in hardware.Devices)
            {
                Console.WriteLine($"    {device.Id,-10} {device.Name} · "
                    + $"{ConsoleReporter.Format((long)device.FreeMemoryBytes)} free of "
                    + $"{ConsoleReporter.Format((long)device.TotalMemoryBytes)}"
                    + (device.IsIntegrated ? " · integrated" : string.Empty));
            }
        }

        Console.WriteLine();
        return 0;
    }
}
