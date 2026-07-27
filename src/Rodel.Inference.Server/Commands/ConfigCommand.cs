using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>Shows and changes where things are stored.</summary>
internal static class ConfigCommand
{
    public static async Task<int> ShowAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        Console.WriteLine();
        Console.WriteLine("  Paths");
        Console.WriteLine($"    models    {context.Paths.Models}");
        Console.WriteLine($"    runtimes  {context.Paths.Runtimes}");
        Console.WriteLine($"    config    {context.Paths.ConfigurationPath}"
            + (File.Exists(context.Paths.ConfigurationPath) ? string.Empty : " (not created yet)"));

        Console.WriteLine();
        Console.WriteLine("  Registry");
        Console.WriteLine($"    huggingface  {context.HuggingFace}");
        Console.WriteLine("    modelscope   https://modelscope.cn/ (default)");
        Console.WriteLine($"    index        {context.ModelIndexEndpoint}");

        Console.WriteLine();
        Console.WriteLine("  Precedence");
        Console.WriteLine("    1  --models-dir / --runtimes-dir");
        Console.WriteLine("    2  RODEL_INFERENCE_MODELS / RODEL_INFERENCE_RUNTIMES");
        Console.WriteLine("    3  config.json");
        Console.WriteLine("    4  default");
        Console.WriteLine();
        Console.WriteLine("    Each path resolves on its own, so the two can come from different");
        Console.WriteLine("    sources. To place both under one root: rin config set --home <path>");
        Console.WriteLine();
        Console.WriteLine("    The registry endpoint follows the same order, minus the command line:");
        Console.WriteLine("    HF_ENDPOINT, then config.json, then the public hub.");
        Console.WriteLine();
        Console.WriteLine("    The model index endpoint is config.json only: no standard variable");
        Console.WriteLine("    names it, and a new one would have to be discovered to be used.");

        var problems = ReportProblems(context.Paths);

        Console.WriteLine();
        return problems ? 1 : 0;
    }

    public static async Task<int> SetAsync(
        string? modelsPath,
        string? runtimesPath,
        string? homePath,
        string? huggingFaceEndpoint,
        string? indexEndpoint,
        CancellationToken cancellationToken)
    {
        if (modelsPath is null && runtimesPath is null && homePath is null
            && huggingFaceEndpoint is null && indexEndpoint is null)
        {
            Console.WriteLine(
                "Nothing to set. Pass --models-dir, --runtimes-dir, --home, --hf-endpoint or --index.");
            return 2;
        }

        // Rejected rather than coerced, and before anything is written. A value that cannot be
        // reached is more useful handed back to whoever wrote it than silently replaced by a
        // default they did not ask for.
        if (huggingFaceEndpoint is { Length: > 0 } && !RegistryEndpoints.TryParse(huggingFaceEndpoint, out _))
        {
            Console.WriteLine($"  x '{huggingFaceEndpoint}' is not an http or https endpoint.");
            Console.WriteLine("    expected something like https://hf-mirror.com");
            return 2;
        }

        if (indexEndpoint is { Length: > 0 } && !IsDocumentEndpoint(indexEndpoint))
        {
            Console.WriteLine($"  x '{indexEndpoint}' is not an http or https address.");
            Console.WriteLine("    expected the address of a model-index.json document");
            return 2;
        }

        // --home is expanded here rather than being remembered as a root, so what gets persisted is
        // two concrete paths. Nothing general survives into resolution to disagree with anything
        // specific later.
        if (homePath is not null)
        {
            var expanded = StorePaths.ExpandHome(homePath);
            modelsPath ??= expanded.ModelsPath;
            runtimesPath ??= expanded.RuntimesPath;
        }

        var existing = await StorePaths.LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false) ?? new StoreConfiguration();

        var updated = existing with
        {
            ModelsPath = modelsPath is null ? existing.ModelsPath : Path.GetFullPath(modelsPath),
            RuntimesPath = runtimesPath is null ? existing.RuntimesPath : Path.GetFullPath(runtimesPath),

            // An empty string clears it, which is how somebody goes back to the public hub without
            // editing the file by hand.
            HuggingFaceEndpoint = huggingFaceEndpoint switch
            {
                null => existing.HuggingFaceEndpoint,
                "" => null,
                var value => RegistryEndpoints.TryParse(value, out var parsed)
                    ? parsed.ToString()
                    : existing.HuggingFaceEndpoint,
            },

            ModelIndexEndpoint = indexEndpoint switch
            {
                null => existing.ModelIndexEndpoint,
                "" => null,
                var value => value.Trim(),
            },
        };

        // Writability is checked before the setting is persisted. Saving a path that cannot be
        // written to would reproduce the failure that crash-looped ollama #2147, except the user
        // would only discover it on the next run.
        foreach (var candidate in new[] { updated.ModelsPath, updated.RuntimesPath })
        {
            if (candidate is null)
            {
                continue;
            }

            if (StorePaths.CheckWritable(candidate) is { } problem)
            {
                Console.WriteLine($"  x {candidate}");
                Console.WriteLine($"    cannot be written to: {problem}");
                Console.WriteLine("    the setting was not saved");
                return 1;
            }
        }

        await StorePaths.SaveConfigurationAsync(updated, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        Console.WriteLine($"Saved to {StorePaths.DefaultConfigurationPath}");

        // The old location keeps its content: content-addressed blobs make a later move safe, but
        // silently orphaning gigabytes without saying so would not be.
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        Console.WriteLine();
        Console.WriteLine($"  models    {context.Paths.Models}");
        Console.WriteLine($"  runtimes  {context.Paths.Runtimes}");
        Console.WriteLine($"  registry  {context.HuggingFace}");
        Console.WriteLine($"  index     {context.ModelIndexEndpoint}");

        var stored = context.Store.List().Count;
        if (stored == 0)
        {
            Console.WriteLine();
            Console.WriteLine("  The new models directory is empty. Anything previously downloaded is");
            Console.WriteLine("  still in the old location and can be copied across or re-fetched.");
        }

        ReportProblems(context.Paths);
        Console.WriteLine();
        return 0;
    }

    /// <summary>Whether a value addresses one document over http or https.</summary>
    /// <param name="value">The value as written.</param>
    /// <returns><see langword="true"/> when it is usable.</returns>
    private static bool IsDocumentEndpoint(string value) =>
        Uri.TryCreate(value.Trim(), UriKind.Absolute, out var parsed)
        && parsed.Scheme is "http" or "https";

    /// <summary>Reports anything about the resolved paths that will cause trouble later.</summary>
    /// <param name="paths">The resolved paths.</param>
    /// <returns><see langword="true"/> when a blocking problem was found.</returns>
    private static bool ReportProblems(StorePaths paths)
    {
        var blocking = false;

        foreach (var (label, resolved) in new[] { ("models", paths.Models), ("runtimes", paths.Runtimes) })
        {
            if (StorePaths.CheckWritable(resolved.Path) is { } problem)
            {
                Console.WriteLine();
                Console.WriteLine($"  x {label} directory is not usable: {problem}");
                Console.WriteLine($"    {resolved.Path}");
                blocking = true;
            }

            if (StorePaths.CheckNativeSafety(resolved.Path) is { } risk)
            {
                Console.WriteLine();
                Console.WriteLine($"  ! {label} path {risk}");
                Console.WriteLine($"    {resolved.Path}");
            }
        }

        return blocking;
    }
}
