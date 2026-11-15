// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>
/// Acquires a model into the store without running it.
/// </summary>
/// <remarks>
/// Separate from <c>run</c> because acquiring and using are different acts with different failure
/// modes and different places to do them: a model is fetched once, often on a fast network or in a
/// script, and used many times afterwards.
/// </remarks>
internal static class PullCommand
{
    public static async Task<int> ExecuteAsync(
        string modelReference,
        string? modelsDirectory,
        bool acceptLicense,
        CancellationToken cancellationToken,
        string? draftFile = null)
    {
        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            Console.WriteLine($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // Reported before anything is fetched. Discovering it after a multi-gigabyte download is the
        // failure ollama #2147 records.
        if (StorePaths.CheckWritable(context.Paths.Models.Path) is { } problem)
        {
            reporter.Failure($"models directory is not usable: {problem}");
            reporter.Detail(context.Paths.Models.ToString());
            reporter.Detail("change it with: rin config set --models-dir <path>");
            return 1;
        }

        Console.WriteLine();

        AcquiredModel? acquired;
        try
        {
            acquired = await ModelAcquisition
                .AcquireAsync(
                    context,
                    reporter,
                    reference,
                    "pull",
                    acceptLicense,
                    cancellationToken,
                    draftFile)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return 130;
        }

        if (acquired is null)
        {
            Console.WriteLine();
            return 1;
        }

        // An explicit result line. ollama's pull reaches 100% and exits, and "how do I know it
        // finished" is asked repeatedly; a percentage is not an outcome.
        reporter.Section("Stored");
        reporter.Detail($"{reference}");
        reporter.Detail($"{ConsoleReporter.Format(acquired.Manifest.TotalSizeBytes)} · "
            + $"{acquired.Manifest.Layers.Count} file(s) · {acquired.ModelPath}");

        if (acquired.WasAlreadyStored)
        {
            reporter.Detail("nothing was transferred");
        }

        if (DescribeNextStep(acquired.Manifest, reference) is { } next)
        {
            Console.WriteLine();
            Console.WriteLine($"  {next}");
            Console.WriteLine();
        }

        return 0;
    }

    internal static string? DescribeNextStep(ModelManifest manifest, ModelReference reference)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(reference);
        if (manifest.IsDraft) return $"Use {reference} as draftModel in a generation profile.";

        return manifest.IsAudioCppDirectory
            ? null
            : $"Run it with: rin run {reference}";
    }
}
