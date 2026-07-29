using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>What acquiring a model produced.</summary>
/// <param name="Manifest">What was stored.</param>
/// <param name="ModelPath">The path a loader should be given.</param>
/// <param name="ProjectorPath">The projector's path, when the model is multimodal.</param>
/// <param name="WasAlreadyStored">Whether nothing had to be fetched.</param>
internal sealed record AcquiredModel(
    ModelManifest Manifest,
    string ModelPath,
    string? ProjectorPath,
    bool WasAlreadyStored);

/// <summary>
/// Gets a model into the store, whatever is going to be done with it afterwards.
/// </summary>
/// <remarks>
/// One implementation for <c>run</c> and <c>pull</c>. Two would drift, and the things they would
/// drift on — which shards are fetched, whether the disk was checked, what provenance is shown
/// before any bytes move — are the things that matter.
/// </remarks>
internal static class ModelAcquisition
{
    /// <summary>
    /// Ensures a model is in the store, fetching it if it is not.
    /// </summary>
    /// <param name="context">Store, registries and index.</param>
    /// <param name="reporter">Where progress and provenance are written.</param>
    /// <param name="reference">The model to acquire.</param>
    /// <param name="command">The command being run, named in the refusal a short name produces.</param>
    /// <param name="cancellationToken">Cancels the acquisition; partial files are kept.</param>
    /// <returns>The stored model, or null when it could not be acquired.</returns>
    public static async Task<AcquiredModel?> AcquireAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        string command,
        CancellationToken cancellationToken)
    {
        // Refused before the store is consulted, so the answer does not depend on what happens to be
        // on this machine. Nothing can be stored under a short name either, because nothing can be
        // fetched by one.
        if (!reference.IsQualified)
        {
            var state = await context.Index
                .GetAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);

            reporter.Section("Model");
            reporter.Refusal(ShortNameRefusal.Compose(reference, state, command));
            return null;
        }

        // A model already in the store needs no network at all, which is what makes the second run
        // instant even offline — and what makes a repeated pull a stated no-op rather than a
        // re-download.
        var stored = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (stored is not null && HasEveryLayer(context, stored))
        {
            reporter.Section("Model");
            Describe(reporter, stored);
            reporter.Detail("already in the store");

            return new AcquiredModel(
                stored,
                SplitModel.GetLoadPath(context.Store.Layout, context.Store.Blobs, stored),
                stored.ProjectorLayer is { } layer ? context.Store.Blobs.GetPath(layer.Digest) : null,
                WasAlreadyStored: true);
        }

        reporter.Section("Model");

        ModelResolution? resolution;
        try
        {
            resolution = await context.ResolveAsync(reference, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is InvalidOperationException or HttpRequestException)
        {
            // HttpRequestException as well: resolution reaches a registry, and everything other
            // than a 404 arrives as one. Without it a 401, a 429 or a 500 leaves the command with
            // an unhandled exception and the user with a stack trace, while the sibling path in
            // IndexBuildCommand has always caught the same class and printed one line.
            reporter.Failure(failure.Message);
            return null;
        }

        if (resolution is null)
        {
            reporter.Failure($"'{reference}' was not found in any configured registry.");
            return null;
        }

        var artifact = resolution.Artifact;

        // Provenance is shown before anything is downloaded: the immutable revision, what it was
        // quantized from, and the licence, so the user can see what is about to run.
        reporter.Detail($"{artifact.Repository} @ {Short(artifact.Revision)} · {resolution.File.Path}");
        reporter.Detail($"{ConsoleReporter.Format(resolution.TotalSizeBytes)} · "
            + $"{artifact.License ?? "licence not declared"} · "
            + $"base {artifact.BaseModel ?? "none declared"}");

        if (resolution.IsSplit)
        {
            reporter.Detail($"split model · {resolution.Shards.Count} shards, all required");
        }

        if (CheckSpace(context, resolution) is { } shortfall)
        {
            reporter.Failure(shortfall);
            return null;
        }

        var layers = new List<(ModelLayerRole, ModelFile)>();
        foreach (var shard in resolution.Shards)
        {
            layers.Add((ModelLayerRole.Model, shard));
        }

        if (resolution.Projector is { } projector)
        {
            layers.Add((ModelLayerRole.Projector, projector));
        }

        var progress = new Progress<DownloadProgress>(reporter.Report);

        ModelManifest manifest;
        try
        {
            manifest = await context.Downloader
                .FetchModelAsync(
                    resolution.Source,
                    artifact,
                    layers,
                    reference.Tag ?? GgufFileName.ReadQuantization(resolution.File.Path),
                    progress,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            reporter.EndProgress();

            // The single most useful thing anybody discovered about ollama's downloads was that
            // stopping and restarting resumes — a comment with 116 reactions on #1736, found by
            // accident. Saying it outright costs one line.
            reporter.Warning("Cancelled. What was transferred is kept; run the same command to resume.");
            throw;
        }
        catch (Exception failure) when (failure is InvalidDataException
            or IOException
            or InvalidOperationException
            or HttpRequestException)
        {
            reporter.EndProgress();
            reporter.Failure(failure.Message);
            return null;
        }

        reporter.EndProgress();
        reporter.Detail("sha256 verified");

        // Presented under the loader's names before the manifest is written, so a manifest that
        // exists is always one whose model can actually be opened.
        try
        {
            var presentation = SplitModel.Materialize(context.Store.Layout, context.Store.Blobs, manifest);
            if (presentation.Contains(SplitModel.Presentation.Copied))
            {
                reporter.Warning(
                    "This filesystem has no hard links, so the shards were copied. They occupy the "
                    + "store twice; a store on NTFS does not.");
            }
        }
        catch (IOException failure)
        {
            reporter.Failure(failure.Message);
            return null;
        }

        await context.Store.WriteAsync(reference, manifest, cancellationToken).ConfigureAwait(false);

        return new AcquiredModel(
            manifest,
            SplitModel.GetLoadPath(context.Store.Layout, context.Store.Blobs, manifest),
            manifest.ProjectorLayer is { } stored2 ? context.Store.Blobs.GetPath(stored2.Digest) : null,
            WasAlreadyStored: false);
    }

    /// <summary>Writes a stored model's provenance.</summary>
    /// <param name="reporter">Where to write.</param>
    /// <param name="manifest">The stored model.</param>
    public static void Describe(ConsoleReporter reporter, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(reporter);
        ArgumentNullException.ThrowIfNull(manifest);

        reporter.Detail($"{manifest.Repository} @ {Short(manifest.Revision)} · "
            + $"{manifest.Quantization ?? "unknown"} · {ConsoleReporter.Format(manifest.TotalSizeBytes)} · "
            + $"{manifest.License ?? "licence not declared"}");

        if (manifest.IsSplit)
        {
            reporter.Detail($"split model · {manifest.ModelLayers.Count} shards");
        }
    }

    /// <summary>
    /// Whether every blob the manifest names is present.
    /// </summary>
    /// <remarks>
    /// Every shard, not just the first. A manifest whose later shards were removed describes a model
    /// that cannot load, and treating it as stored would report success and then fail at load time.
    /// </remarks>
    /// <param name="context">Store access.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns><see langword="true"/> when the model is complete.</returns>
    private static bool HasEveryLayer(CommandContext context, ModelManifest manifest) =>
        manifest.Layers.All(layer => context.Store.Blobs.Contains(layer.Digest));

    /// <summary>
    /// Checks there is room before anything is transferred.
    /// </summary>
    /// <remarks>
    /// ollama has no such check: on <c>ENOSPC</c> it returns immediately
    /// (<c>server/download.go</c>) and leaves a file it had already pre-allocated to the model's
    /// full size. Failing before the first byte, naming the drive and both numbers, is the whole
    /// difference between a wasted hour and a five-second answer.
    /// </remarks>
    /// <param name="context">Store access.</param>
    /// <param name="resolution">What is about to be fetched.</param>
    /// <returns>A message when there is not enough room, otherwise null.</returns>
    private static string? CheckSpace(CommandContext context, ModelResolution resolution)
    {
        // Only what is missing has to fit: a shard already in the store costs nothing to keep.
        var required = 0L;
        foreach (var shard in resolution.Shards)
        {
            if (shard.Sha256 is null || !context.Store.Blobs.Contains("sha256:" + shard.Sha256))
            {
                required += shard.SizeBytes;
            }
        }

        if (resolution.Projector is { } projector
            && (projector.Sha256 is null || !context.Store.Blobs.Contains("sha256:" + projector.Sha256)))
        {
            required += projector.SizeBytes;
        }

        try
        {
            var root = Path.GetPathRoot(Path.GetFullPath(context.Paths.Models.Path));
            if (string.IsNullOrEmpty(root))
            {
                return null;
            }

            var free = new DriveInfo(root).AvailableFreeSpace;
            return free >= required
                ? null
                : $"Needs {ConsoleReporter.Format(required)} free on {root} and there is "
                    + $"{ConsoleReporter.Format(free)}. Free some space, or move the store with: "
                    + "rin config set --models-dir <path>";
        }
        catch (Exception failure) when (failure is ArgumentException or IOException or UnauthorizedAccessException)
        {
            // A drive whose free space cannot be read is not a reason to refuse the download.
            return null;
        }
    }

    private static string Short(string revision) => revision.Length > 8 ? revision[..8] : revision;
}
