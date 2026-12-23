// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Core;

internal sealed record StoreGarbageCollectionReport(
    bool ScanComplete,
    IReadOnlyList<string> RemovedBlobs,
    IReadOnlyList<string> RemovedPresentations);

/// <summary>
/// The model store: mutable names in <c>manifests/</c> over immutable content in <c>blobs/</c>.
/// </summary>
/// <remarks>
/// Splitting the two is what lets two tags share a weights file without storing it twice, and what
/// lets a name be repointed without rewriting any content. Deleting a name therefore cannot delete
/// bytes another name still needs — see <see cref="RemoveAsync"/>.
/// </remarks>
public sealed class ModelStore
{
    /// <summary>Creates a store.</summary>
    /// <param name="layout">Where the store lives.</param>
    public ModelStore(ModelStoreLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        Layout = layout;
        Blobs = new BlobStore(layout);
    }

    /// <summary>Creates a store rooted at a path.</summary>
    /// <param name="rootPath">Root of the store.</param>
    public ModelStore(string rootPath)
        : this(new ModelStoreLayout(rootPath))
    {
    }

    /// <summary>The blob storage backing this store.</summary>
    public BlobStore Blobs { get; }

    /// <summary>The layout this store uses.</summary>
    public ModelStoreLayout Layout { get; }

    internal AcquisitionPinScope BeginAcquisition() => Blobs.BeginPinScope();

    /// <summary>
    /// Reads the manifest a name resolves to.
    /// </summary>
    /// <param name="reference">The model reference.</param>
    /// <param name="cancellationToken">Cancels the read.</param>
    /// <returns>The manifest, or null when the name is not stored.</returns>
    public async ValueTask<ModelManifest?> ReadAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        var path = GetManifestPath(reference);
        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            await using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            return await JsonSerializer
                .DeserializeAsync(file, ManifestJsonContext.Default.ModelManifest, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            // Another process may remove a name between discovery and opening its immutable snapshot.
            return null;
        }
    }

    /// <summary>
    /// Writes the manifest a name resolves to.
    /// </summary>
    /// <remarks>This metadata-only operation does not acquire model files. Use <see cref="CommitAsync"/> to publish verified model content.</remarks>
    /// <param name="reference">The model reference.</param>
    /// <param name="manifest">What the name resolves to.</param>
    /// <param name="cancellationToken">Cancels the write.</param>
    public async ValueTask WriteAsync(
        ModelReference reference,
        ModelManifest manifest,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(manifest);

        await using var lease = await StoreMutationLease.AcquireAsync(Layout.RootPath, cancellationToken).ConfigureAwait(false);
        var existing = await TryReadExistingForReplacementAsync(reference, cancellationToken).ConfigureAwait(false);
        await WriteManifestAsync(reference, manifest, cancellationToken).ConfigureAwait(false);
        if (existing is not null)
        {
            _ = await ReclaimCandidatesLockedAsync(existing, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>Publishes a verified model only while every blob, loader presentation and manifest are protected from concurrent garbage collection.</summary>
    /// <param name="reference">The stored name to publish.</param>
    /// <param name="manifest">Verified file identities and their provenance.</param>
    /// <param name="cancellationToken">Cancels waiting for the store or publishing the manifest.</param>
    /// <returns>Whether the loader presentation required file copies instead of hard links.</returns>
    /// <exception cref="FileNotFoundException">A required blob disappeared before commit; retry acquisition.</exception>
    public async ValueTask<bool> CommitAsync(ModelReference reference, ModelManifest manifest, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(manifest);
        await using var lease = await StoreMutationLease.AcquireAsync(Layout.RootPath, cancellationToken).ConfigureAwait(false);
        var existing = await ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (existing is not null && HasValidLayers(existing) && (existing.IsDraft || manifest.IsDraft))
        {
            var existingModelLayer = existing.Layers.FirstOrDefault(l => l.Role is ModelLayerRole.Model);
            if (existing.IsDraft != manifest.IsDraft
                || existingModelLayer is null
                || !string.Equals(existingModelLayer.Path, manifest.GetModelLayer().Path, StringComparison.Ordinal))
            {
                throw new ArgumentException("An existing draft tag must keep its exact file and draft-only kind. Choose a separate tag.", nameof(reference));
            }
        }

        foreach (var layer in manifest.Layers)
        {
            if (!Blobs.Contains(layer.Digest))
            {
                throw new FileNotFoundException($"Model content '{layer.Path}' was removed before publication. Retry the acquisition.");
            }
        }

        var copied = manifest.IsDirectory
            ? ModelDirectory.Materialize(Layout, Blobs, manifest).Contains(ModelDirectory.Presentation.Copied)
            : SplitModel.Materialize(Layout, Blobs, manifest).Contains(SplitModel.Presentation.Copied);
        await WriteManifestAsync(reference, manifest, cancellationToken).ConfigureAwait(false);
        if (existing is not null)
        {
            _ = await ReclaimCandidatesLockedAsync(existing, cancellationToken).ConfigureAwait(false);
        }

        return copied;
    }

    private async ValueTask<ModelManifest?> TryReadExistingForReplacementAsync(
        ModelReference reference,
        CancellationToken cancellationToken)
    {
        try
        {
            return await ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private async ValueTask WriteManifestAsync(ModelReference reference, ModelManifest manifest, CancellationToken cancellationToken)
    {
        var path = GetManifestPath(reference);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        Directory.CreateDirectory(Layout.ManifestStagingPath);

        // Stage outside manifests/ so temporary files can never collide with legitimate '.tmp' tags
        // or hide stored manifests from listing and reachability scans.
        var temporary = Path.Combine(Layout.ManifestStagingPath, Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            await using (var file = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                await JsonSerializer
                    .SerializeAsync(file, manifest, ManifestJsonContext.Default.ModelManifest, cancellationToken)
                    .ConfigureAwait(false);
            }

            File.Move(temporary, path, overwrite: true);
        }
        catch
        {
            if (File.Exists(temporary))
            {
                File.Delete(temporary);
            }

            throw;
        }
    }

    /// <summary>Lists the stored model names.</summary>
    /// <returns>References for every stored manifest.</returns>
    public IReadOnlyList<ModelReference> List()
    {
        if (!Directory.Exists(Layout.ManifestsPath))
        {
            return [];
        }

        var references = new List<ModelReference>();
        foreach (var path in Directory.EnumerateFiles(Layout.ManifestsPath, "*", SearchOption.AllDirectories))
        {
            var relative = Path.GetRelativePath(Layout.ManifestsPath, path)
                .Replace(Path.DirectorySeparatorChar, '/');

            if (TryParseManifestPath(relative, out var reference))
            {
                references.Add(reference);
            }
        }

        return references;
    }

    /// <summary>
    /// Removes a name, and any blobs no remaining name still references.
    /// </summary>
    /// <param name="reference">The model reference.</param>
    /// <param name="cancellationToken">Cancels the operation.</param>
    /// <returns>The digests of blobs that were deleted.</returns>
    /// <remarks>
    /// Reachability is recomputed from the surviving manifests and active acquisition pins rather
    /// than tracked with reference counts. If the manifest scan is incomplete, sweeping aborts
    /// fail-closed so no live data can ever be deleted.
    /// </remarks>
    public async ValueTask<IReadOnlyList<string>> RemoveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (!Directory.Exists(Layout.RootPath))
        {
            return [];
        }

        await using var lease = await StoreMutationLease.AcquireAsync(Layout.RootPath, cancellationToken).ConfigureAwait(false);
        var manifest = await ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            return [];
        }

        var path = GetManifestPath(reference);
        File.Delete(path);
        PruneEmptyDirectories(Path.GetDirectoryName(path)!);

        return await ReclaimCandidatesLockedAsync(manifest, cancellationToken).ConfigureAwait(false);
    }

    internal async ValueTask<StoreGarbageCollectionReport> CollectGarbageAsync(
        CancellationToken cancellationToken = default)
    {
        if (!Directory.Exists(Layout.RootPath))
        {
            return new StoreGarbageCollectionReport(true, [], []);
        }

        await using var lease = await StoreMutationLease.AcquireAsync(Layout.RootPath, cancellationToken).ConfigureAwait(false);
        var scan = await ScanReachabilityLockedAsync(cancellationToken).ConfigureAwait(false);
        if (!scan.ScanComplete)
        {
            return new StoreGarbageCollectionReport(false, [], []);
        }

        var removedBlobs = new List<string>();
        foreach (var digest in Blobs.List())
        {
            if (!ArtifactIdentity.TryCanonicalizeDigest(digest, out var canonical))
            {
                continue;
            }

            if (!scan.ReachableDigests.Contains(canonical) && Blobs.Remove(digest))
            {
                removedBlobs.Add(digest);
            }
        }

        var livePresentations = CollectLivePresentationDirectories(scan.Remaining);
        var removedPresentations = new List<string>();
        SweepUnreferencedDirectories(Layout.SplitPath, livePresentations, removedPresentations);
        SweepUnreferencedDirectories(Layout.OnnxPath, livePresentations, removedPresentations);
        SweepUnreferencedDirectories(Layout.DirectoryModelsPath, livePresentations, removedPresentations);
        SweepOrphanedStagingManifests();

        return new StoreGarbageCollectionReport(true, removedBlobs, removedPresentations);
    }

    private async ValueTask<IReadOnlyList<string>> ReclaimCandidatesLockedAsync(
        ModelManifest candidate,
        CancellationToken cancellationToken)
    {
        if (!HasValidLayers(candidate))
        {
            return [];
        }

        var scan = await ScanReachabilityLockedAsync(cancellationToken).ConfigureAwait(false);
        if (!scan.ScanComplete)
        {
            return [];
        }

        var removed = new List<string>();
        foreach (var layer in candidate.Layers)
        {
            if (!ArtifactIdentity.TryCanonicalizeDigest(layer.Digest, out var canonical))
            {
                continue;
            }

            if (!scan.ReachableDigests.Contains(canonical) && Blobs.Remove(layer.Digest))
            {
                removed.Add(layer.Digest);
            }
        }

        if (candidate.IsSplit)
        {
            SplitModel.Remove(Layout, candidate, scan.Remaining);
        }

        if (candidate.IsDirectory)
        {
            ModelDirectory.Remove(Layout, candidate, scan.Remaining);
        }

        return removed;
    }

    private static bool HasValidLayers(ModelManifest manifest)
    {
        if (manifest.Layers is null)
        {
            return false;
        }

        foreach (var layer in manifest.Layers)
        {
            if (layer is null
                || string.IsNullOrWhiteSpace(layer.Path)
                || !ArtifactIdentity.TryCanonicalizeDigest(layer.Digest, out _))
            {
                return false;
            }
        }

        return true;
    }

    private async ValueTask<ReachabilityScan> ScanReachabilityLockedAsync(CancellationToken cancellationToken)
    {
        var reachable = new HashSet<string>(StringComparer.Ordinal);
        var remaining = new List<ModelManifest>();

        if (Directory.Exists(Layout.ManifestsPath))
        {
            try
            {
                foreach (var manifestPath in Directory.EnumerateFiles(
                    Layout.ManifestsPath,
                    "*",
                    SearchOption.AllDirectories))
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    var relative = Path.GetRelativePath(Layout.ManifestsPath, manifestPath)
                        .Replace(Path.DirectorySeparatorChar, '/');
                    if (!TryParseManifestPath(relative, out _))
                    {
                        return ReachabilityScan.Incomplete;
                    }

                    ModelManifest? otherManifest;
                    try
                    {
                        await using var file = new FileStream(
                            manifestPath,
                            FileMode.Open,
                            FileAccess.Read,
                            FileShare.Read | FileShare.Delete);
                        otherManifest = await JsonSerializer
                            .DeserializeAsync(file, ManifestJsonContext.Default.ModelManifest, cancellationToken)
                            .ConfigureAwait(false);
                    }
                    catch (Exception error) when (error is JsonException or IOException or UnauthorizedAccessException)
                    {
                        return ReachabilityScan.Incomplete;
                    }

                    if (otherManifest is null || !HasValidLayers(otherManifest))
                    {
                        return ReachabilityScan.Incomplete;
                    }

                    foreach (var layer in otherManifest.Layers)
                    {
                        _ = ArtifactIdentity.TryCanonicalizeDigest(layer.Digest, out var canonical);
                        reachable.Add(canonical);
                    }

                    remaining.Add(otherManifest);
                }
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                return ReachabilityScan.Incomplete;
            }
        }

        var pinned = BlobPinRegistry.CollectActivePinnedDigests(Layout, out var pinsComplete);
        if (!pinsComplete)
        {
            return ReachabilityScan.Incomplete;
        }

        reachable.UnionWith(pinned);
        return new ReachabilityScan(true, reachable, remaining);
    }

    private HashSet<string> CollectLivePresentationDirectories(IReadOnlyList<ModelManifest> manifests)
    {
        var live = new HashSet<string>(
            OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

        foreach (var manifest in manifests)
        {
            if (manifest.IsDirectory)
            {
                live.Add(Path.GetFullPath(ModelDirectory.GetDirectory(Layout, manifest)));
                live.Add(Path.GetFullPath(ModelDirectory.GetLegacyDirectory(Layout, manifest)));
            }
            else if (manifest.IsSplit)
            {
                live.Add(Path.GetFullPath(SplitModel.GetDirectory(Layout, manifest)));
                if (ArtifactIdentity.GetLegacySplitDirectory(Layout, manifest) is { } legacy)
                {
                    live.Add(Path.GetFullPath(legacy));
                }
            }
        }

        return live;
    }

    private static void SweepUnreferencedDirectories(
        string root,
        HashSet<string> livePresentations,
        List<string> removedPresentations)
    {
        if (!Directory.Exists(root))
        {
            return;
        }

        foreach (var directory in Directory.EnumerateDirectories(root))
        {
            var full = Path.GetFullPath(directory);
            if (!livePresentations.Contains(full))
            {
                ArtifactMaterializer.DeletePresentation(full);
                removedPresentations.Add(full);
            }
        }

        ArtifactMaterializer.SweepOrphanedStamps(root, livePresentations);
    }

    private void SweepOrphanedStagingManifests()
    {
        if (!Directory.Exists(Layout.ManifestStagingPath))
        {
            return;
        }

        foreach (var file in Directory.EnumerateFiles(Layout.ManifestStagingPath, "*.tmp"))
        {
            _ = TryDeleteOrphanFile(file);
        }
    }

    private static bool TryDeleteOrphanFile(string path)
    {
        try
        {
            File.Delete(path);
            return true;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private readonly record struct ReachabilityScan(
        bool ScanComplete,
        HashSet<string> ReachableDigests,
        List<ModelManifest> Remaining)
    {
        public static ReachabilityScan Incomplete => new(false, [], []);
    }

    /// <summary>
    /// Resolves the manifest path for a reference.
    /// </summary>
    /// <param name="reference">The model reference.</param>
    /// <returns>The absolute manifest path.</returns>
    /// <remarks>
    /// The source is part of the path so the same repository name from two registries stays
    /// distinguishable. Content is still shared, because blobs are addressed by digest.
    /// </remarks>
    public string GetManifestPath(ModelReference reference)
    {
        ArgumentNullException.ThrowIfNull(reference);

        var source = reference.Source switch
        {
            ModelSourceId.HuggingFace => "hf",
            ModelSourceId.ModelScope => "ms",
            _ => "local",
        };

        var segments = reference.Name.Split('/');
        var owner = segments.Length == 2 ? Sanitize(segments[0]) : "_";
        var name = Sanitize(segments[^1]);
        var tag = Sanitize(reference.Tag ?? "latest");

        return Path.Combine(Layout.ManifestsPath, source, owner, name, tag);
    }

    private static bool TryParseManifestPath(string relative, out ModelReference reference)
    {
        reference = null!;

        var parts = relative.Split('/');
        if (parts.Length != 4)
        {
            return false;
        }

        var prefix = parts[0] switch
        {
            "hf" => "hf:",
            "ms" => "ms:",
            _ => string.Empty,
        };

        var name = parts[1] == "_" ? parts[2] : $"{parts[1]}/{parts[2]}";
        return ModelReference.TryParse($"{prefix}{name}:{parts[3]}", out reference!);
    }

    /// <summary>
    /// Makes a path segment safe.
    /// </summary>
    /// <remarks>
    /// Repository names and tags come from a remote registry, so they are attacker-influenced input
    /// on a path-building code path. Rejecting separators and traversal here keeps a hostile name
    /// from escaping the store root.
    /// </remarks>
    private static string Sanitize(string segment)
    {
        if (segment is "." or ".." || segment.Length == 0)
        {
            throw new ArgumentException($"Invalid path segment '{segment}'.", nameof(segment));
        }

        foreach (var c in segment)
        {
            if (c is '/' or '\\' or ':' || Path.GetInvalidFileNameChars().Contains(c))
            {
                throw new ArgumentException($"Invalid character '{c}' in path segment '{segment}'.", nameof(segment));
            }
        }

        return segment;
    }

    private void PruneEmptyDirectories(string directory)
    {
        var current = directory;
        while (current.StartsWith(Layout.ManifestsPath, StringComparison.OrdinalIgnoreCase)
               && !string.Equals(current, Layout.ManifestsPath, StringComparison.OrdinalIgnoreCase)
               && Directory.Exists(current)
               && !Directory.EnumerateFileSystemEntries(current).Any())
        {
            Directory.Delete(current);
            current = Path.GetDirectoryName(current)!;
        }
    }
}
