// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Core;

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
        await WriteManifestAsync(reference, manifest, cancellationToken).ConfigureAwait(false);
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
        if (existing is not null && (existing.IsDraft || manifest.IsDraft)
            && (existing.IsDraft != manifest.IsDraft
                || !string.Equals(existing.GetModelLayer().Path, manifest.GetModelLayer().Path, StringComparison.Ordinal)))
        {
            throw new ArgumentException("An existing draft tag must keep its exact file and draft-only kind. Choose a separate tag.", nameof(reference));
        }
        foreach (var layer in manifest.Layers)
        {
            if (!Blobs.Contains(layer.Digest))
                throw new FileNotFoundException($"Model content '{layer.Path}' was removed before publication. Retry the acquisition.");
        }

        var copied = manifest.IsDirectory
            ? ModelDirectory.Materialize(Layout, Blobs, manifest).Contains(ModelDirectory.Presentation.Copied)
            : SplitModel.Materialize(Layout, Blobs, manifest).Contains(SplitModel.Presentation.Copied);
        await WriteManifestAsync(reference, manifest, cancellationToken).ConfigureAwait(false);
        return copied;
    }

    private async ValueTask WriteManifestAsync(ModelReference reference, ModelManifest manifest, CancellationToken cancellationToken)
    {
        var path = GetManifestPath(reference);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);

        // Written to a temporary file and renamed so a crash mid-write cannot leave a truncated
        // manifest that would read as a valid but wrong model.
        var temporary = path + ".tmp";
        await using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            await JsonSerializer
                .SerializeAsync(file, manifest, ManifestJsonContext.Default.ModelManifest, cancellationToken)
                .ConfigureAwait(false);
        }

        File.Move(temporary, path, overwrite: true);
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
            if (path.EndsWith(".tmp", StringComparison.Ordinal))
            {
                continue;
            }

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
    /// Reachability is recomputed from the surviving manifests rather than tracked with reference
    /// counts, because a count that drifts silently deletes data that is still in use.
    /// </remarks>
    public async ValueTask<IReadOnlyList<string>> RemoveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (!Directory.Exists(Layout.RootPath)) return [];
        await using var lease = await StoreMutationLease.AcquireAsync(Layout.RootPath, cancellationToken).ConfigureAwait(false);
        var manifest = await ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            return [];
        }

        var path = GetManifestPath(reference);
        File.Delete(path);
        PruneEmptyDirectories(Path.GetDirectoryName(path)!);

        var stillReachable = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var remaining = new List<ModelManifest>();
        foreach (var other in List())
        {
            var otherManifest = await ReadAsync(other, cancellationToken).ConfigureAwait(false);
            if (otherManifest is null)
            {
                continue;
            }

            remaining.Add(otherManifest);
            foreach (var layer in otherManifest.Layers)
            {
                stillReachable.Add(layer.Digest);
            }
        }

        var removed = new List<string>();
        foreach (var layer in manifest.Layers)
        {
            if (!stillReachable.Contains(layer.Digest) && Blobs.Remove(layer.Digest))
            {
                removed.Add(layer.Digest);
            }
        }

        // The presented directory is removed only once nothing points at the weights any more.
        // Another name for the same shards shares it, so removing it eagerly would break a model
        // this command was not asked to touch.
        if (manifest.IsSplit && !remaining.Any(other => other.IsSplit
            && string.Equals(SplitModel.GetDirectory(Layout, other), SplitModel.GetDirectory(Layout, manifest), StringComparison.OrdinalIgnoreCase)))
        {
            SplitModel.Remove(Layout, manifest);
        }

        // A model directory is shared by identity — the set of files, not one
        // digest — so its removal is decided against every surviving manifest rather than a single
        // reachability check.
        if (manifest.IsDirectory)
        {
            ModelDirectory.Remove(Layout, manifest, remaining);
        }

        return removed;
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
