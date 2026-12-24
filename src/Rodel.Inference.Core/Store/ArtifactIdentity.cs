// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Core;

/// <summary>
/// Canonical composite identity computation shared across manifests, presentations, locator, and
/// caller-owned local files.
/// </summary>
internal static class ArtifactIdentity
{
    internal static bool TryCanonicalizeDigest(string? digest, out string canonical)
    {
        canonical = string.Empty;
        if (string.IsNullOrWhiteSpace(digest))
        {
            return false;
        }

        var trimmed = digest.Trim();
        if (!ModelStoreLayout.TryNormalizeDigest(trimmed, out var normalized))
        {
            return false;
        }

        canonical = string.Concat("sha256:", normalized.AsSpan(7)).ToLowerInvariant();
        return true;
    }

    internal static string NormalizeDigest(string digest)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(digest);
        return TryCanonicalizeDigest(digest, out var canonical)
            ? canonical
            : digest.Trim().ToLowerInvariant();
    }

    internal static string ComputeGgufDigest(
        IReadOnlyList<string> orderedShardDigests,
        string? projectorDigest)
    {
        ArgumentNullException.ThrowIfNull(orderedShardDigests);
        if (orderedShardDigests.Count == 0)
        {
            throw new InvalidOperationException("A GGUF model must have at least one weights shard.");
        }

        if (orderedShardDigests.Count == 1 && string.IsNullOrEmpty(projectorDigest))
        {
            return NormalizeDigest(orderedShardDigests[0]);
        }

        var builder = new StringBuilder(128 * orderedShardDigests.Count);
        builder.Append("v1\nformat:").Append(nameof(ModelArtifactFormat.Gguf)).Append('\n');
        for (var i = 0; i < orderedShardDigests.Count; i++)
        {
            builder.Append("shard:").Append(i).Append(':').Append(NormalizeDigest(orderedShardDigests[i])).Append('\n');
        }

        if (!string.IsNullOrEmpty(projectorDigest))
        {
            builder.Append("projector:").Append(NormalizeDigest(projectorDigest)).Append('\n');
        }

        return "sha256:" + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(builder.ToString())));
    }

    internal static string ComputeDirectoryIdentity(ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        var root = NormalizeRoot(manifest.PresentationRoot);
        var entries = manifest.Layers
            .Select(layer => (
                Role: layer.Role.ToString(),
                Relative: ModelDirectory.RelativePath(manifest.PresentationRoot, layer.Path),
                Digest: NormalizeDigest(layer.Digest)))
            .OrderBy(entry => entry.Relative, StringComparer.Ordinal)
            .ThenBy(entry => entry.Role, StringComparer.Ordinal)
            .ThenBy(entry => entry.Digest, StringComparer.Ordinal);

        var builder = new StringBuilder();
        builder.Append("v1\nformat:").Append(manifest.Format).Append('\n');
        builder.Append("family:").Append(manifest.RuntimeFamily ?? string.Empty).Append('\n');
        builder.Append("root:").Append(root).Append('\n');

        foreach (var entry in entries)
        {
            builder.Append("layer:")
                .Append(entry.Role).Append('\0')
                .Append(entry.Relative).Append('\0')
                .Append(entry.Digest).Append('\n');
        }

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(builder.ToString())));
    }

    internal static string ComputeLegacyDirectoryIdentity(ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        var lines = manifest.Layers
            .Select(layer => ModelDirectory.RelativePath(manifest.PresentationRoot, layer.Path) + "\0" + layer.Digest)
            .OrderBy(line => line, StringComparer.Ordinal);

        var joined = string.Join('\n', lines);
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(joined)));
    }

    internal static string ComputeSplitPresentationIdentity(ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        var shards = manifest.ModelLayers;
        if (shards.Count == 0)
        {
            _ = manifest.GetModelLayer();
        }

        if (!ModelStoreLayout.TryNormalizeDigest(shards[0].Digest, out _))
        {
            throw new ArgumentException("The manifest's model layer has no well-formed digest.", nameof(manifest));
        }

        var builder = new StringBuilder(128 * shards.Count);
        builder.Append("v1\nformat:").Append(manifest.Format).Append('\n');
        for (var i = 0; i < shards.Count; i++)
        {
            var shard = shards[i];
            builder.Append("shard:")
                .Append(i).Append(':')
                .Append(Path.GetFileName(shard.Path)).Append('\0')
                .Append(NormalizeDigest(shard.Digest)).Append('\n');
        }

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(builder.ToString())));
    }

    internal static string? GetLegacySplitDirectory(ModelStoreLayout layout, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);

        var shards = manifest.ModelLayers;
        if (shards.Count == 0 || !ModelStoreLayout.TryNormalizeDigest(shards[0].Digest, out var normalized))
        {
            return null;
        }

        return Path.Combine(
            layout.SplitPath,
            manifest.IsDraft ? ComputeLegacyDirectoryIdentity(manifest) : normalized);
    }

    internal static string ComputeManifestDigest(ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        if (manifest.IsDirectory)
        {
            return "sha256:" + ComputeDirectoryIdentity(manifest);
        }

        var shards = manifest.ModelLayers;
        if (shards.Count == 0)
        {
            _ = manifest.GetModelLayer();
        }

        return ComputeGgufDigest(
            [.. shards.Select(layer => layer.Digest)],
            manifest.ProjectorLayer?.Digest);
    }

    internal static string CanonicalizeStoredName(ModelReference reference)
    {
        ArgumentNullException.ThrowIfNull(reference);
        return reference.Tag is null ? $"{reference}:latest" : reference.ToString();
    }

    internal static string CanonicalizeModelName(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        var trimmed = name.Trim();
        return ModelReference.TryParse(trimmed, out var reference)
            ? CanonicalizeStoredName(reference)
            : trimmed;
    }

    internal static bool ModelNamesMatch(string left, string right)
    {
        if (string.IsNullOrWhiteSpace(left) || string.IsNullOrWhiteSpace(right))
        {
            return false;
        }

        return string.Equals(
            CanonicalizeModelName(left),
            CanonicalizeModelName(right),
            StringComparison.OrdinalIgnoreCase);
    }

    private static string NormalizeRoot(string? root) =>
        string.IsNullOrEmpty(root) ? string.Empty : root.Replace('\\', '/').Trim('/');
}
