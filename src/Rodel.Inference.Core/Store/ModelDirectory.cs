// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Presents a directory-shaped model under the exact relative paths its backend expects.
/// </summary>
/// <remarks>
/// <para>
/// This is the directory counterpart to <see cref="SplitModel"/>. A split GGUF is a flat set of
/// shards named by position; ONNX Runtime GenAI and audio.cpp models are trees whose configuration,
/// tokenizer and weights are addressed by their relative paths inside the directory the backend is
/// handed.
/// </para>
/// <para>
/// <b>Hard links, not copies.</b> The weights are large, so a copy would double them to solve a
/// naming problem. A hard link is a second directory entry for the same blob, on the same volume by
/// construction, and it costs nothing. Where the filesystem refuses (FAT, exFAT) it falls back to
/// copying and says so — the same rule the split-model presentation follows.
/// </para>
/// <para>
/// <b>Identity covers the complete package.</b> The presented directory is named after a digest of
/// the format, directory metadata, and sorted (role, relative path, local SHA-256) entries, so two
/// names for the identical package share one directory while distinct variants never collide.
/// </para>
/// </remarks>
public static class ModelDirectory
{
    /// <summary>How a file came to be present under its expected name.</summary>
    public enum Presentation
    {
        /// <summary>It was already there.</summary>
        AlreadyPresent,

        /// <summary>A second directory entry was created for the blob, costing no space.</summary>
        Linked,

        /// <summary>The filesystem does not support links, so the bytes were copied.</summary>
        Copied,
    }

    /// <summary>
    /// Returns the directory a loader should be given for a stored directory-shaped model.
    /// </summary>
    /// <param name="layout">The store's layout.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns>The presented directory path.</returns>
    /// <exception cref="ArgumentException">The manifest is not directory-shaped.</exception>
    public static string GetDirectory(ModelStoreLayout layout, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);

        if (!manifest.IsDirectory)
        {
            throw new ArgumentException("The manifest is not a directory-shaped model.", nameof(manifest));
        }

        var root = manifest.IsOnnxDirectory ? layout.OnnxPath : layout.DirectoryModelsPath;
        return Path.Combine(root, ComputeIdentity(manifest));
    }

    internal static string GetLegacyDirectory(ModelStoreLayout layout, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);

        var root = manifest.IsOnnxDirectory ? layout.OnnxPath : layout.DirectoryModelsPath;
        return Path.Combine(root, ArtifactIdentity.ComputeLegacyDirectoryIdentity(manifest));
    }

    /// <summary>
    /// Computes the presentation identity of a directory model: a digest over its format, directory
    /// metadata, and the sorted set of its files' relative paths and local content digests.
    /// </summary>
    /// <param name="manifest">The stored model.</param>
    /// <returns>The identity, as lowercase hex.</returns>
    public static string ComputeIdentity(ModelManifest manifest) =>
        ArtifactIdentity.ComputeDirectoryIdentity(manifest);

    /// <summary>
    /// Presents every file of a directory model under its relative path.
    /// </summary>
    /// <remarks>Idempotent, and safe to call twice.</remarks>
    /// <param name="layout">The store's layout.</param>
    /// <param name="blobs">The blob store.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns>How each file was presented.</returns>
    /// <exception cref="ArgumentException">The manifest is not directory-shaped, or a path is unsafe.</exception>
    /// <exception cref="IOException">A file could be neither linked nor copied.</exception>
    public static IReadOnlyList<Presentation> Materialize(
        ModelStoreLayout layout,
        BlobStore blobs,
        ModelManifest manifest) =>
        [.. ArtifactMaterializer.MaterializeDirectory(layout, blobs, manifest).Select(Map)];

    /// <summary>
    /// Removes a model's presented directory when no remaining manifest shares its identity.
    /// </summary>
    /// <param name="layout">The store's layout.</param>
    /// <param name="manifest">The model being removed.</param>
    /// <param name="remaining">The manifests that survive the removal.</param>
    public static void Remove(
        ModelStoreLayout layout,
        ModelManifest manifest,
        IReadOnlyList<ModelManifest> remaining)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(remaining);

        if (!manifest.IsDirectory)
        {
            return;
        }

        var canonical = GetDirectory(layout, manifest);
        if (!remaining.Any(other => other.IsDirectory
            && string.Equals(GetDirectory(layout, other), canonical, StringComparison.OrdinalIgnoreCase))
            && Directory.Exists(canonical))
        {
            Directory.Delete(canonical, recursive: true);
        }

        var legacy = GetLegacyDirectory(layout, manifest);
        if (!string.Equals(legacy, canonical, StringComparison.OrdinalIgnoreCase)
            && !remaining.Any(other => other.IsDirectory
                && string.Equals(GetLegacyDirectory(layout, other), legacy, StringComparison.OrdinalIgnoreCase))
            && Directory.Exists(legacy))
        {
            Directory.Delete(legacy, recursive: true);
        }
    }

    /// <summary>
    /// The path of a file inside the variant root, as published relative to that root.
    /// </summary>
    /// <param name="directoryRoot">The repository-relative model root, or null/empty for the repo root.</param>
    /// <param name="layerPath">The repository path of the file.</param>
    /// <returns>The path relative to the presented directory, with forward slashes.</returns>
    internal static string RelativePath(string? directoryRoot, string layerPath)
    {
        var normalized = layerPath.Replace('\\', '/');

        if (string.IsNullOrEmpty(directoryRoot))
        {
            return normalized;
        }

        var prefix = directoryRoot.Replace('\\', '/').TrimEnd('/') + "/";
        return normalized.StartsWith(prefix, StringComparison.Ordinal)
            ? normalized[prefix.Length..]
            : normalized;
    }

    internal static string ResolveTarget(string directory, string relative) =>
        ArtifactMaterializer.ResolveTarget(directory, relative);

    private static Presentation Map(MaterializedPresentation kind) => (Presentation)(int)kind;
}
