// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Core;

/// <summary>
/// Presents a directory-shaped model under the exact relative paths its backend expects.
/// </summary>
/// <remarks>
/// <para>
/// This is the directory counterpart to <see cref="SplitModel"/>, and it deliberately does not
/// reuse it. A split GGUF is a flat set of shards named by position; ONNX Runtime GenAI and
/// audio.cpp models are trees whose configuration, tokenizer and weights are addressed by their
/// relative paths inside the directory the backend is handed.
/// </para>
/// <para>
/// <b>Hard links, not copies.</b> The weights are large, so a copy would double them to solve a
/// naming problem. A hard link is a second directory entry for the same blob, on the same volume by
/// construction, and it costs nothing. Where the filesystem refuses (FAT, exFAT) it falls back to
/// copying and says so — the same rule the split-model presentation follows.
/// </para>
/// <para>
/// <b>Materializing is a write, so it happens when a model is pulled, never when one is loaded.</b>
/// A Windows service runs as <c>LocalService</c> with read-only access to the model store by design
/// (ADR 0009), so a loader that had to create these would fail in exactly the deployment that
/// matters most.
/// </para>
/// <para>
/// <b>Identity is the set of files, not the first one.</b> The presented directory is named after a
/// digest of the sorted set of (relative path, local SHA-256) pairs, so two names for the identical
/// set of files share one directory, and a variant that shares no files with another gets its own.
/// Naming it after the config alone would collide two variants that happen to carry an identical
/// <c>genai_config.json</c> but different weights.
/// </para>
/// </remarks>
public static partial class ModelDirectory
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

    /// <summary>
    /// Computes the presentation identity of a directory model: a digest over the sorted set of its
    /// files' relative paths and local content digests.
    /// </summary>
    /// <param name="manifest">The stored model.</param>
    /// <returns>The identity, as lowercase hex.</returns>
    public static string ComputeIdentity(ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        var lines = manifest.Layers
            .Select(layer => RelativePath(manifest.PresentationRoot, layer.Path) + "\0" + layer.Digest)
            .OrderBy(line => line, StringComparer.Ordinal);

        var joined = string.Join('\n', lines);
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(joined)));
    }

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
        ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        if (!manifest.IsDirectory)
        {
            throw new ArgumentException("The manifest is not a directory-shaped model.", nameof(manifest));
        }

        var directory = GetDirectory(layout, manifest);
        Directory.CreateDirectory(directory);

        var results = new List<Presentation>(manifest.Layers.Count);

        foreach (var layer in manifest.Layers)
        {
            var relative = RelativePath(manifest.PresentationRoot, layer.Path);
            var target = ResolveTarget(directory, relative);
            var blob = blobs.GetPath(layer.Digest);

            Directory.CreateDirectory(Path.GetDirectoryName(target)!);

            if (File.Exists(target))
            {
                // A length check is enough: the blob it was made from is content-verified, and
                // re-hashing every file on every pull to restate that would cost more than the
                // download did.
                if (new FileInfo(target).Length == layer.SizeBytes)
                {
                    results.Add(Presentation.AlreadyPresent);
                    continue;
                }

                File.Delete(target);
            }

            results.Add(Present(blob, target));
        }

        return results;
    }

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

        var identity = ComputeIdentity(manifest);

        // Another name for the identical set of files shares this directory, so removing it while
        // any survivor still presents the same files would break a model this command was not asked
        // to touch. Reachability is recomputed rather than reference-counted, exactly as the blob
        // store does it.
        foreach (var other in remaining)
        {
            if (other.IsDirectory && string.Equals(ComputeIdentity(other), identity, StringComparison.Ordinal))
            {
                return;
            }
        }

        var root = manifest.IsOnnxDirectory ? layout.OnnxPath : layout.DirectoryModelsPath;
        var directory = Path.Combine(root, identity);
        if (Directory.Exists(directory))
        {
            Directory.Delete(directory, recursive: true);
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

    /// <summary>
    /// Resolves a validated on-disk target under the presented directory.
    /// </summary>
    /// <remarks>
    /// A relative path comes from a remote registry, so it is attacker-influenced input on a
    /// path-building code path. Rooted paths, drive letters, empty segments and <c>..</c> traversal
    /// are all rejected before anything touches disk, and the resolved full path is confirmed to
    /// stay inside the presented directory.
    /// </remarks>
    internal static string ResolveTarget(string directory, string relative)
    {
        if (string.IsNullOrWhiteSpace(relative)
            || Path.IsPathRooted(relative)
            || relative.Contains(':', StringComparison.Ordinal))
        {
            throw new ArgumentException($"Unsafe model file path '{relative}'.", nameof(relative));
        }

        foreach (var segment in relative.Split('/', '\\'))
        {
            if (segment.Length == 0 || segment is "." or "..")
            {
                throw new ArgumentException($"Unsafe model file path '{relative}'.", nameof(relative));
            }

            foreach (var c in segment)
            {
                if (Path.GetInvalidFileNameChars().Contains(c))
                {
                    throw new ArgumentException($"Unsafe character in model file path '{relative}'.", nameof(relative));
                }
            }
        }

        var root = Path.GetFullPath(directory);
        var target = Path.GetFullPath(Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar)));

        if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.Ordinal))
        {
            throw new ArgumentException($"Model file path '{relative}' escapes the model directory.", nameof(relative));
        }

        return target;
    }

    private static Presentation Present(string blob, string target)
    {
        if (OperatingSystem.IsWindows() && CreateHardLinkW(target, blob, nint.Zero))
        {
            return Presentation.Linked;
        }

        try
        {
            // .NET exposes symbolic links but not hard links, and a symbolic link needs elevation or
            // Developer Mode on Windows — which would make this fail for exactly the ordinary user it
            // is meant to serve.
            File.Copy(blob, target, overwrite: true);
            return Presentation.Copied;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new IOException(
                $"Could not present '{Path.GetFileName(target)}' in the model directory: {error.Message}",
                error);
        }
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateHardLinkW", SetLastError = true,
        StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateHardLinkW(string fileName, string existingFileName, nint securityAttributes);
}
