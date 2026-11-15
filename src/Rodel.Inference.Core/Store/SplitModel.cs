// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Core;

/// <summary>
/// Presents a split model under the file names its loader insists on.
/// </summary>
/// <remarks>
/// <para>
/// A content-addressed store names a file after its content, and llama.cpp names shards after their
/// position. Both are right and they cannot both be the name on disk, so the store keeps the blobs
/// and this presents a second name for them.
/// </para>
/// <para>
/// <b>The loader's rule is exact.</b> <c>llama_model_loader</c> reads <c>split.count</c> from the
/// first shard's header and, when it is greater than one, calls <c>llama_split_prefix</c> to strip
/// <c>-%05d-of-%05d.gguf</c> from the path it was given (<c>src/llama.cpp:552</c>). A path that does
/// not end in exactly that fails with "invalid split file name", and every sibling is then rebuilt
/// as <c>&lt;prefix&gt;-%05d-of-%05d.gguf</c> and must exist beside it
/// (<c>src/llama-model-loader.cpp:82</c>). Handing it <c>blobs/sha256-…</c> cannot work.
/// </para>
/// <para>
/// <b>Hard links, not copies.</b> A split model is split because it is large — copying would double
/// tens of gigabytes to solve a naming problem. A hard link is a second directory entry for the same
/// data: it costs nothing, and the file it names is a real file, so memory mapping behaves
/// identically. Blobs and this directory are both inside the model store, so they are on one volume
/// by construction. Where the filesystem refuses (FAT and exFAT have no hard links), it falls back
/// to copying and says so rather than failing.
/// </para>
/// <para>
/// <b>Materializing is a write, so it happens when a model is pulled, never when one is loaded.</b>
/// A Windows service runs as <c>LocalService</c> with read-only access to the model store by design
/// (ADR 0009), so a loader that had to create these would fail in exactly the deployment that
/// matters most.
/// </para>
/// </remarks>
public static partial class SplitModel
{
    /// <summary>
    /// Returns the path a loader should be given for a stored model.
    /// </summary>
    /// <param name="layout">The store's layout.</param>
    /// <param name="blobs">The blob store.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns>
    /// The blob itself for a single-file model, or the first shard's presented name for a split one.
    /// </returns>
    public static string GetLoadPath(ModelStoreLayout layout, BlobStore blobs, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        var layers = manifest.ModelLayers;
        return layers.Count > 1
            ? Path.Combine(GetDirectory(layout, manifest), Path.GetFileName(layers[0].Path))
            : blobs.GetPath(manifest.GetModelLayer().Digest);
    }

    /// <summary>
    /// The directory a split model is presented in.
    /// </summary>
    /// <remarks>
    /// Named after the first shard's digest, so two names for the same weights share one directory
    /// and re-pulling under a second name creates no second copy.
    /// </remarks>
    /// <param name="layout">The store's layout.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns>The directory path.</returns>
    public static string GetDirectory(ModelStoreLayout layout, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);

        if (!ModelStoreLayout.TryNormalizeDigest(manifest.GetModelLayer().Digest, out var normalized))
        {
            throw new ArgumentException("The manifest's model layer has no well-formed digest.", nameof(manifest));
        }

        return Path.Combine(layout.SplitPath, manifest.IsDraft ? ModelDirectory.ComputeIdentity(manifest) : normalized);
    }

    /// <summary>How a shard came to be present under its expected name.</summary>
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
    /// Presents every shard of a model under the name its loader expects.
    /// </summary>
    /// <remarks>
    /// Idempotent, and safe to call for a single-file model, where it does nothing.
    /// </remarks>
    /// <param name="layout">The store's layout.</param>
    /// <param name="blobs">The blob store.</param>
    /// <param name="manifest">The stored model.</param>
    /// <returns>How each shard was presented, or an empty list for a single-file model.</returns>
    /// <exception cref="IOException">A shard could be neither linked nor copied.</exception>
    public static IReadOnlyList<Presentation> Materialize(
        ModelStoreLayout layout,
        BlobStore blobs,
        ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        var layers = manifest.ModelLayers;
        if (layers.Count <= 1)
        {
            return [];
        }

        var directory = GetDirectory(layout, manifest);
        Directory.CreateDirectory(directory);

        var results = new List<Presentation>(layers.Count);

        foreach (var layer in layers)
        {
            var target = Path.Combine(directory, Path.GetFileName(layer.Path));
            var blob = blobs.GetPath(layer.Digest);

            if (File.Exists(target))
            {
                // A length check is enough: the blob it was made from is content-verified, and
                // re-hashing tens of gigabytes on every pull to restate that would cost more than
                // the download did.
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
    /// Removes a split model's presented directory.
    /// </summary>
    /// <param name="layout">The store's layout.</param>
    /// <param name="manifest">The model being removed.</param>
    public static void Remove(ModelStoreLayout layout, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(manifest);

        if (!manifest.IsSplit)
        {
            return;
        }

        var directory = GetDirectory(layout, manifest);
        if (Directory.Exists(directory))
        {
            Directory.Delete(directory, recursive: true);
        }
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
            // Developer Mode on Windows — which would make this fail for exactly the ordinary user
            // it is meant to serve.
            File.Copy(blob, target, overwrite: true);
            return Presentation.Copied;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new IOException(
                $"Could not present '{Path.GetFileName(target)}' beside its sibling shards: {error.Message}",
                error);
        }
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateHardLinkW", SetLastError = true,
        StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateHardLinkW(string fileName, string existingFileName, nint securityAttributes);
}
