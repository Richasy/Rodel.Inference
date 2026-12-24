// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Filesystem layout of the content-addressed model store.
/// </summary>
/// <remarks>
/// <para>
/// Manifests are mutable names; blobs are immutable content. Keeping them apart is what lets two
/// tags that share a weights file store that file once, and what lets a name be repointed without
/// rewriting any content.
/// </para>
/// <para>
/// The layout follows the OCI convention that Ollama also uses, so an artifact pulled from an OCI
/// registry maps onto it without translation.
/// </para>
/// </remarks>
public sealed class ModelStoreLayout
{
    /// <summary>Creates a layout rooted at the given directory.</summary>
    /// <param name="rootPath">Root of the store.</param>
    public ModelStoreLayout(string rootPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        RootPath = Path.GetFullPath(rootPath);
    }

    /// <summary>Root of the store.</summary>
    public string RootPath { get; }

    /// <summary>Directory holding immutable content-addressed blobs.</summary>
    public string BlobsPath => Path.Combine(RootPath, "blobs");

    /// <summary>Directory holding mutable name-to-content manifests.</summary>
    public string ManifestsPath => Path.Combine(RootPath, "manifests");

    /// <summary>Directory holding in-flight downloads that have not yet been verified.</summary>
    /// <remarks>
    /// Downloads land here and are renamed into <see cref="BlobsPath"/> only after their digest is
    /// verified, so a blob that exists is always a blob whose content matches its name.
    /// </remarks>
    public string PartialPath => Path.Combine(RootPath, "partial");

    /// <summary>
    /// Directory holding split models under the file names their loader expects.
    /// </summary>
    /// <remarks>
    /// Content addressing and split GGUF disagree about names, and the loader wins. See
    /// <see cref="SplitModel"/>.
    /// </remarks>
    public string SplitPath => Path.Combine(RootPath, "split");

    /// <summary>Existing ONNX Runtime GenAI directory presentations.</summary>
    public string OnnxPath => Path.Combine(RootPath, "onnx");

    /// <summary>
    /// Directory holding models presented as directory trees under their exact relative paths.
    /// </summary>
    /// <remarks>
    /// ONNX Runtime GenAI and audio.cpp both consume model directories, while the store holds each
    /// file as a content-addressed blob. This is where those blobs are presented back under their
    /// real names, one directory per distinct set of files. See <see cref="ModelDirectory"/>.
    /// </remarks>
    public string DirectoryModelsPath => Path.Combine(RootPath, "directories");

    /// <summary>Private directory for cross-process blob acquisition locks.</summary>
    internal string BlobLocksPath => Path.Combine(RootPath, ".locks", "blobs");

    /// <summary>Private directory for crash-recoverable acquisition pins protecting in-flight blobs from GC.</summary>
    internal string PinsPath => Path.Combine(RootPath, ".locks", "pins");

    /// <summary>Private staging directory for atomic manifest publication outside <see cref="ManifestsPath"/>.</summary>
    internal string ManifestStagingPath => Path.Combine(RootPath, ".staging", "manifests");

    /// <summary>
    /// Resolves the on-disk path for a blob digest.
    /// </summary>
    /// <param name="digest">Digest formatted as <c>sha256:{64 hex chars}</c>.</param>
    /// <returns>Absolute path to the blob.</returns>
    /// <exception cref="ArgumentException">The digest is not a well-formed sha256 digest.</exception>
    public string GetBlobPath(string digest)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(digest);

        if (!TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        return Path.Combine(BlobsPath, normalized);
    }

    /// <summary>
    /// Validates a digest and converts it to its on-disk file-name form.
    /// </summary>
    /// <remarks>
    /// The colon in <c>sha256:abc…</c> is not a legal path character on Windows, so the separator
    /// becomes a hyphen on disk while the canonical in-memory form keeps the colon.
    /// </remarks>
    /// <param name="digest">The digest to normalize.</param>
    /// <param name="normalized">The file-name form, when the digest is valid.</param>
    /// <returns><see langword="true"/> when the digest is well formed.</returns>
    public static bool TryNormalizeDigest(string digest, out string normalized)
    {
        normalized = string.Empty;

        if (string.IsNullOrEmpty(digest))
        {
            return false;
        }

        const string Prefix = "sha256";
        const int HexLength = 64;

        if (digest.Length != Prefix.Length + 1 + HexLength)
        {
            return false;
        }

        if (!digest.StartsWith(Prefix, StringComparison.Ordinal))
        {
            return false;
        }

        var separator = digest[Prefix.Length];
        if (separator is not (':' or '-'))
        {
            return false;
        }

        var hex = digest.AsSpan(Prefix.Length + 1);
        foreach (var c in hex)
        {
            var isHex = c is >= '0' and <= '9' or >= 'a' and <= 'f' or >= 'A' and <= 'F';
            if (!isHex)
            {
                return false;
            }
        }

        normalized = string.Concat(Prefix, "-", hex);
        return true;
    }
}
