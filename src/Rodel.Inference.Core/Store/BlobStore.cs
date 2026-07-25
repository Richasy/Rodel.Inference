using System.Buffers;
using System.Security.Cryptography;

namespace Rodel.Inference.Core;

/// <summary>
/// Immutable, content-addressed storage for model files.
/// </summary>
/// <remarks>
/// <para>
/// A blob that exists is always a blob whose content matches its name. That invariant is what makes
/// everything above the store simple: a cached file never needs re-verifying, and a partially
/// written download can never be mistaken for a complete one. It is maintained by writing into
/// <c>partial/</c>, hashing while writing, and only then renaming into <c>blobs/</c>.
/// </para>
/// <para>
/// Because the address is the content, the same file downloaded from either registry lands on the
/// same blob — verified for real GGUF artifacts, whose Hugging Face <c>lfs.oid</c> and ModelScope
/// <c>Sha256</c> agree. Switching source therefore cannot duplicate stored bytes.
/// </para>
/// </remarks>
public sealed class BlobStore
{
    private const int CopyBufferSize = 1024 * 1024;

    private readonly ModelStoreLayout _layout;

    /// <summary>Creates a blob store over a layout.</summary>
    /// <param name="layout">Where the store lives.</param>
    public BlobStore(ModelStoreLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        _layout = layout;
    }

    /// <summary>Whether a blob is present.</summary>
    /// <param name="digest">Digest, as <c>sha256:{hex}</c>.</param>
    /// <returns><see langword="true"/> when the blob exists.</returns>
    public bool Contains(string digest) => File.Exists(_layout.GetBlobPath(digest));

    /// <summary>Resolves a blob's path.</summary>
    /// <param name="digest">Digest, as <c>sha256:{hex}</c>.</param>
    /// <returns>The absolute path.</returns>
    /// <exception cref="FileNotFoundException">The blob is not present.</exception>
    public string GetPath(string digest)
    {
        var path = _layout.GetBlobPath(digest);
        return File.Exists(path) ? path : throw new FileNotFoundException($"Blob {digest} is not present.", path);
    }

    /// <summary>Opens a blob for reading.</summary>
    /// <param name="digest">Digest, as <c>sha256:{hex}</c>.</param>
    /// <returns>A read-only stream.</returns>
    public Stream OpenRead(string digest) =>
        new FileStream(GetPath(digest), FileMode.Open, FileAccess.Read, FileShare.Read);

    /// <summary>Resolves the staging path a download for this digest writes to.</summary>
    /// <param name="digest">Digest, as <c>sha256:{hex}</c>.</param>
    /// <returns>The absolute staging path.</returns>
    /// <remarks>
    /// The staging file is named after the digest, not the download, so an interrupted transfer can
    /// be resumed by a later attempt for the same content even from a different registry.
    /// </remarks>
    public string GetStagingPath(string digest)
    {
        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        Directory.CreateDirectory(_layout.PartialPath);
        return Path.Combine(_layout.PartialPath, normalized);
    }

    /// <summary>
    /// Publishes a staged file into the store after verifying its digest.
    /// </summary>
    /// <param name="stagingPath">The completed staging file.</param>
    /// <param name="expectedDigest">The digest the content must have.</param>
    /// <param name="cancellationToken">Cancels hashing.</param>
    /// <returns>The published blob's path.</returns>
    /// <exception cref="InvalidDataException">The content does not match the expected digest.</exception>
    public async ValueTask<string> PublishAsync(
        string stagingPath,
        string expectedDigest,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stagingPath);

        var actual = await ComputeDigestAsync(stagingPath, cancellationToken).ConfigureAwait(false);
        if (!DigestsEqual(actual, expectedDigest))
        {
            // Deleting rather than keeping the file is deliberate: a mismatch means the bytes are
            // untrustworthy, and leaving them would let a later resume build on corrupt content.
            File.Delete(stagingPath);
            throw new InvalidDataException(
                $"Content digest mismatch: expected {expectedDigest}, got {actual}.");
        }

        var destination = _layout.GetBlobPath(expectedDigest);
        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);

        if (File.Exists(destination))
        {
            // Another download of the same content won the race. The existing blob is already
            // verified, so the staged copy is redundant.
            File.Delete(stagingPath);
            return destination;
        }

        File.Move(stagingPath, destination, overwrite: false);
        return destination;
    }

    /// <summary>
    /// Imports a stream into the store, verifying it as it is written.
    /// </summary>
    /// <param name="content">The content to store.</param>
    /// <param name="expectedDigest">The digest the content must have.</param>
    /// <param name="cancellationToken">Cancels the import.</param>
    /// <returns>The published blob's path.</returns>
    public async ValueTask<string> ImportAsync(
        Stream content,
        string expectedDigest,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(content);

        var staging = GetStagingPath(expectedDigest);

        await using (var file = new FileStream(staging, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            await content.CopyToAsync(file, cancellationToken).ConfigureAwait(false);
        }

        return await PublishAsync(staging, expectedDigest, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Removes a blob.</summary>
    /// <param name="digest">Digest, as <c>sha256:{hex}</c>.</param>
    /// <returns><see langword="true"/> when a blob was removed.</returns>
    public bool Remove(string digest)
    {
        var path = _layout.GetBlobPath(digest);
        if (!File.Exists(path))
        {
            return false;
        }

        File.Delete(path);
        return true;
    }

    /// <summary>Lists the digests currently stored.</summary>
    /// <returns>Digests, as <c>sha256:{hex}</c>.</returns>
    public IReadOnlyList<string> List()
    {
        if (!Directory.Exists(_layout.BlobsPath))
        {
            return [];
        }

        var digests = new List<string>();
        foreach (var path in Directory.EnumerateFiles(_layout.BlobsPath))
        {
            var name = Path.GetFileName(path);
            if (ModelStoreLayout.TryNormalizeDigest(name, out _))
            {
                digests.Add(name.Replace('-', ':'));
            }
        }

        return digests;
    }

    /// <summary>Computes a file's digest.</summary>
    /// <param name="path">The file to hash.</param>
    /// <param name="cancellationToken">Cancels hashing.</param>
    /// <returns>The digest, as <c>sha256:{hex}</c>.</returns>
    public static async ValueTask<string> ComputeDigestAsync(
        string path,
        CancellationToken cancellationToken = default)
    {
        await using var file = new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            CopyBufferSize,
            FileOptions.SequentialScan | FileOptions.Asynchronous);

        using var sha = SHA256.Create();
        var buffer = ArrayPool<byte>.Shared.Rent(CopyBufferSize);
        try
        {
            int read;
            while ((read = await file.ReadAsync(buffer.AsMemory(0, CopyBufferSize), cancellationToken)
                .ConfigureAwait(false)) > 0)
            {
                sha.TransformBlock(buffer, 0, read, null, 0);
            }

            sha.TransformFinalBlock([], 0, 0);
            return "sha256:" + Convert.ToHexStringLower(sha.Hash!);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static bool DigestsEqual(string left, string right) =>
        ModelStoreLayout.TryNormalizeDigest(left, out var a)
        && ModelStoreLayout.TryNormalizeDigest(right, out var b)
        && string.Equals(a, b, StringComparison.OrdinalIgnoreCase);
}
