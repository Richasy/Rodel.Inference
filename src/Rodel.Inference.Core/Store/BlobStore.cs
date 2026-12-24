// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;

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

    internal ModelStoreLayout Layout => _layout;

    internal AcquisitionPinScope BeginPinScope() => new(_layout);

    internal IDisposable Pin(string digest) => BlobPinRegistry.PinOrAttach(_layout, digest);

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
    /// Resolves the staging path a download keyed by a source digest writes to.
    /// </summary>
    /// <param name="sourceDigest">The source digest, as <c>sha256:{hex}</c> or <c>sha1:{hex}</c>.</param>
    /// <returns>The absolute staging path.</returns>
    /// <remarks>
    /// A non-LFS file is verified against a Git blob SHA-1 at its source, and its local SHA-256 is
    /// not known until it has been downloaded, so it cannot stage under the SHA-256 name a completed
    /// blob will take. It stages under its source digest instead, which is just as content-keyed —
    /// an interrupted transfer for the same file resumes — and a SHA-1 name only ever appears under
    /// <c>partial/</c>, never as a blob path.
    /// </remarks>
    public string GetSourceStagingPath(string sourceDigest)
    {
        if (!TryNormalizeSourceDigest(sourceDigest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed source digest: '{sourceDigest}'.", nameof(sourceDigest));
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
        if (!ModelStoreLayout.TryNormalizeDigest(expectedDigest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{expectedDigest}'.", nameof(expectedDigest));
        }

        await using var acquisition = await BlobAcquisitionLock
            .AcquireAsync(_layout, normalized.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        return await PublishLockedAsync(stagingPath, expectedDigest, cancellationToken).ConfigureAwait(false);
    }

    internal async ValueTask<string> PublishLockedAsync(
        string stagingPath,
        string expectedDigest,
        CancellationToken cancellationToken,
        AcquisitionPinScope? pinScope = null)
    {
        var actual = await ComputeDigestAsync(stagingPath, cancellationToken).ConfigureAwait(false);
        if (!DigestsEqual(actual, expectedDigest))
        {
            // Deleting rather than keeping the file is deliberate: a mismatch means the bytes are
            // untrustworthy, and leaving them would let a later resume build on corrupt content.
            File.Delete(stagingPath);
            throw new InvalidDataException(
                $"Content digest mismatch: expected {expectedDigest}, got {actual}.");
        }

        using var pin = BlobPinRegistry.PinOrAttach(_layout, expectedDigest, pinScope);
        return MoveVerifiedIntoBlobs(stagingPath, expectedDigest);
    }

    /// <summary>
    /// Publishes a staged non-LFS file, verifying it against the Git blob SHA-1 its source published,
    /// then computing the SHA-256 the store addresses by in a single read pass.
    /// </summary>
    /// <param name="stagingPath">The completed staging file.</param>
    /// <param name="expectedSha1">The Git blob object id the source published, as <c>sha1:{hex}</c>.</param>
    /// <param name="cancellationToken">Cancels hashing.</param>
    /// <returns>The local SHA-256 digest the file was stored under, and its blob path.</returns>
    /// <exception cref="InvalidDataException">The content does not match the expected Git blob SHA-1.</exception>
    public async ValueTask<(string LocalDigest, string Path)> PublishFromGitBlobAsync(
        string stagingPath,
        string expectedSha1,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stagingPath);
        if (!TryNormalizeSourceDigest(expectedSha1, out var normalizedSha1))
        {
            throw new ArgumentException($"Not a well-formed source digest: '{expectedSha1}'.", nameof(expectedSha1));
        }

        await using var acquisition = await BlobAcquisitionLock
            .AcquireAsync(_layout, normalizedSha1.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        return await PublishFromGitBlobLockedAsync(stagingPath, expectedSha1, cancellationToken).ConfigureAwait(false);
    }

    internal async ValueTask<(string LocalDigest, string Path)> PublishFromGitBlobLockedAsync(
        string stagingPath,
        string expectedSha1,
        CancellationToken cancellationToken,
        AcquisitionPinScope? pinScope = null)
    {
        var (actualSha1, localDigest) = await ComputeGitBlobAndSha256Async(stagingPath, cancellationToken)
            .ConfigureAwait(false);
        if (!Sha1Equal(actualSha1, expectedSha1))
        {
            // A mismatch means the bytes are untrustworthy; deleting them keeps a later resume from
            // building on corrupt content, exactly as the SHA-256 path does.
            File.Delete(stagingPath);
            throw new InvalidDataException(
                $"Git blob SHA-1 mismatch: expected {expectedSha1}, got {actualSha1}.");
        }

        ModelStoreLayout.TryNormalizeDigest(localDigest, out var normalizedLocal);
        await using var targetLock = await BlobAcquisitionLock
            .AcquireAsync(_layout, normalizedLocal.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        using var pin = BlobPinRegistry.PinOrAttach(_layout, localDigest, pinScope);
        var path = MoveVerifiedIntoBlobs(stagingPath, localDigest);
        return (localDigest, path);
    }

    internal static async ValueTask<(string Sha1Digest, string Sha256Digest)> ComputeGitBlobAndSha256Async(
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

#pragma warning disable CA5350 // Git content addressing is SHA-1 by definition; not a security use.
        using var sha1 = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
#pragma warning restore CA5350
        using var sha256 = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        var header = Encoding.ASCII.GetBytes(
            $"blob {file.Length.ToString(CultureInfo.InvariantCulture)}\0");
        sha1.AppendData(header);

        var buffer = ArrayPool<byte>.Shared.Rent(CopyBufferSize);
        try
        {
            int read;
            while ((read = await file.ReadAsync(buffer.AsMemory(0, CopyBufferSize), cancellationToken)
                .ConfigureAwait(false)) > 0)
            {
                sha1.AppendData(buffer, 0, read);
                sha256.AppendData(buffer, 0, read);
            }

            return (
                "sha1:" + Convert.ToHexStringLower(sha1.GetHashAndReset()),
                "sha256:" + Convert.ToHexStringLower(sha256.GetHashAndReset()));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// Computes a file's Git blob object id (SHA-1), as Git does: over <c>"blob {size}\0"</c> and
    /// then the file bytes.
    /// </summary>
    /// <param name="path">The file to hash.</param>
    /// <param name="cancellationToken">Cancels hashing.</param>
    /// <returns>The digest, as <c>sha1:{hex}</c>.</returns>
    public static async ValueTask<string> ComputeGitBlobSha1Async(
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

        // Git object id, not a security digest: the store addresses by SHA-256, and this is only a
        // provenance check against the exact algorithm Git uses so it can be verified byte for byte.
#pragma warning disable CA5350 // Git content addressing is SHA-1 by definition; not a security use.
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
#pragma warning restore CA5350
        var header = Encoding.ASCII.GetBytes(
            $"blob {file.Length.ToString(CultureInfo.InvariantCulture)}\0");
        sha.AppendData(header);

        var buffer = ArrayPool<byte>.Shared.Rent(CopyBufferSize);
        try
        {
            int read;
            while ((read = await file.ReadAsync(buffer.AsMemory(0, CopyBufferSize), cancellationToken)
                .ConfigureAwait(false)) > 0)
            {
                sha.AppendData(buffer, 0, read);
            }

            return "sha1:" + Convert.ToHexStringLower(sha.GetHashAndReset());
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// Imports a stream into the store, verifying it in a single pass as it is written.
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
        if (!ModelStoreLayout.TryNormalizeDigest(expectedDigest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{expectedDigest}'.", nameof(expectedDigest));
        }

        await using var acquisition = await BlobAcquisitionLock
            .AcquireAsync(_layout, normalized.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        var staging = GetStagingPath(expectedDigest);
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = ArrayPool<byte>.Shared.Rent(CopyBufferSize);

        try
        {
            await using (var file = new FileStream(
                staging,
                FileMode.Create,
                FileAccess.Write,
                FileShare.None,
                CopyBufferSize,
                useAsync: true))
            {
                int read;
                while ((read = await content.ReadAsync(buffer.AsMemory(0, CopyBufferSize), cancellationToken)
                    .ConfigureAwait(false)) > 0)
                {
                    await file.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                    sha.AppendData(buffer, 0, read);
                }
            }
        }
        catch
        {
            TryDeleteStaging(staging);
            throw;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        var actual = "sha256:" + Convert.ToHexStringLower(sha.GetHashAndReset());
        if (!DigestsEqual(actual, expectedDigest))
        {
            TryDeleteStaging(staging);
            throw new InvalidDataException(
                $"Content digest mismatch: expected {expectedDigest}, got {actual}.");
        }

        using var pin = BlobPinRegistry.PinOrAttach(_layout, expectedDigest);
        return MoveVerifiedIntoBlobs(staging, expectedDigest);
    }

    private string MoveVerifiedIntoBlobs(string stagingPath, string expectedDigest)
    {
        var destination = _layout.GetBlobPath(expectedDigest);
        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);

        if (File.Exists(destination))
        {
            TryDeleteStaging(stagingPath);
            return destination;
        }

        try
        {
            File.Move(stagingPath, destination, overwrite: false);
            return destination;
        }
        catch (IOException) when (File.Exists(destination))
        {
            TryDeleteStaging(stagingPath);
            return destination;
        }
    }

    private static void TryDeleteStaging(string path)
    {
        if (File.Exists(path))
        {
            File.Delete(path);
        }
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

    private static bool Sha1Equal(string left, string right) =>
        TryNormalizeSourceDigest(left, out var a)
        && TryNormalizeSourceDigest(right, out var b)
        && string.Equals(a, b, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Validates a source digest and converts it to a staging file-name form.
    /// </summary>
    /// <remarks>
    /// Accepts <c>sha256:{64 hex}</c> and <c>sha1:{40 hex}</c>. The colon becomes a hyphen on disk,
    /// the same convention <see cref="ModelStoreLayout.TryNormalizeDigest"/> uses, so a SHA-256
    /// source digest stages under the identical name a completed blob would take.
    /// </remarks>
    internal static bool TryNormalizeSourceDigest(string digest, out string normalized)
    {
        normalized = string.Empty;
        if (string.IsNullOrEmpty(digest))
        {
            return false;
        }

        var separator = digest.IndexOf(':', StringComparison.Ordinal);
        if (separator <= 0)
        {
            return false;
        }

        var algorithm = digest.AsSpan(0, separator);
        var expectedLength = algorithm switch
        {
            "sha256" => 64,
            "sha1" => 40,
            _ => -1,
        };

        if (expectedLength < 0)
        {
            return false;
        }

        var hex = digest.AsSpan(separator + 1);
        if (hex.Length != expectedLength)
        {
            return false;
        }

        foreach (var c in hex)
        {
            var isHex = c is >= '0' and <= '9' or >= 'a' and <= 'f' or >= 'A' and <= 'F';
            if (!isHex)
            {
                return false;
            }
        }

        normalized = string.Concat(algorithm, "-", hex);
        return true;
    }
}
