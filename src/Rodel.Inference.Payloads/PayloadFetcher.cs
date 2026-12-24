// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Compression;
using System.Security.Cryptography;

namespace Rodel.Inference.Payloads;

/// <summary>
/// Fetches a release asset, verifies it, and extracts it.
/// </summary>
/// <remarks>
/// The order is the point. Nothing is extracted until the archive has been checked, because what
/// this installs is native code the daemon then runs — an archive that failed verification must
/// never reach a directory anything later treats as installed.
/// </remarks>
public sealed class PayloadFetcher
{
    private const int DownloadBufferSize = 256 * 1024;

    private readonly HttpClient _http;

    /// <summary>Creates a fetcher.</summary>
    /// <param name="http">Client used for downloads.</param>
    public PayloadFetcher(HttpClient http)
    {
        ArgumentNullException.ThrowIfNull(http);
        _http = http;
    }

    /// <summary>
    /// Downloads an asset into a directory, verifies it, extracts it and deletes the archive.
    /// </summary>
    /// <param name="asset">The asset to install.</param>
    /// <param name="destination">The directory to extract into. Must already exist.</param>
    /// <param name="progress">Receives byte counts as the transfer proceeds.</param>
    /// <param name="cancellationToken">Cancels the installation.</param>
    /// <returns>What the archive was verified against, for the payload record.</returns>
    /// <exception cref="InvalidDataException">The archive is not what the release published.</exception>
    public async ValueTask<PayloadAssetRecord> InstallAsync(
        ReleaseAsset asset,
        string destination,
        IProgress<PayloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(asset);
        ArgumentException.ThrowIfNullOrWhiteSpace(destination);

        var archive = Path.Combine(destination, asset.Name);
        try
        {
            var (digest, size) = await DownloadAsync(asset, archive, progress, cancellationToken)
                .ConfigureAwait(false);

            var check = PayloadVerification.Check(asset.Digest, asset.SizeBytes, digest, size);
            if (!check.Verified)
            {
                throw new InvalidDataException(
                    $"Refusing to install '{asset.Name}': {check.Explanation}. "
                    + PayloadVerification.Remedy(check.Outcome));
            }

            Extract(archive, destination);

            return new PayloadAssetRecord
            {
                Asset = asset.Name,
                Digest = PayloadVerification.Normalize(digest),
                SizeBytes = asset.SizeBytes,
            };
        }
        finally
        {
            TryDeleteArchive(archive);
        }
    }

    /// <summary>
    /// Fetches an archive, hashing it as it is written.
    /// </summary>
    /// <param name="asset">The asset to fetch, which also names it and declares its size.</param>
    /// <param name="destination">Where to write it.</param>
    /// <param name="progress">Receives transfer progress.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The digest of what was written, and how many bytes there were.</returns>
    /// <remarks>
    /// Hashed on the way past rather than by reading the file again afterwards. A CUDA payload is
    /// several hundred megabytes, and a second full pass over it after the transfer reports one
    /// hundred per cent and then appears to hang — which is the shape of ollama
    /// <a href="https://github.com/ollama/ollama/issues/1736">#1736</a>, 83 reactions on a download
    /// that "slows to a crawl at 99%".
    /// </remarks>
    private async ValueTask<(string Digest, long Size)> DownloadAsync(
        ReleaseAsset asset,
        string destination,
        IProgress<PayloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        using var response = await _http
            .GetAsync(asset.Url, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        response.EnsureSuccessStatusCode();

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        await using var source = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using var file = new FileStream(destination, FileMode.Create, FileAccess.Write, FileShare.None);

        var buffer = ArrayPool<byte>.Shared.Rent(DownloadBufferSize);
        long completed = 0;

        try
        {
            // Reported once before the first read, so a bar appears when the transfer starts rather
            // than after the first chunk — which on a slow link is several seconds of nothing.
            progress?.Report(new PayloadProgress(asset.Name, 0, asset.SizeBytes));

            int read;
            while ((read = await source.ReadAsync(buffer.AsMemory(0, DownloadBufferSize), cancellationToken).ConfigureAwait(false)) > 0)
            {
                await file.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                hash.AppendData(buffer, 0, read);
                completed += read;

                // The release API's declared size, not the response's. It is the value verification
                // compares against, so a bar drawn from it cannot reach 100% on a transfer that is
                // about to be rejected as short.
                progress?.Report(new PayloadProgress(asset.Name, completed, asset.SizeBytes));
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        return ("sha256:" + Convert.ToHexStringLower(hash.GetCurrentHash()), completed);
    }

    private static void TryDeleteArchive(string archivePath)
    {
        try
        {
            if (File.Exists(archivePath))
            {
                File.Delete(archivePath);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }

    private static void Extract(string archivePath, string destination)
    {
        if (archivePath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            ZipFile.ExtractToDirectory(archivePath, destination, overwriteFiles: false);
            return;
        }

        using var file = File.OpenRead(archivePath);
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        System.Formats.Tar.TarFile.ExtractToDirectory(gzip, destination, overwriteFiles: false);
    }
}
