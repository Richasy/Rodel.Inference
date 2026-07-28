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
        IProgress<long>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(asset);
        ArgumentException.ThrowIfNullOrWhiteSpace(destination);

        var archive = Path.Combine(destination, asset.Name);
        var (digest, size) = await DownloadAsync(asset.Url, archive, progress, cancellationToken)
            .ConfigureAwait(false);

        var check = PayloadVerification.Check(asset.Digest, asset.SizeBytes, digest, size);
        if (!check.Verified)
        {
            throw new InvalidDataException(
                $"Refusing to install '{asset.Name}': {check.Explanation}. "
                + PayloadVerification.Remedy(check.Outcome));
        }

        Extract(archive, destination);
        File.Delete(archive);

        return new PayloadAssetRecord
        {
            Asset = asset.Name,
            Digest = PayloadVerification.Normalize(digest),
            SizeBytes = asset.SizeBytes,
        };
    }

    /// <summary>
    /// Fetches an archive, hashing it as it is written.
    /// </summary>
    /// <param name="uri">Where to fetch from.</param>
    /// <param name="destination">Where to write it.</param>
    /// <param name="progress">Receives byte counts.</param>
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
        Uri uri,
        string destination,
        IProgress<long>? progress,
        CancellationToken cancellationToken)
    {
        using var response = await _http
            .GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        response.EnsureSuccessStatusCode();

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        await using var source = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using var file = new FileStream(destination, FileMode.Create, FileAccess.Write, FileShare.None);

        var buffer = new byte[1024 * 1024];
        long completed = 0;

        int read;
        while ((read = await source.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            await file.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
            hash.AppendData(buffer, 0, read);
            completed += read;
            progress?.Report(completed);
        }

        return ("sha256:" + Convert.ToHexStringLower(hash.GetCurrentHash()), completed);
    }

    private static void Extract(string archivePath, string destination)
    {
        if (archivePath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            ZipFile.ExtractToDirectory(archivePath, destination, overwriteFiles: true);
            return;
        }

        using var file = File.OpenRead(archivePath);
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        System.Formats.Tar.TarFile.ExtractToDirectory(gzip, destination, overwriteFiles: true);
    }
}
