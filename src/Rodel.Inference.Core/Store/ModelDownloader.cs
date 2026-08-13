using System.Net;
using System.Net.Http.Headers;

namespace Rodel.Inference.Core;

/// <summary>Progress for one file being fetched.</summary>
/// <param name="Path">The file being fetched.</param>
/// <param name="BytesCompleted">Bytes present locally, including bytes resumed from a prior attempt.</param>
/// <param name="TotalBytes">Total size, when known.</param>
public readonly record struct DownloadProgress(string Path, long BytesCompleted, long? TotalBytes)
{
    /// <summary>Completion fraction, when the total is known.</summary>
    public double? Fraction => TotalBytes is > 0 ? (double)BytesCompleted / TotalBytes.Value : null;
}

/// <summary>
/// Fetches model files into the blob store, resuming interrupted transfers.
/// </summary>
/// <remarks>
/// Model files are measured in gigabytes over connections that fail, so restarting from zero is not
/// an acceptable recovery. Partial content is kept, staged under the content digest rather than the
/// download, and an interrupted transfer resumes with a ranged request — including from a different
/// registry, because the digest is the same either way.
/// </remarks>
public sealed class ModelDownloader
{
    private const int CopyBufferSize = 1024 * 1024;

    private readonly HttpClient _http;
    private readonly BlobStore _blobs;

    /// <summary>Creates a downloader.</summary>
    /// <param name="http">Client used for transfers.</param>
    /// <param name="blobs">Where completed files are published.</param>
    public ModelDownloader(HttpClient http, BlobStore blobs)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(blobs);
        _http = http;
        _blobs = blobs;
    }

    /// <summary>
    /// Fetches one file, unless the store already holds it.
    /// </summary>
    /// <param name="uri">Where to fetch from.</param>
    /// <param name="digest">The digest the content must have.</param>
    /// <param name="displayPath">The file name used in progress reports.</param>
    /// <param name="progress">Receives progress updates.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The blob's path.</returns>
    /// <exception cref="InvalidDataException">The fetched content did not match the digest.</exception>
    public async ValueTask<string> FetchAsync(
        Uri uri,
        string digest,
        string displayPath,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(uri);
        ArgumentException.ThrowIfNullOrWhiteSpace(digest);

        if (_blobs.Contains(digest))
        {
            // Content addressing means a present blob is already verified, so a cache hit needs no
            // network call and no re-hashing.
            return _blobs.GetPath(digest);
        }

        var staging = _blobs.GetStagingPath(digest);
        if (await TransferAsync(uri, staging, displayPath, progress, cancellationToken).ConfigureAwait(false))
        {
            // A 416 means the staged file is already the full length; verification decides good.
            return await _blobs.PublishAsync(staging, digest, cancellationToken).ConfigureAwait(false);
        }

        return await _blobs.PublishAsync(staging, digest, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Fetches one non-LFS file verified against its Git blob SHA-1, unless the store already holds
    /// its content.
    /// </summary>
    /// <param name="uri">Where to fetch from.</param>
    /// <param name="sourceSha1">The Git blob object id the source published, as <c>sha1:{hex}</c>.</param>
    /// <param name="knownLocalDigest">
    /// The SHA-256 a prior manifest recorded for this file, if known, so a cache hit can avoid the
    /// transfer; null when it has never been fetched.
    /// </param>
    /// <param name="displayPath">The file name used in progress reports.</param>
    /// <param name="progress">Receives progress updates.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The local SHA-256 digest the file was stored under, and its blob path.</returns>
    /// <exception cref="InvalidDataException">The fetched content did not match the Git blob SHA-1.</exception>
    public async ValueTask<(string LocalDigest, string Path)> FetchGitBlobAsync(
        Uri uri,
        string sourceSha1,
        string? knownLocalDigest,
        string displayPath,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(uri);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceSha1);

        if (knownLocalDigest is { Length: > 0 } && _blobs.Contains(knownLocalDigest))
        {
            return (knownLocalDigest, _blobs.GetPath(knownLocalDigest));
        }

        var staging = _blobs.GetSourceStagingPath(sourceSha1);
        await TransferAsync(uri, staging, displayPath, progress, cancellationToken).ConfigureAwait(false);
        return await _blobs.PublishFromGitBlobAsync(staging, sourceSha1, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Transfers a file to a staging path, resuming an interrupted attempt.
    /// </summary>
    /// <returns><see langword="true"/> when the server reported the range was already satisfied.</returns>
    /// <exception cref="IOException">The transfer ended before the full length; the partial is kept.</exception>
    private async ValueTask<bool> TransferAsync(
        Uri uri,
        string staging,
        string displayPath,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var resumeFrom = File.Exists(staging) ? new FileInfo(staging).Length : 0L;

        using var request = new HttpRequestMessage(HttpMethod.Get, uri);
        if (resumeFrom > 0)
        {
            request.Headers.Range = new RangeHeaderValue(resumeFrom, null);
        }

        using var response = await _http
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        // A server that ignores the range header answers 200 with the whole file. Appending that to
        // existing bytes would silently corrupt the result, so the staging file is restarted.
        var append = resumeFrom > 0 && response.StatusCode is HttpStatusCode.PartialContent;
        if (resumeFrom > 0 && !append)
        {
            resumeFrom = 0;
        }

        if (response.StatusCode is HttpStatusCode.RequestedRangeNotSatisfiable)
        {
            return true;
        }

        response.EnsureSuccessStatusCode();

        var total = response.Content.Headers.ContentLength is { } length ? resumeFrom + length : (long?)null;
        progress?.Report(new DownloadProgress(displayPath, resumeFrom, total));

        long transferred;

        await using (var source = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false))
        await using (var destination = new FileStream(
            staging,
            append ? FileMode.Append : FileMode.Create,
            FileAccess.Write,
            FileShare.None,
            CopyBufferSize,
            useAsync: true))
        {
            var completed = resumeFrom;
            var buffer = new byte[CopyBufferSize];

            int read;
            while ((read = await source.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
            {
                await destination.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                completed += read;
                progress?.Report(new DownloadProgress(displayPath, completed, total));
            }

            transferred = completed;
        }

        // A transfer that ended early must not be handed to verification. Verification treats a
        // digest mismatch as corruption and discards the bytes, which would turn every dropped
        // connection into a restart from zero — exactly what staging exists to prevent.
        if (total is { } expected && transferred < expected)
        {
            throw new IOException(
                $"Transfer of '{displayPath}' ended after {transferred} of {expected} bytes; "
                + "the partial file is kept so a later attempt can resume.");
        }

        return false;
    }

    /// <summary>
    /// Fetches every file of a model and writes the manifest that names it.
    /// </summary>
    /// <param name="source">The registry to fetch from.</param>
    /// <param name="artifact">The repository description.</param>
    /// <param name="layers">Which files to fetch, and what role each plays.</param>
    /// <param name="quantization">The quantization recorded in the manifest.</param>
    /// <param name="progress">Receives progress updates.</param>
    /// <param name="format">The on-disk shape the stored files take.</param>
    /// <param name="directoryRoot">Repository-relative root for a directory-shaped model.</param>
    /// <param name="runtimeFamily">Backend-specific model family, when required.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The manifest describing what was stored.</returns>
    public async ValueTask<ModelManifest> FetchModelAsync(
        IModelSource source,
        ModelArtifact artifact,
        IReadOnlyList<(ModelLayerRole Role, ModelFile File)> layers,
        string? quantization,
        IProgress<DownloadProgress>? progress = null,
        ModelArtifactFormat format = ModelArtifactFormat.Gguf,
        string? directoryRoot = null,
        string? runtimeFamily = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(layers);

        var stored = new List<ModelLayer>(layers.Count);

        foreach (var (role, file) in layers)
        {
            var uri = source.GetDownloadUri(artifact.Repository, artifact.Revision, file.Path);

            if (file.Sha256 is { Length: > 0 } sha256)
            {
                // An LFS file's content digest is the SHA-256 the store addresses by, so source and
                // local digest are the same and there is no distinct provenance to record.
                var digest = "sha256:" + sha256;
                await FetchAsync(uri, digest, file.Path, progress, cancellationToken).ConfigureAwait(false);
                stored.Add(new ModelLayer(role, file.Path, digest, file.SizeBytes));
            }
            else if (file.Sha1 is { Length: > 0 } sha1)
            {
                // A non-LFS file is verified against its Git blob SHA-1 at the source, then re-hashed
                // to the local SHA-256 it is stored under. Both are recorded: the local digest is the
                // CAS identity, the source digest is the provenance the bytes were checked against.
                var sourceDigest = "sha1:" + sha1;
                var (localDigest, _) = await FetchGitBlobAsync(
                        uri, sourceDigest, knownLocalDigest: null, file.Path, progress, cancellationToken)
                    .ConfigureAwait(false);
                stored.Add(new ModelLayer(role, file.Path, localDigest, file.SizeBytes)
                {
                    SourceDigest = sourceDigest,
                });
            }
            else
            {
                // Neither digest: nothing to verify against, and an unverified multi-gigabyte blob is
                // worse than a clear failure. This is the same rule the SHA-256-only path enforced.
                throw new InvalidOperationException(
                    $"Registry published no digest for '{file.Path}', so it cannot be verified.");
            }
        }

        return new ModelManifest
        {
            Source = artifact.Source,
            Repository = artifact.Repository,
            Revision = artifact.Revision,
            Quantization = quantization,
            BaseModel = artifact.BaseModel,
            License = artifact.License,
            PulledAt = DateTimeOffset.UtcNow,
            Layers = stored,
            Format = format,
            DirectoryRoot = format == ModelArtifactFormat.AudioCppDirectory ? directoryRoot : null,
            OnnxRoot = format == ModelArtifactFormat.OnnxGenAiDirectory ? directoryRoot : null,
            RuntimeFamily = runtimeFamily,
        };
    }
}
