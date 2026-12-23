// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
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
    public ValueTask<string> FetchAsync(
        Uri uri,
        string digest,
        string displayPath,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default) =>
        FetchAsyncCore(uri, digest, displayPath, progress, pinScope: null, cancellationToken);

    private async ValueTask<string> FetchAsyncCore(
        Uri uri,
        string digest,
        string displayPath,
        IProgress<DownloadProgress>? progress,
        AcquisitionPinScope? pinScope,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(uri);
        ArgumentException.ThrowIfNullOrWhiteSpace(digest);
        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        using var pin = await BlobPinRegistry
            .PinOrAttachAsync(_blobs.Layout, digest, pinScope, cancellationToken)
            .ConfigureAwait(false);
        if (_blobs.Contains(digest))
        {
            // Content addressing means a present blob is already verified, so a cache hit needs no
            // network call and no re-hashing.
            return _blobs.GetPath(digest);
        }

        await using var acquisition = await BlobAcquisitionLock
            .AcquireAsync(_blobs.Layout, normalized.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        if (_blobs.Contains(digest))
        {
            return _blobs.GetPath(digest);
        }

        var staging = _blobs.GetStagingPath(digest);
        _ = await TransferAsync(uri, staging, displayPath, progress, cancellationToken).ConfigureAwait(false);
        return await _blobs.PublishLockedAsync(staging, digest, cancellationToken, pinScope).ConfigureAwait(false);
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
    public ValueTask<(string LocalDigest, string Path)> FetchGitBlobAsync(
        Uri uri,
        string sourceSha1,
        string? knownLocalDigest,
        string displayPath,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default) =>
        FetchGitBlobAsyncCore(uri, sourceSha1, knownLocalDigest, displayPath, progress, pinScope: null, cancellationToken);

    private async ValueTask<(string LocalDigest, string Path)> FetchGitBlobAsyncCore(
        Uri uri,
        string sourceSha1,
        string? knownLocalDigest,
        string displayPath,
        IProgress<DownloadProgress>? progress,
        AcquisitionPinScope? pinScope,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(uri);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceSha1);
        if (!BlobStore.TryNormalizeSourceDigest(sourceSha1, out var normalizedSha1))
        {
            throw new ArgumentException($"Not a well-formed source digest: '{sourceSha1}'.", nameof(sourceSha1));
        }

        if (knownLocalDigest is { Length: > 0 })
        {
            using var knownPin = await BlobPinRegistry
                .PinOrAttachAsync(_blobs.Layout, knownLocalDigest, pinScope, cancellationToken)
                .ConfigureAwait(false);
            if (_blobs.Contains(knownLocalDigest))
            {
                return (knownLocalDigest, _blobs.GetPath(knownLocalDigest));
            }
        }

        await using var acquisition = await BlobAcquisitionLock
            .AcquireAsync(_blobs.Layout, normalizedSha1.ToLowerInvariant(), cancellationToken)
            .ConfigureAwait(false);

        if (knownLocalDigest is { Length: > 0 })
        {
            using var knownPin = await BlobPinRegistry
                .PinOrAttachAsync(_blobs.Layout, knownLocalDigest, pinScope, cancellationToken)
                .ConfigureAwait(false);
            if (_blobs.Contains(knownLocalDigest))
            {
                return (knownLocalDigest, _blobs.GetPath(knownLocalDigest));
            }
        }

        var staging = _blobs.GetSourceStagingPath(sourceSha1);
        _ = await TransferAsync(uri, staging, displayPath, progress, cancellationToken).ConfigureAwait(false);
        return await _blobs.PublishFromGitBlobLockedAsync(staging, sourceSha1, cancellationToken, pinScope).ConfigureAwait(false);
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
        // Hugging Face's Xet bridge can wait indefinitely before delivering a multi-gigabyte body
        // when no Range header is present, while the same object starts streaming immediately from
        // bytes=0-. One transfer shape also means a first request and a resumed one exercise the
        // same CDN path. A server that ignores the header and answers 200 is already handled below.
        request.Headers.Range = new RangeHeaderValue(resumeFrom, null);

        using var response = await _http
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        if (response.StatusCode is HttpStatusCode.RequestedRangeNotSatisfiable)
        {
            if (resumeFrom > 0)
            {
                return true;
            }

            if (response.Content.Headers.ContentRange?.Length is 0)
            {
                await using var empty = new FileStream(
                    staging,
                    FileMode.Create,
                    FileAccess.Write,
                    FileShare.None);
                progress?.Report(new DownloadProgress(displayPath, 0, 0));
                return true;
            }

            throw new IOException(
                $"The server rejected the initial range request for '{displayPath}' without "
                + "reporting an empty resource.");
        }

        // A server that ignores the range header answers 200 with the whole file. Appending that to
        // existing bytes would silently corrupt the result, so the staging file is restarted.
        var append = resumeFrom > 0 && response.StatusCode is HttpStatusCode.PartialContent;
        if (resumeFrom > 0 && !append)
        {
            resumeFrom = 0;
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
            var buffer = ArrayPool<byte>.Shared.Rent(CopyBufferSize);
            try
            {
                int read;
                while ((read = await source.ReadAsync(buffer.AsMemory(0, CopyBufferSize), cancellationToken)
                    .ConfigureAwait(false)) > 0)
                {
                    await destination.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                    completed += read;
                    progress?.Report(new DownloadProgress(displayPath, completed, total));
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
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
    /// <param name="package">Backend, package and governance metadata.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The manifest describing what was stored.</returns>
    public async ValueTask<ModelManifest> FetchModelAsync(
        IModelSource source,
        ModelArtifact artifact,
        IReadOnlyList<(ModelLayerRole Role, ModelFile File)> layers,
        string? quantization,
        IProgress<DownloadProgress>? progress = null,
        ModelPackageMetadata? package = null,
        CancellationToken cancellationToken = default)
    {
        var ambient = AcquisitionPinScope.TryGetAmbient(_blobs.Layout);
        using var ownedScope = ambient is null ? _blobs.BeginPinScope() : null;
        return await FetchModelCoreAsync(
                source,
                artifact,
                layers,
                quantization,
                ambient ?? ownedScope!,
                progress,
                package,
                cancellationToken)
            .ConfigureAwait(false);
    }

    internal ValueTask<ModelManifest> FetchModelAsync(
        IModelSource source,
        ModelArtifact artifact,
        IReadOnlyList<(ModelLayerRole Role, ModelFile File)> layers,
        string? quantization,
        AcquisitionPinScope pinScope,
        IProgress<DownloadProgress>? progress = null,
        ModelPackageMetadata? package = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(pinScope);
        if (!string.Equals(pinScope.Layout.RootPath, _blobs.Layout.RootPath, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("The acquisition pin scope belongs to a different model store.", nameof(pinScope));
        }

        return FetchModelCoreAsync(
            source,
            artifact,
            layers,
            quantization,
            pinScope,
            progress,
            package,
            cancellationToken);
    }

    private async ValueTask<ModelManifest> FetchModelCoreAsync(
        IModelSource source,
        ModelArtifact artifact,
        IReadOnlyList<(ModelLayerRole Role, ModelFile File)> layers,
        string? quantization,
        AcquisitionPinScope pinScope,
        IProgress<DownloadProgress>? progress,
        ModelPackageMetadata? package,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(layers);
        package ??= new ModelPackageMetadata();
        ValidatePackage(package);

        var stored = new List<ModelLayer>(layers.Count);

        foreach (var (role, file) in layers)
        {
            var uri = source.GetDownloadUri(artifact.Repository, artifact.Revision, file.Path);

            if (file.Sha256 is { Length: > 0 } sha256)
            {
                // An LFS file's content digest is the SHA-256 the store addresses by, so source and
                // local digest are the same and there is no distinct provenance to record.
                var digest = "sha256:" + sha256;
                await FetchAsyncCore(uri, digest, file.Path, progress, pinScope, cancellationToken).ConfigureAwait(false);
                stored.Add(new ModelLayer(role, file.Path, digest, file.SizeBytes));
            }
            else if (file.Sha1 is { Length: > 0 } sha1)
            {
                // A non-LFS file is verified against its Git blob SHA-1 at the source, then re-hashed
                // to the local SHA-256 it is stored under. Both are recorded: the local digest is the
                // CAS identity, the source digest is the provenance the bytes were checked against.
                var sourceDigest = "sha1:" + sha1;
                var (localDigest, _) = await FetchGitBlobAsyncCore(
                        uri, sourceDigest, knownLocalDigest: null, file.Path, progress, pinScope, cancellationToken)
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
            License = package.LicenseAcceptance?.License ?? artifact.License,
            LicenseAcceptance = package.LicenseAcceptance,
            Conversion = package.Conversion,
            PulledAt = DateTimeOffset.UtcNow,
            Layers = stored,
            Format = package.Format,
            DirectoryRoot = package.Format == ModelArtifactFormat.AudioCppDirectory
                ? package.DirectoryRoot
                : null,
            OnnxRoot = package.Format == ModelArtifactFormat.OnnxGenAiDirectory
                ? package.DirectoryRoot
                : null,
            RuntimeFamily = package.RuntimeFamily,
            IsDraft = package.IsDraft,
        };
    }

    private static void ValidatePackage(ModelPackageMetadata package)
    {
        if (package.Format is ModelArtifactFormat.Gguf
            && (package.DirectoryRoot is not null
                || package.RuntimeFamily is not null))
        {
            throw new ArgumentException(
                "A single GGUF cannot carry directory runtime metadata.",
                nameof(package));
        }

        if (package.Format is ModelArtifactFormat.AudioCppDirectory
            && string.IsNullOrWhiteSpace(package.RuntimeFamily))
        {
            throw new ArgumentException(
                "An audio.cpp package must declare its runtime family.",
                nameof(package));
        }

    }
}
