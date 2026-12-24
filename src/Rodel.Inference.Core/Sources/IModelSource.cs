// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// A model registry the engine can resolve, search and download from.
/// </summary>
/// <remarks>
/// <para>
/// Acquisition is a first-party responsibility rather than something delegated to the inference
/// worker. <c>llama-server</c> can fetch from Hugging Face but has no ModelScope support, so
/// delegating would leave users who depend on ModelScope unserved. The worker only ever receives a
/// local path. See ADR 0002 D4.
/// </para>
/// <para>
/// Implementations must be safe for concurrent use.
/// </para>
/// </remarks>
public interface IModelSource
{
    /// <summary>Which registry this is.</summary>
    ModelSourceId Id { get; }

    /// <summary>
    /// Reads a repository's metadata and file listing.
    /// </summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The artifact description, or null when the repository does not exist.</returns>
    ValueTask<ModelArtifact?> GetArtifactAsync(string repository, CancellationToken cancellationToken = default);

    /// <summary>
    /// Searches the registry.
    /// </summary>
    /// <param name="query">Free-text query.</param>
    /// <param name="limit">Maximum number of results.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>Matching repositories, most downloaded first.</returns>
    ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(
        string query,
        int limit = 20,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Reads only which model a repository declares as its base.
    /// </summary>
    /// <remarks>
    /// Distinct from <see cref="GetArtifactAsync"/> because walking a base chain needs the
    /// declaration and nothing else, while reading a full artifact also lists every file in the
    /// repository. Measured while building the index, that second request is the difference between
    /// a crawl that finishes in minutes and one that does not.
    /// </remarks>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The declared base, or null when none is declared or the repository is unknown.</returns>
    ValueTask<string?> GetBaseModelAsync(string repository, CancellationToken cancellationToken = default);

    /// <summary>
    /// Lists the registry's most downloaded GGUF repositories.
    /// </summary>
    /// <remarks>
    /// Ordering by downloads decides only which repositories are <em>looked at</em>, never which
    /// are admitted: admission is structural, and popularity demonstrably surfaces modified
    /// derivatives first. Measured while writing ADR 0002, the hub's second most downloaded GGUF
    /// repository for one model family was an "Uncensored" variant ahead of the genuine one.
    /// </remarks>
    /// <param name="limit">Maximum number of repositories to return.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>Repositories, most downloaded first.</returns>
    ValueTask<IReadOnlyList<ModelListing>> ListAsync(
        int limit,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Builds the download address for one file at an immutable revision.
    /// </summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="revision">The immutable revision to download from.</param>
    /// <param name="filePath">Path within the repository.</param>
    /// <returns>The download address.</returns>
    Uri GetDownloadUri(string repository, string revision, string filePath);

    /// <summary>Reads one small text file at an immutable revision.</summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="revision">Immutable revision to read from.</param>
    /// <param name="filePath">Path within the repository.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The UTF-8 file contents.</returns>
    /// <remarks>
    /// Used only after a repository's file shape identifies a possible model package. Reading its
    /// structured config is what distinguishes two packages with the same file names without
    /// trusting a repository name controlled by its publisher.
    /// </remarks>
    ValueTask<string> ReadTextFileAsync(
        string repository,
        string revision,
        string filePath,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromException<string>(
            new NotSupportedException("This model source does not support reading structured config files."));

    /// <summary>Reads up to <paramref name="maxBytes"/> from the start of a file at an immutable revision.</summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="revision">Immutable revision to read from.</param>
    /// <param name="filePath">Path within the repository.</param>
    /// <param name="maxBytes">Maximum leading bytes to read.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The leading bytes, or <see langword="null"/> when prefix inspection is unsupported.</returns>
    ValueTask<byte[]?> ReadFilePrefixAsync(
        string repository,
        string revision,
        string filePath,
        int maxBytes = 65_536,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromResult<byte[]?>(null);

    /// <summary>
    /// Measures how reachable this registry is from the current network.
    /// </summary>
    /// <remarks>
    /// Automatic source selection measures rather than geolocating: inferring a user's location
    /// from their address is both unreliable and presumptuous, whereas a latency probe answers the
    /// question that actually matters.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>Round-trip time, or null when the registry is unreachable.</returns>
    ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default);
}

internal static class ModelSourceFile
{
    private const int MaximumBytes = 1024 * 1024;

    internal static async ValueTask<string> ReadTextAsync(
        HttpClient http,
        Uri uri,
        CancellationToken cancellationToken)
    {
        using var response = await http
            .GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        if (response.Content.Headers.ContentLength is > MaximumBytes)
        {
            throw new InvalidDataException($"Model config '{uri}' is larger than {MaximumBytes} bytes.");
        }

        await using var source = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        using var memory = new MemoryStream();
        var buffer = new byte[16 * 1024];
        var total = 0;

        int read;
        while ((read = await source.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            total += read;
            if (total > MaximumBytes)
            {
                throw new InvalidDataException($"Model config '{uri}' is larger than {MaximumBytes} bytes.");
            }

            memory.Write(buffer, 0, read);
        }

        return System.Text.Encoding.UTF8.GetString(memory.GetBuffer(), 0, total);
    }

    private static readonly TimeSpan DefaultPrefixTimeout = TimeSpan.FromSeconds(30);

    internal static async ValueTask<byte[]?> ReadPrefixAsync(
        HttpClient http,
        Uri uri,
        int maxBytes,
        CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxBytes, 0);
        var bounded = Math.Min(maxBytes, MaximumBytes);
        var deadline = http.Timeout > TimeSpan.Zero && http.Timeout < DefaultPrefixTimeout
            ? http.Timeout
            : DefaultPrefixTimeout;

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(deadline);
        var effectiveToken = timeoutCts.Token;

        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            request.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(0, bounded - 1);

            using var response = await http
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, effectiveToken)
                .ConfigureAwait(false);
            response.EnsureSuccessStatusCode();

            if (response.StatusCode is System.Net.HttpStatusCode.PartialContent)
            {
                var contentRange = response.Content.Headers.ContentRange;
                if (contentRange is null || contentRange.From != 0)
                {
                    throw new InvalidDataException(
                        $"Server returned an unexpected Content-Range '{contentRange}' for prefix read of '{uri}'.");
                }
            }
            else if (response.StatusCode is not System.Net.HttpStatusCode.OK)
            {
                throw new InvalidDataException(
                    $"Server returned HTTP {(int)response.StatusCode} for prefix read of '{uri}'.");
            }

            await using var source = await response.Content.ReadAsStreamAsync(effectiveToken).ConfigureAwait(false);
            var buffer = new byte[bounded];
            var total = 0;
            while (total < bounded)
            {
                var read = await source
                    .ReadAsync(buffer.AsMemory(total, bounded - total), effectiveToken)
                    .ConfigureAwait(false);
                if (read == 0)
                {
                    break;
                }

                total += read;
            }

            return total == buffer.Length ? buffer : buffer[..total];
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            throw new TimeoutException(
                $"Timed out after {deadline.TotalSeconds:0.#}s while inspecting GGUF header prefix at '{uri}'.");
        }
    }
}
