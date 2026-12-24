// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Net.Http.Headers;

namespace Rodel.Inference.Core;

/// <summary>What one crawl looked at, and what it decided.</summary>
/// <param name="Index">The index that was built.</param>
/// <param name="Considered">How many repositories the registries offered.</param>
/// <param name="Rejections">How many repositories each verdict accounted for.</param>
public sealed record CrawlReport(
    ModelIndex Index,
    int Considered,
    IReadOnlyDictionary<AdmissionRejection, int> Rejections);

/// <summary>
/// Builds the model index by walking the registries and applying the structural filter.
/// </summary>
/// <remarks>
/// <para>
/// This runs in CI, not on a user's machine — the point of publishing an artifact is that clients
/// are not coupled to registry API shapes or rate limits, so an upstream change breaks one
/// scheduled job rather than every installed client. See ADR 0002 D3.
/// </para>
/// <para>
/// It nevertheless ships inside <c>rin</c> rather than as a private tool, so anybody can rebuild
/// the published index and diff it. An index nobody outside CI can reproduce is the curated list
/// this project declines to maintain, wearing a different hat.
/// </para>
/// <para>
/// The order of work is chosen for cost. Every test that needs only the registry's own listing runs
/// first and costs nothing; the base chain is walked only for what survives; and the file listing is
/// fetched only for what is about to be admitted.
/// </para>
/// </remarks>
public sealed class ModelIndexCrawler
{
    /// <summary>
    /// How deep a base-model chain may be followed before the candidate is abandoned.
    /// </summary>
    /// <remarks>
    /// Chains observed on the hub are two or three long. The bound exists because these declarations
    /// come from repository metadata anybody can write, and a cycle would otherwise hang the crawl.
    /// </remarks>
    public const int MaxChainDepth = 6;

    private readonly IReadOnlyList<IModelSource> _sources;
    private readonly ModelAdmissionFilter _filter;
    private readonly IModelHeaderReader? _headers;
    private readonly HttpClient? _http;
    private readonly Dictionary<string, string?> _bases = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates a crawler over the given registries.</summary>
    /// <param name="sources">Registries to crawl.</param>
    /// <param name="filter">Admission rules; the default filter when omitted.</param>
    /// <param name="headers">
    /// Reads a model's shape out of its header. Omitted, the index carries no fit facts and
    /// <c>doctor</c> reports them as unknown rather than guessing.
    /// </param>
    /// <param name="http">Client used to fetch header prefixes. Required with <paramref name="headers"/>.</param>
    public ModelIndexCrawler(
        IReadOnlyList<IModelSource> sources,
        ModelAdmissionFilter? filter = null,
        IModelHeaderReader? headers = null,
        HttpClient? http = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = sources;
        _filter = filter ?? new ModelAdmissionFilter();
        _headers = headers;
        _http = http;
    }

    /// <summary>
    /// Crawls the registries and builds an index.
    /// </summary>
    /// <param name="topPerSource">How many of each registry's most downloaded repositories to consider.</param>
    /// <param name="generatedAt">The timestamp to stamp the index with.</param>
    /// <param name="progress">Reports each admitted repository as it is described.</param>
    /// <param name="cancellationToken">Cancels the crawl.</param>
    /// <returns>The index, and what was rejected on the way to it.</returns>
    public async Task<CrawlReport> BuildAsync(
        int topPerSource,
        DateTimeOffset generatedAt,
        IProgress<string>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(topPerSource);

        var rejections = new Dictionary<AdmissionRejection, int>();
        var admitted = new Dictionary<string, (IndexedModel Model, (int, int, long, string) Rank)>(
            StringComparer.OrdinalIgnoreCase);

        var considered = 0;

        foreach (var source in _sources)
        {
            var listings = await source.ListAsync(topPerSource, cancellationToken).ConfigureAwait(false);
            considered += listings.Count;

            foreach (var listing in listings)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // Free: nothing here needs a request the listing has not already paid for.
                var names = _filter.EvaluateNames(listing.Repository, listing.BaseModel, listing.Relation);
                if (!names.IsAdmitted)
                {
                    Count(rejections, names.Rejection);
                    continue;
                }

                var chain = await WalkChainAsync(source, listing.BaseModel!, cancellationToken)
                    .ConfigureAwait(false);

                var provenance = ModelAdmissionFilter.EvaluateProvenance(listing.Repository, chain);
                if (!provenance.IsAdmitted)
                {
                    Count(rejections, provenance.Rejection);
                    continue;
                }

                if (ModelAdmissionFilter.DeriveAlias(chain[0]) is not { } alias)
                {
                    Count(rejections, AdmissionRejection.NameNotMinimalExtension);
                    continue;
                }

                // A repository that has already lost the tie-break costs nothing further.
                var rank = ModelAdmissionFilter.RankForAlias(listing.Repository, listing.Downloads, chain[0]);
                if (admitted.TryGetValue(alias, out var held) && Compare(held.Rank, rank) <= 0)
                {
                    continue;
                }

                var artifact = await ReadArtifactAsync(source, listing.Repository, cancellationToken)
                    .ConfigureAwait(false);

                if (artifact is null)
                {
                    Count(rejections, AdmissionRejection.NoModelFile);
                    continue;
                }

                var admission = _filter.Evaluate(artifact, chain);
                if (!admission.IsAdmitted)
                {
                    Count(rejections, admission.Rejection);
                    continue;
                }

                var quantizations = Describe(artifact);
                if (quantizations.Count == 0)
                {
                    Count(rejections, AdmissionRejection.NoModelFile);
                    continue;
                }

                progress?.Report($"{alias,-38} {artifact.Repository}");

                var fit = await ReadFitAsync(source, artifact, quantizations, cancellationToken)
                    .ConfigureAwait(false);

                admitted[alias] = (
                    new IndexedModel(
                        alias,
                        Prefix(source.Id),
                        artifact.Repository,
                        chain[0],
                        artifact.License,
                        quantizations,
                        fit),
                    rank);
            }
        }

        var models = admitted.Values
            .Select(entry => entry.Model)
            .OrderBy(m => m.Alias, StringComparer.Ordinal)
            .ToList();

        return new CrawlReport(
            new ModelIndex(ModelIndex.CurrentSchemaVersion, generatedAt, models),
            considered,
            rejections);
    }

    /// <summary>
    /// Follows a repository's declared base to the root of the chain.
    /// </summary>
    /// <param name="source">The registry to read from.</param>
    /// <param name="baseModel">The base the candidate declared.</param>
    /// <param name="cancellationToken">Cancels the walk.</param>
    /// <returns>The declared base, then each successive base.</returns>
    private async Task<IReadOnlyList<string>> WalkChainAsync(
        IModelSource source,
        string baseModel,
        CancellationToken cancellationToken)
    {
        var chain = new List<string>();
        var current = baseModel;

        while (!string.IsNullOrWhiteSpace(current) && chain.Count < MaxChainDepth)
        {
            // A repository declaring itself, directly or in a cycle, would otherwise loop to the
            // depth bound and report a chain that says nothing.
            if (chain.Contains(current, StringComparer.OrdinalIgnoreCase))
            {
                break;
            }

            chain.Add(current);
            current = await ReadBaseAsync(source, current, cancellationToken).ConfigureAwait(false);
        }

        return chain;
    }

    private async Task<string?> ReadBaseAsync(
        IModelSource source,
        string repository,
        CancellationToken cancellationToken)
    {
        var key = $"{source.Id}/{repository}";
        if (_bases.TryGetValue(key, out var cached))
        {
            return cached;
        }

        string? declared;
        try
        {
            declared = await source.GetBaseModelAsync(repository, cancellationToken).ConfigureAwait(false);
        }
        catch (HttpRequestException)
        {
            // One unreachable repository is not a reason to abandon a crawl of several hundred.
            declared = null;
        }

        _bases[key] = declared;
        return declared;
    }

    private static async Task<ModelArtifact?> ReadArtifactAsync(
        IModelSource source,
        string repository,
        CancellationToken cancellationToken)
    {
        try
        {
            return await source.GetArtifactAsync(repository, cancellationToken).ConfigureAwait(false);
        }
        catch (HttpRequestException)
        {
            return null;
        }
    }

    /// <summary>
    /// Describes a repository's quantizations.
    /// </summary>
    /// <remarks>
    /// A split model is charged its whole size and named by its first shard. Only
    /// <c>-00001-of-NNNNN</c> carries the metadata, and counting one shard would under-report a
    /// large model by most of its weight.
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <returns>One entry per distinct quantization.</returns>
    private static List<IndexedQuantization> Describe(ModelArtifact artifact)
    {
        var inventory = ArtifactInventory.Build(artifact);
        var seenTags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var quantizations = new List<IndexedQuantization>();

        foreach (var file in inventory.PrimaryModels)
        {
            var tagSpan = GgufFileName.ReadQuantizationSpan(file.Path.AsSpan());
            if (tagSpan.IsEmpty)
            {
                continue;
            }

            var tag = tagSpan.ToString();
            if (seenTags.Contains(tag))
            {
                continue;
            }

            if (!inventory.TryResolveShards(file, requireModelFile: true, out var shards, out _))
            {
                continue;
            }

            seenTags.Add(tag);
            var size = 0L;
            foreach (var shard in shards)
            {
                size += shard.SizeBytes;
            }

            quantizations.Add(new IndexedQuantization(tag, file.Path, size));
        }

        return quantizations;
    }

    /// <summary>
    /// Reads the model's shape from the first bytes of one of its files.
    /// </summary>
    /// <remarks>
    /// <para>
    /// One header per model, not one per quantization: the block count, the embedding width and the
    /// head geometry are properties of the model, and what each quantization weighs is already known
    /// from the registry's file listing.
    /// </para>
    /// <para>
    /// The smallest quantization is chosen because the prefix is fetched over a range request and a
    /// range request against a smaller file is the same cost either way — but a smaller file is more
    /// likely to be served from cache, and never a shard.
    /// </para>
    /// <para>
    /// A model whose header cannot be read is recorded without fit facts rather than with guessed
    /// ones. The index says it does not know, and everything downstream says so too.
    /// </para>
    /// </remarks>
    /// <param name="source">The registry to read from.</param>
    /// <param name="artifact">The repository.</param>
    /// <param name="quantizations">The quantizations that were indexed.</param>
    /// <param name="cancellationToken">Cancels the read.</param>
    /// <returns>The model's shape, or null when it could not be read.</returns>
    private async Task<IndexedFit?> ReadFitAsync(
        IModelSource source,
        ModelArtifact artifact,
        List<IndexedQuantization> quantizations,
        CancellationToken cancellationToken)
    {
        if (_headers is null || _http is null || quantizations.Count == 0)
        {
            return null;
        }

        var smallest = quantizations.MinBy(q => q.SizeBytes)!;
        var uri = source.GetDownloadUri(artifact.Repository, artifact.Revision, smallest.File);

        foreach (var length in new[] { HeaderPrefixBytes, LargeHeaderPrefixBytes })
        {
            var prefix = await ReadBoundedPrefixAsync(_http, uri, length, cancellationToken)
                .ConfigureAwait(false);
            if (prefix is null)
            {
                return null;
            }

            if (_headers.Read(prefix) is { } fit)
            {
                return fit;
            }

            // A prefix shorter than asked for is the whole file, so a second, larger request would
            // fetch the same bytes and fail the same way.
            if (prefix.Length < length)
            {
                return null;
            }
        }

        return null;
    }

    /// <summary>
    /// Fetches at most <paramref name="maxBytes"/> of a remote file using
    /// <see cref="HttpCompletionOption.ResponseHeadersRead"/> so a server ignoring the Range header
    /// and returning HTTP 200 for a multi-gigabyte file cannot exhaust memory.
    /// </summary>
    internal static async Task<byte[]?> ReadBoundedPrefixAsync(
        HttpClient http,
        Uri uri,
        int maxBytes,
        CancellationToken cancellationToken)
    {
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            request.Headers.Range = new RangeHeaderValue(0, maxBytes - 1);

            using var response = await http
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                return null;
            }

            await using var stream = await response.Content
                .ReadAsStreamAsync(cancellationToken)
                .ConfigureAwait(false);

            var initialCapacity = response.Content.Headers.ContentLength is { } contentLength
                && contentLength >= 0
                && contentLength < maxBytes
                    ? (int)contentLength
                    : Math.Min(maxBytes, 64 * 1024);

            using var memory = new MemoryStream(initialCapacity);
            var chunkSize = Math.Min(maxBytes, 64 * 1024);
            var buffer = ArrayPool<byte>.Shared.Rent(chunkSize);
            try
            {
                var remaining = maxBytes;
                while (remaining > 0)
                {
                    var toRead = Math.Min(remaining, chunkSize);
                    var read = await stream
                        .ReadAsync(buffer.AsMemory(0, toRead), cancellationToken)
                        .ConfigureAwait(false);
                    if (read == 0)
                    {
                        break;
                    }

                    memory.Write(buffer, 0, read);
                    remaining -= read;
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }

            return memory.ToArray();
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            return null;
        }
    }

    /// <summary>How much of a file to fetch when reading its header.</summary>
    /// <remarks>
    /// Measured against five real models: 0.25, 1 and 4 MB failed for every one, and 16 MB succeeded
    /// for every one. The header is dominated by the tokenizer, which barely varies with parameter
    /// count.
    /// </remarks>
    private const int HeaderPrefixBytes = 16 * 1024 * 1024;

    /// <summary>How much to fetch on a second attempt, for an unusually large vocabulary.</summary>
    private const int LargeHeaderPrefixBytes = 64 * 1024 * 1024;

    private static int Compare((int, int, long, string) left, (int, int, long, string) right) =>
        Comparer<(int, int, long, string)>.Default.Compare(left, right);

    private static void Count(Dictionary<AdmissionRejection, int> rejections, AdmissionRejection rejection) =>
        rejections[rejection] = rejections.GetValueOrDefault(rejection) + 1;

    private static string Prefix(ModelSourceId source) => source switch
    {
        ModelSourceId.HuggingFace => "hf",
        ModelSourceId.ModelScope => "ms",
        _ => throw new ArgumentOutOfRangeException(nameof(source), source, "No prefix for this registry."),
    };
}
