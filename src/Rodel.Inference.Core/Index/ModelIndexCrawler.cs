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
    private readonly Dictionary<string, string?> _bases = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates a crawler over the given registries.</summary>
    /// <param name="sources">Registries to crawl.</param>
    /// <param name="filter">Admission rules; the default filter when omitted.</param>
    public ModelIndexCrawler(IReadOnlyList<IModelSource> sources, ModelAdmissionFilter? filter = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = sources;
        _filter = filter ?? new ModelAdmissionFilter();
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

                admitted[alias] = (
                    new IndexedModel(
                        alias,
                        Prefix(source.Id),
                        artifact.Repository,
                        chain[0],
                        artifact.License,
                        quantizations),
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
        string? current = baseModel;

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
        var quantizations = new List<IndexedQuantization>();

        foreach (var file in artifact.ModelFiles)
        {
            var shard = GgufFileName.ReadShard(file.Path);
            if (shard is { Index: > 1 })
            {
                continue;
            }

            var tag = GgufFileName.ReadQuantization(file.Path);
            if (tag is null
                || quantizations.Any(q => string.Equals(q.Tag, tag, StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }

            var size = shard is null
                ? file.SizeBytes
                : artifact.ModelFiles
                    .Where(f => GgufFileName.ReadShard(f.Path) is { } other
                        && string.Equals(other.Group, shard.Value.Group, StringComparison.OrdinalIgnoreCase))
                    .Sum(f => f.SizeBytes);

            quantizations.Add(new IndexedQuantization(tag, file.Path, size));
        }

        return quantizations;
    }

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
