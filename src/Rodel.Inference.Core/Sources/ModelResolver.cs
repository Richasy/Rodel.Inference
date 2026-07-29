namespace Rodel.Inference.Core;

/// <summary>
/// Resolves a model reference to a repository and a specific quantization file.
/// </summary>
/// <remarks>
/// <para>
/// Resolution never depends on a curated catalogue, and <b>only a qualified reference resolves at
/// all</b>. A short name is a discovery aid rather than an address: it is whatever one crawl of a
/// third-party registry concluded, and it can name a different repository after the next refresh.
/// Nothing that runs a model is allowed to depend on that. See ADR 0002 D3.
/// </para>
/// <para>
/// This is the arrangement RamaLama reaches from the same position — it does not host models
/// either, and <c>transports/transport_factory.py</c> ends in a hard error for a name that is
/// neither an alias nor prefixed with a transport. Their own <c>shortnames.conf</c> is the reason
/// to go further and refuse aliases outright: its header calls the TheBloke repositories "legacy
/// and may be outdated" while <c>codellama</c> and <c>llama2</c> still point at them.
/// </para>
/// </remarks>
public sealed class ModelResolver
{
    /// <summary>
    /// Quantizations in descending preference, used when the caller names none.
    /// </summary>
    /// <remarks>
    /// Ordered by the quality-per-byte tradeoff the llama.cpp community has settled on rather than
    /// by size alone: Q4_K_M is the usual default, and the IQ variants are preferred over the
    /// legacy Q4_0/Q5_0 formats at comparable size.
    /// </remarks>
    private static readonly string[] PreferredQuantizations =
    [
        "Q4_K_M", "Q4_K_S", "IQ4_NL", "IQ4_XS", "Q5_K_M", "Q5_K_S",
        "Q6_K", "Q8_0", "Q3_K_M", "IQ3_M", "Q4_0",
    ];

    private readonly IReadOnlyList<IModelSource> _sources;

    /// <summary>Creates a resolver.</summary>
    /// <param name="sources">Registries to resolve against, in preference order.</param>
    public ModelResolver(IReadOnlyList<IModelSource> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = sources;
    }

    /// <summary>
    /// Resolves a reference to a repository and the file to fetch.
    /// </summary>
    /// <remarks>
    /// A short name is refused rather than expanded. The refusal is a distinct outcome from a null
    /// return, which means the repository was not found in any registry: collapsing the two would
    /// tell somebody who typed a name the index does not carry that their repository does not
    /// exist.
    /// </remarks>
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, or null when the repository could not be found.</returns>
    /// <exception cref="InvalidOperationException">The reference is a short name.</exception>
    public async ValueTask<ModelResolution?> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (!reference.IsQualified)
        {
            throw new InvalidOperationException(
                $"'{reference}' is a short name, and short names are not executable. Name a "
                + "repository directly, as in hf:owner/repository:QUANT, or find one with "
                + $"'rin search {reference.Name}'.");
        }

        foreach (var source in SelectSources(reference.Source))
        {
            var artifact = await source.GetArtifactAsync(reference.Name, cancellationToken).ConfigureAwait(false);
            if (artifact is null)
            {
                continue;
            }

            var file = SelectFile(artifact, reference.Tag);
            if (file is null)
            {
                // The repository exists and the quantization does not. Substituting a different one
                // would hand back weights the caller did not ask for, so this names what is there
                // instead — llama.cpp answers the same situation by listing the repository's GGUF
                // files (common/download.cpp, list_available_gguf_files).
                if (reference.Tag is { } requested)
                {
                    var available = ListQuantizations(artifact);
                    throw new InvalidOperationException(
                        $"'{artifact.Repository}' publishes no '{requested}' quantization. "
                        + (available.Count > 0
                            ? $"It has: {string.Join(", ", available)}."
                            : "It publishes no GGUF model file."));
                }

                continue;
            }

            var projector = artifact.Files.FirstOrDefault(f => f.IsProjector);
            return new ModelResolution(source, artifact, file, SelectShards(artifact, file), projector);
        }

        return null;
    }

    /// <summary>
    /// Collects every shard of a split model, in order.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A split model is only loadable when all of its shards are present: the first one's header
    /// declares <c>split.count</c> and the loader rebuilds the rest of the names from it
    /// (<c>src/llama-model-loader.cpp:82</c>). Fetching the first alone produces a model that
    /// downloads cleanly, verifies cleanly and then fails at load time — which is the shape of
    /// ollama <see href="https://github.com/ollama/ollama/issues/5245">#5245</see>, its most
    /// requested import gap at 206 reactions.
    /// </para>
    /// <para>
    /// The count comes from the file names rather than from the header, so it needs no download.
    /// A mismatch between the names and the header is caught by the loader itself, which compares
    /// them and refuses.
    /// </para>
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <param name="primary">The file chosen for the requested quantization.</param>
    /// <returns>Every shard in index order, or just <paramref name="primary"/> when not split.</returns>
    public static IReadOnlyList<ModelFile> SelectShards(ModelArtifact artifact, ModelFile primary)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(primary);

        if (GgufFileName.ReadShard(primary.Path) is not { } shard)
        {
            return [primary];
        }

        return [.. artifact.ModelFiles
            .Select(file => (File: file, Shard: GgufFileName.ReadShard(file.Path)))
            .Where(entry => entry.Shard is { } other
                && string.Equals(other.Group, shard.Group, StringComparison.OrdinalIgnoreCase)
                && other.Count == shard.Count)
            .OrderBy(entry => entry.Shard!.Value.Index)
            .Select(entry => entry.File)];
    }

    /// <summary>
    /// Picks the quantization file to fetch.
    /// </summary>
    /// <remarks>
    /// A requested quantization is matched against the one the file name declares, not as a
    /// substring of the path. A substring match means <c>Q4_K</c> silently selects <c>Q4_K_M</c>,
    /// and a caller who asked for a specific quantization and got a different one has no way to
    /// tell. llama.cpp is stricter than a substring for the same reason — its pattern is
    /// <c>tag + "[.-]"</c>, requiring a separator (<c>common/download.cpp</c>,
    /// <c>find_best_model</c>) — and when nothing matches it lists what the repository does hold
    /// rather than substituting something.
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <param name="requested">The quantization the caller asked for, if any.</param>
    /// <returns>The chosen file, or null when nothing matched.</returns>
    public static ModelFile? SelectFile(ModelArtifact artifact, string? requested)
    {
        ArgumentNullException.ThrowIfNull(artifact);

        // A multi-part model is published as name-00001-of-00006.gguf; only the first shard carries
        // the metadata, so handing back any other one gives the caller the middle of a model.
        var candidates = artifact.ModelFiles
            .Where(f => !GgufFileName.IsTrailingShard(f.Path))
            .ToList();

        if (candidates.Count == 0)
        {
            return null;
        }

        if (requested is not null)
        {
            return candidates.FirstOrDefault(f => string.Equals(
                GgufFileName.ReadQuantization(f.Path),
                requested,
                StringComparison.OrdinalIgnoreCase));
        }

        foreach (var quantization in PreferredQuantizations)
        {
            var match = candidates.FirstOrDefault(f => string.Equals(
                GgufFileName.ReadQuantization(f.Path),
                quantization,
                StringComparison.OrdinalIgnoreCase));

            if (match is not null)
            {
                return match;
            }
        }

        return candidates.MinBy(f => f.SizeBytes);
    }

    /// <summary>
    /// Lists the quantizations a repository publishes, for an error that names the alternatives.
    /// </summary>
    /// <param name="artifact">The repository.</param>
    /// <returns>Quantization names, in the order the registry listed them.</returns>
    public static IReadOnlyList<string> ListQuantizations(ModelArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);

        return artifact.ModelFiles
            .Where(f => !GgufFileName.IsTrailingShard(f.Path))
            .Select(f => GgufFileName.ReadQuantization(f.Path))
            .OfType<string>()
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    private IEnumerable<IModelSource> SelectSources(ModelSourceId requested) =>
        requested is ModelSourceId.Auto
            ? _sources
            : _sources.Where(s => s.Id == requested);
}

/// <summary>What a model reference resolved to.</summary>
/// <param name="Source">The registry it was found in.</param>
/// <param name="Artifact">The repository.</param>
/// <param name="File">The weights file to fetch, or the first shard of a split model.</param>
/// <param name="Shards">
/// Every shard of the model, in order. One entry for a single-file model.
/// </param>
/// <param name="Projector">The projector to fetch alongside, when the model is multimodal.</param>
public sealed record ModelResolution(
    IModelSource Source,
    ModelArtifact Artifact,
    ModelFile File,
    IReadOnlyList<ModelFile> Shards,
    ModelFile? Projector)
{
    /// <summary>Total size of every file that has to be fetched.</summary>
    public long TotalSizeBytes => Shards.Sum(s => s.SizeBytes) + (Projector?.SizeBytes ?? 0);

    /// <summary>Whether the weights are published as several shards.</summary>
    public bool IsSplit => Shards.Count > 1;
}
