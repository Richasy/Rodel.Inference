namespace Rodel.Inference.Core;

/// <summary>
/// Resolves a model reference to a repository and a specific quantization file.
/// </summary>
/// <remarks>
/// <para>
/// Resolution never depends on a curated catalogue. A qualified reference names a repository
/// directly and is looked up as given; only the quantization choice applies any preference, and
/// that choice is between files of the same weights. See ADR 0002 D3.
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
    private readonly ModelIndex _index;

    /// <summary>Creates a resolver.</summary>
    /// <param name="sources">Registries to resolve against, in preference order.</param>
    /// <param name="index">
    /// The index used to resolve short aliases. Omitted, only qualified references resolve.
    /// </param>
    public ModelResolver(IReadOnlyList<IModelSource> sources, ModelIndex? index = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = sources;
        _index = index ?? ModelIndex.Empty;
    }

    /// <summary>
    /// Rewrites an alias into the qualified reference it names.
    /// </summary>
    /// <remarks>
    /// <para>
    /// An alias names a model, and the tag after it is a quantization — exactly as it is on a
    /// qualified reference. One meaning for one symbol is why there is no third segment and no
    /// separate quantization option: ollama's <c>:4b</c> denotes a size variant whose quantization
    /// its library team chose, which is why a user cannot tell what they are about to download
    /// without inspecting the result afterwards.
    /// </para>
    /// <para>
    /// Failing names the alternatives. llama.cpp lists a repository's GGUF files when a requested
    /// quantization is absent (<c>download.cpp</c>, <c>list_available_gguf_files</c>), and that is
    /// the difference between a dead end and a next step.
    /// </para>
    /// </remarks>
    /// <param name="reference">The reference to expand.</param>
    /// <returns>The qualified reference, or the original when it was already qualified.</returns>
    /// <exception cref="InvalidOperationException">The alias is not in the index.</exception>
    public ModelReference Expand(ModelReference reference)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (reference.IsQualified)
        {
            return reference;
        }

        var model = _index.Find(reference.Name)
            ?? throw new InvalidOperationException(Explain(reference.Name));

        return ModelReference.Parse(
            reference.Tag is null
                ? $"{model.Source}:{model.Repository}"
                : $"{model.Source}:{model.Repository}:{reference.Tag}");
    }

    /// <summary>Explains an alias that did not resolve, and what to try instead.</summary>
    /// <param name="alias">The alias as written.</param>
    /// <returns>The message.</returns>
    private string Explain(string alias)
    {
        if (_index.Models.Count == 0)
        {
            return $"'{alias}' is a short name and no model index is available. Refresh it with "
                + "'rin index refresh', or name a repository directly, as in "
                + "hf:owner/repository:QUANT.";
        }

        var near = _index.Models
            .Where(m => m.Alias.StartsWith(alias, StringComparison.OrdinalIgnoreCase)
                || m.Alias.Contains(alias, StringComparison.OrdinalIgnoreCase))
            .Select(m => m.Alias)
            .Take(5)
            .ToList();

        return near.Count > 0
            ? $"'{alias}' is not in the model index. Did you mean: {string.Join(", ", near)}?"
            : $"'{alias}' is not in the model index. Search it with 'rin search {alias}', or name a "
                + "repository directly, as in hf:owner/repository:QUANT.";
    }

    /// <summary>
    /// Resolves a reference to a repository and the file to fetch.
    /// </summary>
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, or null when the repository could not be found.</returns>
    /// <exception cref="InvalidOperationException">The reference is an alias the index does not hold.</exception>
    public async ValueTask<ModelResolution?> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        var qualified = Expand(reference);

        foreach (var source in SelectSources(qualified.Source))
        {
            var artifact = await source.GetArtifactAsync(qualified.Name, cancellationToken).ConfigureAwait(false);
            if (artifact is null)
            {
                continue;
            }

            var file = SelectFile(artifact, qualified.Tag);
            if (file is null)
            {
                // The repository exists and the quantization does not. Substituting a different one
                // would hand back weights the caller did not ask for, so this names what is there
                // instead — llama.cpp answers the same situation by listing the repository's GGUF
                // files (common/download.cpp, list_available_gguf_files).
                if (qualified.Tag is { } requested)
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
