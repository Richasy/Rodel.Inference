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
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, or null when the repository could not be found.</returns>
    /// <exception cref="InvalidOperationException">The reference is an unqualified alias.</exception>
    public async ValueTask<ModelResolution?> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (!reference.IsQualified)
        {
            // The alias layer needs the model index, which is not built yet. Failing clearly beats
            // guessing at a repository name on the user's behalf.
            throw new InvalidOperationException(
                $"'{reference.Name}' is a short alias. Until the model index ships, use a fully "
                + $"qualified reference such as hf:owner/repository:QUANT.");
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
                continue;
            }

            var projector = artifact.Files.FirstOrDefault(f => f.IsProjector);
            return new ModelResolution(source, artifact, file, projector);
        }

        return null;
    }

    /// <summary>
    /// Picks the quantization file to fetch.
    /// </summary>
    /// <param name="artifact">The repository.</param>
    /// <param name="requested">The quantization the caller asked for, if any.</param>
    /// <returns>The chosen file, or null when nothing matched.</returns>
    public static ModelFile? SelectFile(ModelArtifact artifact, string? requested)
    {
        ArgumentNullException.ThrowIfNull(artifact);

        var candidates = artifact.ModelFiles.ToList();
        if (candidates.Count == 0)
        {
            return null;
        }

        if (requested is not null)
        {
            // A multi-part model is published as name-00001-of-00006.gguf; matching the first shard
            // rather than any shard keeps the caller from being handed the middle of a model.
            return candidates.FirstOrDefault(f =>
                f.Path.Contains(requested, StringComparison.OrdinalIgnoreCase)
                && !IsLaterShard(f.Path));
        }

        foreach (var quantization in PreferredQuantizations)
        {
            var match = candidates.FirstOrDefault(f =>
                f.Path.Contains(quantization, StringComparison.OrdinalIgnoreCase)
                && !IsLaterShard(f.Path));

            if (match is not null)
            {
                return match;
            }
        }

        return candidates.Where(f => !IsLaterShard(f.Path)).MinBy(f => f.SizeBytes);
    }

    private static bool IsLaterShard(string path) =>
        path.Contains("-of-", StringComparison.OrdinalIgnoreCase)
        && !path.Contains("00001-of-", StringComparison.OrdinalIgnoreCase);

    private IEnumerable<IModelSource> SelectSources(ModelSourceId requested) =>
        requested is ModelSourceId.Auto
            ? _sources
            : _sources.Where(s => s.Id == requested);
}

/// <summary>What a model reference resolved to.</summary>
/// <param name="Source">The registry it was found in.</param>
/// <param name="Artifact">The repository.</param>
/// <param name="File">The weights file to fetch.</param>
/// <param name="Projector">The projector to fetch alongside, when the model is multimodal.</param>
public sealed record ModelResolution(
    IModelSource Source,
    ModelArtifact Artifact,
    ModelFile File,
    ModelFile? Projector);
