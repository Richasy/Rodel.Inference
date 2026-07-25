namespace Rodel.Inference.Core;

/// <summary>
/// How a repository relates to the model it declares as its base.
/// </summary>
/// <remarks>
/// This distinction is what admission to the recommendation pool turns on: only a faithful
/// quantization preserves the upstream weights' behaviour. See ADR 0002 D1.
/// </remarks>
public enum ModelRelation
{
    /// <summary>No base model is declared. For an original model this means it is terminal.</summary>
    None,

    /// <summary>A quantization of the base model, preserving its behaviour.</summary>
    Quantized,

    /// <summary>A fine-tune of the base model.</summary>
    FineTune,

    /// <summary>A LoRA or similar adapter over the base model.</summary>
    Adapter,

    /// <summary>A merge of several models.</summary>
    Merge,

    /// <summary>A base is declared but the relation could not be determined.</summary>
    Unknown,
}

/// <summary>One file in a registry repository.</summary>
/// <param name="Path">Path within the repository.</param>
/// <param name="SizeBytes">Size in bytes.</param>
/// <param name="Sha256">
/// Content digest as lowercase hex, when the registry publishes one. Both supported registries do,
/// and they agree: the same GGUF has the same digest from either, which is what lets the
/// content-addressed store deduplicate across sources.
/// </param>
public sealed record ModelFile(string Path, long SizeBytes, string? Sha256)
{
    /// <summary>Whether this file is a GGUF artifact.</summary>
    public bool IsGguf => Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Whether this file is a multimodal projector, which loads alongside a text model rather than
    /// being a model in its own right.
    /// </summary>
    public bool IsProjector =>
        IsGguf && System.IO.Path.GetFileName(Path).StartsWith("mmproj", StringComparison.OrdinalIgnoreCase);
}

/// <summary>
/// A registry repository, described in terms that do not depend on which registry it came from.
/// </summary>
/// <param name="Source">The registry this description came from.</param>
/// <param name="Repository">Repository path, as <c>owner/name</c>.</param>
/// <param name="Revision">
/// The immutable commit the description was read at. Recorded with every stored model because a tag
/// can be repointed upstream, so a name alone cannot describe what actually ran.
/// </param>
/// <param name="BaseModel">The declared base repository, or null when this model is terminal.</param>
/// <param name="Relation">How this repository relates to <paramref name="BaseModel"/>.</param>
/// <param name="License">Declared licence identifier, when the registry exposes one.</param>
/// <param name="Downloads">Download count, used only as a tie-breaker between admitted candidates.</param>
/// <param name="Files">Files in the repository.</param>
public sealed record ModelArtifact(
    ModelSourceId Source,
    string Repository,
    string Revision,
    string? BaseModel,
    ModelRelation Relation,
    string? License,
    long Downloads,
    IReadOnlyList<ModelFile> Files)
{
    /// <summary>Whether this repository is terminal, meaning it declares no base of its own.</summary>
    public bool IsTerminal => string.IsNullOrEmpty(BaseModel);

    /// <summary>GGUF files that are models rather than projectors.</summary>
    public IEnumerable<ModelFile> ModelFiles => Files.Where(f => f.IsGguf && !f.IsProjector);
}

/// <summary>A repository returned from a registry search.</summary>
/// <param name="Source">The registry.</param>
/// <param name="Repository">Repository path, as <c>owner/name</c>.</param>
/// <param name="Downloads">Download count.</param>
public sealed record ModelSearchResult(ModelSourceId Source, string Repository, long Downloads);
