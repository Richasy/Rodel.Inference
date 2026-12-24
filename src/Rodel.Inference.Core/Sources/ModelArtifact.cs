// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
/// Content digest as lowercase hex, when the registry publishes one for the file's content. A
/// Hugging Face LFS-backed file reports it as <c>lfs.oid</c>, and ModelScope reports it directly;
/// the same content therefore lands on the same blob from either, which is what lets the
/// content-addressed store deduplicate across sources.
/// </param>
public sealed record ModelFile(string Path, long SizeBytes, string? Sha256)
{
    /// <summary>
    /// The ordinary Git blob object id (SHA-1) of a non-LFS file, as lowercase hex, when the
    /// registry publishes one instead of a content SHA-256.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A GGUF weights file is always LFS-backed, so it carries a <see cref="Sha256"/>. The small
    /// files an ONNX Runtime GenAI variant is made of — <c>genai_config.json</c>,
    /// <c>tokenizer.json</c>, the tokenizer model, the inert <c>.py</c> — are ordinary Git blobs,
    /// and Hugging Face publishes only their Git object id (<c>oid</c>), which is
    /// <c>SHA1("blob {size}\0" + bytes)</c>. That is a real content digest taken over the immutable
    /// commit tree, so it is verifiable; it is simply not the SHA-256 the store addresses by.
    /// </para>
    /// <para>
    /// A SHA-1 never becomes a blob path. The file is verified against this at its source and then
    /// re-hashed to SHA-256, under which it is stored — so the store's addressing stays SHA-256
    /// throughout while the source provenance is still recorded (ADR 0012 update).
    /// </para>
    /// </remarks>
    public string? Sha1 { get; init; }

    /// <summary>Whether the registry published any verifiable digest for this file.</summary>
    public bool HasDigest => Sha256 is { Length: > 0 } || Sha1 is { Length: > 0 };

    /// <summary>
    /// Auxiliary GGUF artifacts that are published beside a model but are not one.
    /// </summary>
    /// <remarks>
    /// Upstream's list, from <c>gguf_filename_is_model</c> in <c>common/download.cpp</c>. Each names
    /// something that loads <em>with</em> a model or was used to build it: a multimodal projector,
    /// importance-matrix calibration data, and the draft weights for the three speculative-decoding
    /// schemes.
    /// </remarks>
    private static readonly string[] AuxiliaryMarkers =
        ["mmproj", "imatrix", "mtp-", "eagle3-", "dflash-", "dflash2-", "dspark-", "lilicorr-"];

    /// <summary>Whether this file is a GGUF artifact.</summary>
    public bool IsGguf => Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Whether this file is a multimodal projector, which loads alongside a text model rather than
    /// being a model in its own right.
    /// </summary>
    public bool IsProjector =>
        IsGguf && FileNameSpan.Contains("mmproj", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Whether this file is a model rather than something published beside one.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Matched on the file name only, after any directory, exactly as upstream does — and a
    /// <em>contains</em> rather than a prefix, because publishers put these in subdirectories and
    /// prefix them inconsistently.
    /// </para>
    /// <para>
    /// Measured while first building the index: <c>unsloth/gemma-4-12b-it-GGUF</c> ships
    /// <c>MTP/mtp-gemma-4-12b-it-Q8_0.gguf</c>, 465 MB of draft weights. Read as a model it becomes
    /// the repository's <c>Q8_0</c> and hides the real 13 GB file, so asking for that quantization
    /// would have downloaded something that is not the model at all.
    /// </para>
    /// </remarks>
    public bool IsModel
    {
        get
        {
            if (!IsGguf)
            {
                return false;
            }

            var fileName = FileNameSpan;
            foreach (var marker in AuxiliaryMarkers)
            {
                if (fileName.Contains(marker, StringComparison.OrdinalIgnoreCase))
                {
                    return false;
                }
            }

            return true;
        }
    }

    internal ReadOnlySpan<char> FileNameSpan
    {
        get
        {
            var span = Path.AsSpan();
            var slash = span.LastIndexOfAny('/', '\\');
            return slash < 0 ? span : span[(slash + 1)..];
        }
    }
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

    /// <summary>GGUF files that are models rather than something published beside one.</summary>
    public IEnumerable<ModelFile> ModelFiles => Files.Where(f => f.IsModel);
}

/// <summary>A repository returned from a registry search.</summary>
/// <param name="Source">The registry.</param>
/// <param name="Repository">Repository path, as <c>owner/name</c>.</param>
/// <param name="Downloads">Download count.</param>
public sealed record ModelSearchResult(ModelSourceId Source, string Repository, long Downloads);

/// <summary>
/// A repository as it appears in a registry listing, before its files have been read.
/// </summary>
/// <remarks>
/// Carries exactly what a crawl needs to reject a candidate without a second request. The
/// structural filter turns on the declared relation and the two names, all three of which a
/// listing already provides, so paying for a file listing before deciding would multiply the
/// crawl's request count by the fraction that is rejected — which is most of it.
/// </remarks>
/// <param name="Source">The registry.</param>
/// <param name="Repository">Repository path, as <c>owner/name</c>.</param>
/// <param name="Downloads">Download count.</param>
/// <param name="BaseModel">The declared base repository, or null when none is declared.</param>
/// <param name="Relation">How this repository relates to <paramref name="BaseModel"/>.</param>
public sealed record ModelListing(
    ModelSourceId Source,
    string Repository,
    long Downloads,
    string? BaseModel,
    ModelRelation Relation);
