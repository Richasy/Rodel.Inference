// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json.Serialization;

namespace Rodel.Inference.Core;

/// <summary>What role a stored file plays in a model.</summary>
/// <remarks>
/// There is no draft role. Speculative decoding pairs two models, and upstream decides whether a
/// pairing is valid by comparing two <em>loaded</em> models — see ADR 0027 — so a draft is not a
/// file belonging to a model in the way a projector is.
/// </remarks>
public enum ModelLayerRole
{
    /// <summary>The weights themselves.</summary>
    Model,

    /// <summary>A multimodal projector, loaded alongside the weights.</summary>
    Projector,
}

/// <summary>One file belonging to a stored model.</summary>
/// <param name="Role">What the file is for.</param>
/// <param name="Path">The file name as published by the registry.</param>
/// <param name="Digest">Local content digest, as <c>sha256:{hex}</c> — the store's CAS identity.</param>
/// <param name="SizeBytes">Size in bytes.</param>
public sealed record ModelLayer(ModelLayerRole Role, string Path, string Digest, long SizeBytes)
{
    /// <summary>
    /// The digest the source published for this file, recorded only when it differs from
    /// <see cref="Digest"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The store always addresses by SHA-256 (<see cref="Digest"/>). When the source's own digest is
    /// that same SHA-256 — an LFS file, or a ModelScope file — there is nothing to record and this is
    /// null. When the source verified the file by a different digest, such as a non-LFS file's Git
    /// blob SHA-1 (<c>sha1:{hex}</c>), that source digest is kept here as provenance: it is what the
    /// bytes were checked against at the TLS-authenticated source before they were re-hashed to the
    /// local SHA-256 (ADR 0012 update).
    /// </para>
    /// <para>
    /// Old manifests written before this field existed deserialize it as null, which is correct:
    /// every file they hold was addressed by the SHA-256 the source also published.
    /// </para>
    /// </remarks>
    [JsonPropertyName("sourceDigest")]
    public string? SourceDigest { get; init; }
}

/// <summary>
/// What a stored model name resolves to.
/// </summary>
/// <remarks>
/// <para>
/// A manifest is the mutable half of the store: it maps a name a user typed onto immutable content.
/// Everything needed to answer "what actually ran" is recorded here, because a registry tag can be
/// repointed upstream — a record keeping only the name cannot describe what was executed.
/// </para>
/// <para>
/// Provenance is not bookkeeping. Upstream project licences cover code, never model weights or
/// their acceptable-use terms, so the source, the immutable revision and the declared licence have
/// to survive alongside the bytes. See ADR 0001 D7.
/// </para>
/// </remarks>
public sealed record ModelManifest
{
    /// <summary>Whether this entry is an explicitly acquired draft-only model or head.</summary>
    [JsonPropertyName("draftOnly")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool IsDraft { get; init; }
    /// <summary>Schema version, so the layout can change without silently misreading old entries.</summary>
    [JsonPropertyName("schemaVersion")]
    public int SchemaVersion { get; init; } = 1;

    /// <summary>
    /// The on-disk shape the stored files take, and therefore which backend loads them.
    /// </summary>
    /// <remarks>
    /// Recorded rather than inferred from a file extension at load time: a directory of ONNX files
    /// and a GGUF file are not reliably distinguishable by inspection, and a wrong guess is a load
    /// failure with nothing pointing at the cause. A manifest written before this field existed has
    /// no <c>format</c> key, so it deserializes as <see cref="ModelArtifactFormat.Gguf"/> — which is
    /// what every such manifest is — and its behaviour is unchanged.
    /// </remarks>
    [JsonPropertyName("format")]
    public ModelArtifactFormat Format { get; init; } = ModelArtifactFormat.Gguf;

    /// <summary>
    /// For a directory-shaped model, the repository-relative directory presented as its root.
    /// </summary>
    /// <remarks>
    /// Every stored layer's <see cref="ModelLayer.Path"/> is a repository path, so a variant
    /// published under <c>cuda/cuda-int4-rtn-block-32/</c> has that prefix on each of its files.
    /// This records the prefix so the presentation can lay each file out relative to the root.
    /// </remarks>
    [JsonPropertyName("directoryRoot")]
    public string? DirectoryRoot { get; init; }

    /// <summary>Repository-relative variant root for an ONNX Runtime GenAI model.</summary>
    /// <remarks>
    /// Kept under its original serialized name so models pulled before directory presentation was
    /// generalized remain loadable without migration.
    /// </remarks>
    [JsonPropertyName("onnxRoot")]
    public string? OnnxRoot { get; init; }

    /// <summary>Backend-specific model family, when the runtime requires one explicitly.</summary>
    [JsonPropertyName("runtimeFamily")]
    public string? RuntimeFamily { get; init; }

    /// <summary>Which registry the model came from.</summary>
    [JsonPropertyName("source")]
    public required ModelSourceId Source { get; init; }

    /// <summary>Repository path, as <c>owner/name</c>.</summary>
    [JsonPropertyName("repository")]
    public required string Repository { get; init; }

    /// <summary>The immutable revision the files were taken from.</summary>
    [JsonPropertyName("revision")]
    public required string Revision { get; init; }

    /// <summary>The quantization this entry selected, when the repository offered several.</summary>
    [JsonPropertyName("quantization")]
    public string? Quantization { get; init; }

    /// <summary>The upstream original this was quantized from, when one was declared.</summary>
    [JsonPropertyName("baseModel")]
    public string? BaseModel { get; init; }

    /// <summary>The declared licence identifier.</summary>
    [JsonPropertyName("license")]
    public string? License { get; init; }

    /// <summary>Explicit acceptance recorded when a restricted model was acquired.</summary>
    [JsonPropertyName("licenseAcceptance")]
    public ModelLicenseAcceptance? LicenseAcceptance { get; init; }

    /// <summary>Immutable source and converter revisions for a derivative model.</summary>
    [JsonPropertyName("conversion")]
    public ModelConversionProvenance? Conversion { get; init; }

    /// <summary>When this entry was written.</summary>
    [JsonPropertyName("pulledAt")]
    public required DateTimeOffset PulledAt { get; init; }

    /// <summary>The files this model consists of.</summary>
    [JsonPropertyName("layers")]
    public required IReadOnlyList<ModelLayer> Layers { get; init; }

    /// <summary>Total size of all layers.</summary>
    [JsonIgnore]
    public long TotalSizeBytes => Layers.Sum(l => l.SizeBytes);

    /// <summary>The projector layer, when the model is multimodal.</summary>
    [JsonIgnore]
    public ModelLayer? ProjectorLayer => Layers.FirstOrDefault(l => l.Role is ModelLayerRole.Projector);

    /// <summary>
    /// Every weights layer, in the order they were fetched.
    /// </summary>
    /// <remarks>
    /// More than one means the model is published as a split GGUF. All of them have to be present
    /// before it can load: the first shard's header declares <c>split.count</c>, and the loader
    /// derives its siblings' names from the path it was given.
    /// </remarks>
    [JsonIgnore]
    public IReadOnlyList<ModelLayer> ModelLayers =>
        [.. Layers.Where(l => l.Role is ModelLayerRole.Model)];

    /// <summary>Whether the weights are published as several shards.</summary>
    [JsonIgnore]
    public bool IsSplit => Format == ModelArtifactFormat.Gguf && ModelLayers.Count > 1;

    /// <summary>Whether the stored files are laid out as an ONNX Runtime GenAI model directory.</summary>
    [JsonIgnore]
    public bool IsOnnxDirectory => Format == ModelArtifactFormat.OnnxGenAiDirectory;

    /// <summary>Whether the stored files are laid out as an audio.cpp model directory.</summary>
    [JsonIgnore]
    public bool IsAudioCppDirectory => Format == ModelArtifactFormat.AudioCppDirectory;

    /// <summary>Whether the backend consumes the model as a directory tree.</summary>
    [JsonIgnore]
    public bool IsDirectory => IsOnnxDirectory || IsAudioCppDirectory;

    [JsonIgnore]
    internal string? PresentationRoot => IsOnnxDirectory ? OnnxRoot : DirectoryRoot;

    /// <summary>
    /// The immutable identity of the complete model, as a SHA-256 digest.
    /// </summary>
    /// <remarks>
    /// A GGUF model already has one primary content digest. An ONNX model is a directory, so its
    /// identity is the digest of the complete sorted (relative path, local SHA-256) set used to name
    /// its presentation directory. Using its first small config file instead made <c>/ps</c> report
    /// the digest of <c>added_tokens.json</c> as though it identified 2.1 GB of model weights.
    /// </remarks>
    [JsonIgnore]
    public string ModelDigest => IsDirectory || IsDraft && IsSplit
        ? "sha256:" + ModelDirectory.ComputeIdentity(this)
        : GetModelLayer().Digest;

    /// <summary>The weights layer.</summary>
    /// <returns>The layer whose role is <see cref="ModelLayerRole.Model"/>.</returns>
    /// <exception cref="InvalidOperationException">The manifest has no weights layer.</exception>
    public ModelLayer GetModelLayer() =>
        Layers.FirstOrDefault(l => l.Role is ModelLayerRole.Model)
        ?? throw new InvalidOperationException($"Manifest for '{Repository}' has no model layer.");
}

/// <summary>Proof that acquisition was explicitly authorized under a model's terms.</summary>
/// <param name="License">Stable license identifier.</param>
/// <param name="Terms">Immutable URL of the terms accepted.</param>
/// <param name="AcceptedAt">When the caller accepted them.</param>
public sealed record ModelLicenseAcceptance(
    string License,
    string Terms,
    DateTimeOffset AcceptedAt);

/// <summary>Backend, package and governance metadata written with a model manifest.</summary>
public sealed record ModelPackageMetadata
{
    /// <summary>Keep this acquisition out of the normal inference model namespace.</summary>
    public bool IsDraft { get; init; }
    /// <summary>On-disk artifact shape.</summary>
    public ModelArtifactFormat Format { get; init; } = ModelArtifactFormat.Gguf;

    /// <summary>Repository-relative root for a directory package.</summary>
    public string? DirectoryRoot { get; init; }

    /// <summary>Backend-specific family.</summary>
    public string? RuntimeFamily { get; init; }

    /// <summary>Explicit license acceptance, when required.</summary>
    public ModelLicenseAcceptance? LicenseAcceptance { get; init; }

    /// <summary>Immutable conversion chain for a derivative model.</summary>
    public ModelConversionProvenance? Conversion { get; init; }
}

[JsonSourceGenerationOptions(WriteIndented = true, UseStringEnumConverter = true)]
[JsonSerializable(typeof(ModelManifest))]
internal sealed partial class ManifestJsonContext : JsonSerializerContext;
