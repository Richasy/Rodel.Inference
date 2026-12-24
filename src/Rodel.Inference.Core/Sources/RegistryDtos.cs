// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json.Serialization;

namespace Rodel.Inference.Core;

// Wire shapes for the registry APIs. These mirror the JSON exactly and are never exposed; the
// sources translate them into the source-neutral ModelArtifact.

internal sealed class HuggingFaceModelDto
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("sha")]
    public string? Sha { get; set; }

    [JsonPropertyName("downloads")]
    public long Downloads { get; set; }

    [JsonPropertyName("tags")]
    public List<string>? Tags { get; set; }

    [JsonPropertyName("cardData")]
    public HuggingFaceCardDataDto? CardData { get; set; }
}

internal sealed class HuggingFaceCardDataDto
{
    // base_model is a string for a single base and an array for a merge, so it is read untyped and
    // normalized by the source.
    [JsonPropertyName("base_model")]
    public System.Text.Json.JsonElement BaseModel { get; set; }

    [JsonPropertyName("license")]
    public string? License { get; set; }
}

internal sealed class HuggingFaceTreeEntryDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("path")]
    public string? Path { get; set; }

    [JsonPropertyName("size")]
    public long Size { get; set; }

    // The ordinary Git blob object id (SHA-1) of the entry. Present for every file; it is the
    // content digest for a non-LFS file, and the pointer file's id (not the content) for an LFS one,
    // which is why an LFS entry's lfs.oid is preferred when present.
    [JsonPropertyName("oid")]
    public string? Oid { get; set; }

    [JsonPropertyName("lfs")]
    public HuggingFaceLfsDto? Lfs { get; set; }
}

internal sealed class HuggingFaceLfsDto
{
    // For an LFS-backed file this is the sha256 of the content, which is what the store verifies
    // against and what makes a blob identical across registries.
    [JsonPropertyName("oid")]
    public string? Oid { get; set; }

    [JsonPropertyName("size")]
    public long Size { get; set; }
}

internal sealed class ModelScopeEnvelopeDto<T>
{
    [JsonPropertyName("Code")]
    public int Code { get; set; }

    [JsonPropertyName("Data")]
    public T? Data { get; set; }
}

internal sealed class ModelScopeModelDto
{
    [JsonPropertyName("Name")]
    public string? Name { get; set; }

    [JsonPropertyName("Path")]
    public string? Path { get; set; }

    // The single-model endpoint answers with a string here while the listing endpoint answers with
    // an array of them, so the shape has to be read rather than declared. Declared non-nullable
    // because Nullable<JsonElement> has no serialization metadata (SYSLIB1030); an absent value
    // arrives as JsonValueKind.Undefined.
    [JsonPropertyName("BaseModel")]
    public System.Text.Json.JsonElement BaseModel { get; set; }

    [JsonPropertyName("BaseModelRelation")]
    public string? BaseModelRelation { get; set; }

    [JsonPropertyName("License")]
    public string? License { get; set; }

    [JsonPropertyName("Downloads")]
    public long Downloads { get; set; }

    [JsonPropertyName("Revision")]
    public string? Revision { get; set; }
}

internal sealed class ModelScopeFilesDto
{
    [JsonPropertyName("Files")]
    public List<ModelScopeFileDto>? Files { get; set; }

    [JsonPropertyName("LatestCommitter")]
    public ModelScopeCommitterDto? LatestCommitter { get; set; }
}

internal sealed class ModelScopeCommitterDto
{
    [JsonPropertyName("Id")]
    public string? Id { get; set; }

    [JsonPropertyName("ShortId")]
    public string? ShortId { get; set; }
}

internal sealed class ModelScopeFileDto
{
    [JsonPropertyName("Name")]
    public string? Name { get; set; }

    [JsonPropertyName("Path")]
    public string? Path { get; set; }

    [JsonPropertyName("Size")]
    public long Size { get; set; }

    [JsonPropertyName("Sha256")]
    public string? Sha256 { get; set; }

    [JsonPropertyName("Revision")]
    public string? Revision { get; set; }

    [JsonPropertyName("Type")]
    public string? Type { get; set; }
}

internal sealed class ModelScopeSearchDataDto
{
    [JsonPropertyName("Models")]
    public List<ModelScopeModelDto>? Models { get; set; }

    [JsonPropertyName("TotalCount")]
    public int TotalCount { get; set; }
}

internal sealed class ModelScopeSearchRequestDto
{
    [JsonPropertyName("PageSize")]
    public int PageSize { get; set; }

    [JsonPropertyName("PageNumber")]
    public int PageNumber { get; set; }

    [JsonPropertyName("Name")]
    public string? Name { get; set; }

    [JsonPropertyName("SortBy")]
    public string? SortBy { get; set; }
}

/// <summary>
/// Serializer context for the registry wire shapes.
/// </summary>
/// <remarks>
/// Source generation rather than reflection is mandatory: the Server publishes with NativeAOT, so a
/// reflection-based serializer would fail at run time on a trimmed binary.
/// </remarks>
[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(HuggingFaceModelDto))]
[JsonSerializable(typeof(List<HuggingFaceTreeEntryDto>))]
[JsonSerializable(typeof(List<HuggingFaceModelDto>))]
[JsonSerializable(typeof(ModelScopeEnvelopeDto<ModelScopeModelDto>))]
[JsonSerializable(typeof(ModelScopeEnvelopeDto<ModelScopeFilesDto>))]
[JsonSerializable(typeof(ModelScopeEnvelopeDto<ModelScopeSearchDataDto>))]
[JsonSerializable(typeof(ModelScopeSearchRequestDto))]
internal sealed partial class RegistryJsonContext : JsonSerializerContext;
