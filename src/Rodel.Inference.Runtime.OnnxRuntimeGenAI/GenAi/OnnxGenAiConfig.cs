using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The parts of a <c>genai_config.json</c> this backend reads, as source-generated DTOs.
/// </summary>
/// <remarks>
/// <para>
/// <b>Source-generated, never reflection.</b> The control plane reads this file to inspect a model
/// without loading native code, and the executable publishes with NativeAOT, so the reflection-based
/// serializer is rejected at build time. Only the fields the inspector and the estimator need are
/// modelled; the file carries far more, and modelling all of it would be surface to keep correct for
/// no gain.
/// </para>
/// <para>
/// The geometry lives under <c>model.decoder</c> and the identity under <c>model</c>, matching the
/// layout ONNX Runtime GenAI writes and reads (verified against the upstream <c>config.cpp</c> and
/// the sample configs in that repository).
/// </para>
/// </remarks>
internal sealed class OnnxGenAiConfigDto
{
    [JsonPropertyName("model")]
    public OnnxGenAiModelDto? Model { get; set; }

    [JsonPropertyName("search")]
    public OnnxGenAiSearchDto? Search { get; set; }
}

internal sealed class OnnxGenAiModelDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("context_length")]
    public int? ContextLength { get; set; }

    [JsonPropertyName("vocab_size")]
    public int? VocabSize { get; set; }

    [JsonPropertyName("decoder")]
    public OnnxGenAiDecoderDto? Decoder { get; set; }

    // Presence of these blocks is what makes a model multimodal. They are read only to refuse a
    // capability this backend has not implemented, never to claim one - so a bare marker is enough.
    [JsonPropertyName("vision")]
    public JsonElement? Vision { get; set; }

    [JsonPropertyName("speech")]
    public JsonElement? Speech { get; set; }

    [JsonPropertyName("audio")]
    public JsonElement? Audio { get; set; }
}

internal sealed class OnnxGenAiDecoderDto
{
    [JsonPropertyName("filename")]
    public string? Filename { get; set; }

    [JsonPropertyName("head_size")]
    public int? HeadSize { get; set; }

    [JsonPropertyName("hidden_size")]
    public int? HiddenSize { get; set; }

    [JsonPropertyName("num_attention_heads")]
    public int? NumAttentionHeads { get; set; }

    [JsonPropertyName("num_hidden_layers")]
    public int? NumHiddenLayers { get; set; }

    [JsonPropertyName("num_key_value_heads")]
    public int? NumKeyValueHeads { get; set; }
}

internal sealed class OnnxGenAiSearchDto
{
    [JsonPropertyName("max_length")]
    public int? MaxLength { get; set; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OnnxGenAiConfigDto))]
internal sealed partial class OnnxGenAiConfigJsonContext : JsonSerializerContext;
