// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Rodel.Inference;

// The client half of the OpenAI wire format: only the fields this package writes and reads.
//
// Deliberately a separate, minimal set from the daemon's own DTOs rather than a shared public
// contract. Those exist to be serialized, not to be compiled against, and publishing them would
// freeze wire shapes as API. What keeps the two halves honest is not a shared type but a test: the
// daemon's real renderer produces frames, this parser reads them, and the canonical events that
// come out must equal the ones that went in.

internal sealed class WireChatRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("messages")]
    public List<WireMessage> Messages { get; set; } = [];

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }

    [JsonPropertyName("stream_options")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public WireStreamOptions? StreamOptions { get; set; }

    [JsonPropertyName("temperature")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public float? TopP { get; set; }

    [JsonPropertyName("top_k")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? TopK { get; set; }

    [JsonPropertyName("repeat_penalty")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public float? RepeatPenalty { get; set; }

    [JsonPropertyName("frequency_penalty")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public float? FrequencyPenalty { get; set; }

    [JsonPropertyName("max_completion_tokens")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MaxCompletionTokens { get; set; }

    [JsonPropertyName("seed")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? Seed { get; set; }

    [JsonPropertyName("stop")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? Stop { get; set; }

    [JsonPropertyName("tools")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<WireTool>? Tools { get; set; }

    [JsonPropertyName("tool_choice")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonNode? ToolChoice { get; set; }

    [JsonPropertyName("response_format")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public WireResponseFormat? ResponseFormat { get; set; }

    [JsonPropertyName("grammar")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Grammar { get; set; }

    [JsonPropertyName("reasoning_effort")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningEffort { get; set; }

    [JsonPropertyName("reasoning_budget_tokens")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ReasoningBudgetTokens { get; set; }
}

internal sealed class WireStreamOptions
{
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; set; }
}

internal sealed class WireMessage
{
    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("role")]
    public string Role { get; set; } = string.Empty;

    [JsonPropertyName("content")]
    public WireContent Content { get; set; } = WireContent.FromText(string.Empty);

    [JsonPropertyName("tool_call_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ToolCallId { get; set; }

    [JsonPropertyName("tool_calls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<WireToolCall>? ToolCalls { get; set; }
}

internal sealed class WireTool
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "function";

    [JsonPropertyName("function")]
    public WireToolFunction Function { get; set; } = new();
}

internal sealed class WireToolFunction
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("description")]
    public string Description { get; set; } = string.Empty;

    /// <summary>The JSON Schema for the tool's arguments.</summary>
    /// <remarks>
    /// A <see cref="JsonNode"/> rather than a <see cref="System.Text.Json.JsonElement"/> because a
    /// node owns its own storage. An element is a window onto a <c>JsonDocument</c> that has to
    /// outlive every use of it, which is a lifetime problem with no upside here.
    /// </remarks>
    [JsonPropertyName("parameters")]
    public JsonNode? Parameters { get; set; }
}

internal sealed class WireResponseFormat
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "json_object";

    [JsonPropertyName("json_schema")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public WireJsonSchema? JsonSchema { get; set; }
}

internal sealed class WireJsonSchema
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "response";

    [JsonPropertyName("schema")]
    public JsonNode? Schema { get; set; }
}

internal sealed class WireChunk
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("created")]
    public long Created { get; set; }

    [JsonPropertyName("choices")]
    public List<WireChunkChoice>? Choices { get; set; }

    [JsonPropertyName("usage")]
    public WireUsage? Usage { get; set; }

    /// <summary>The daemon's timing block, which rides on the same trailing frame as the usage.</summary>
    [JsonPropertyName("timings")]
    public WireTimings? Timings { get; set; }

    /// <summary>Present only when the daemon reported a failure inside the stream.</summary>
    [JsonPropertyName("error")]
    public WireError? Error { get; set; }
}

internal sealed class WireChunkChoice
{
    [JsonPropertyName("delta")]
    public WireDelta? Delta { get; set; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class WireDelta
{
    [JsonPropertyName("role")]
    public string? Role { get; set; }

    [JsonPropertyName("content")]
    public string? Content { get; set; }

    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("tool_calls")]
    public List<WireToolCall>? ToolCalls { get; set; }
}

internal sealed class WireToolCall
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Id { get; set; }

    [JsonPropertyName("type")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Type { get; set; }

    [JsonPropertyName("function")]
    public WireToolCallFunction? Function { get; set; }
}

internal sealed class WireToolCallFunction
{
    [JsonPropertyName("name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; set; }

    [JsonPropertyName("arguments")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Arguments { get; set; }
}

internal sealed class WireUsage
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }

    /// <summary>Where the reused-prefix count lives on the OpenAI shape.</summary>
    [JsonPropertyName("prompt_tokens_details")]
    public WirePromptTokensDetails? PromptTokensDetails { get; set; }
}

internal sealed class WirePromptTokensDetails
{
    [JsonPropertyName("cached_tokens")]
    public int CachedTokens { get; set; }
}

/// <summary>
/// How long the daemon's worker took, read back into the canonical shape.
/// </summary>
/// <remarks>
/// Only the counts and the raw durations are read. The rates the daemon also publishes are derived
/// from exactly these numbers, so reading them would be a second source for one fact — and they are
/// the fields that can be absent when a duration was zero.
/// </remarks>
internal sealed class WireTimings
{
    [JsonPropertyName("draft_n")]
    public int? DraftTokens { get; set; }

    [JsonPropertyName("draft_n_accepted")]
    public int? AcceptedDraftTokens { get; set; }

    [JsonPropertyName("prompt_n")]
    public int? PromptTokens { get; set; }

    [JsonPropertyName("prompt_ms")]
    public double? PromptMilliseconds { get; set; }

    [JsonPropertyName("predicted_ms")]
    public double? PredictedMilliseconds { get; set; }
}

internal sealed class WireErrorEnvelope
{
    [JsonPropertyName("error")]
    public WireError? Error { get; set; }
}

internal sealed class WireError
{
    [JsonPropertyName("message")]
    public string? Message { get; set; }

    [JsonPropertyName("type")]
    public string? Type { get; set; }
}

internal sealed class WireEmbeddingsRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("input")]
    public List<string> Input { get; set; } = [];

    /// <summary>Always <c>float</c> from this client.</summary>
    /// <remarks>
    /// <c>base64</c> is supported by the daemon because the official OpenAI package sends it
    /// unconditionally, but nothing is gained by using it here: the saving is bandwidth on a
    /// loopback socket, and the cost is a second encoding to keep correct.
    /// </remarks>
    [JsonPropertyName("encoding_format")]
    public string EncodingFormat { get; set; } = "float";
}

internal sealed class WireEmbeddingsResponse
{
    [JsonPropertyName("data")]
    public List<WireEmbeddingItem>? Data { get; set; }

    [JsonPropertyName("usage")]
    public WireEmbeddingUsage? Usage { get; set; }
}

internal sealed class WireEmbeddingItem
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("embedding")]
    public float[]? Embedding { get; set; }
}

internal sealed class WireEmbeddingUsage
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

internal sealed class WireSpeechRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("input")]
    public string Input { get; set; } = string.Empty;

    [JsonPropertyName("voice")]
    public string? Voice { get; set; }

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("instructions")]
    public string? Instructions { get; set; }

    [JsonPropertyName("response_format")]
    public string ResponseFormat { get; set; } = "wav";

    [JsonPropertyName("seed")]
    public ulong? Seed { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; set; }

    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; set; }

    [JsonPropertyName("repetition_penalty")]
    public float? RepetitionPenalty { get; set; }

    [JsonPropertyName("voice_reference")]
    public WireSpeechVoiceReference? VoiceReference { get; set; }
}

internal sealed class WireSpeechVoiceReference
{
    [JsonPropertyName("data")]
    public string Data { get; set; } = string.Empty;

    [JsonPropertyName("media_type")]
    public string MediaType { get; set; } = string.Empty;

    [JsonPropertyName("transcript")]
    public string? Transcript { get; set; }
}

internal sealed class WireModelList
{
    [JsonPropertyName("data")]
    public List<WireModel?>? Data { get; set; }
}

internal sealed class WireModel
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("owned_by")]
    public string? OwnedBy { get; set; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.Never)]
[JsonSerializable(typeof(WireChatRequest))]
[JsonSerializable(typeof(WireChunk))]
[JsonSerializable(typeof(WireErrorEnvelope))]
[JsonSerializable(typeof(WireEmbeddingsRequest))]
[JsonSerializable(typeof(WireEmbeddingsResponse))]
[JsonSerializable(typeof(WireSpeechRequest))]
[JsonSerializable(typeof(WireModelList))]
internal sealed partial class ClientWireContext : JsonSerializerContext;
