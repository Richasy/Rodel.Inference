// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Server;

// The wire shapes of the Anthropic Messages API, transcribed from the published specification
// rather than from another implementation, because the two upstream implementations this project
// reads disagree with the specification in opposite directions. Field order follows the documented
// examples so a snapshot reads like the documentation it was taken from.

/// <summary>An incoming Anthropic Messages request.</summary>
internal sealed class AnthropicMessagesRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("messages")]
    public List<AnthropicRequestMessageDto>? Messages { get; set; }

    /// <summary>
    /// The system prompt, as a string or an array of text blocks.
    /// </summary>
    /// <remarks>
    /// A top-level field, never a message role: the specification states there is no <c>system</c>
    /// role for input messages, and the SDKs refused to add one
    /// (<see href="https://github.com/anthropics/anthropic-sdk-python/issues/382">#382</see>). Both
    /// forms have to be accepted because clients send both.
    /// </remarks>
    [JsonPropertyName("system")]
    public JsonElement? System { get; set; }

    /// <summary>The generation budget. Required by the specification.</summary>
    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; set; }

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; set; }

    [JsonPropertyName("stop_sequences")]
    public List<string>? StopSequences { get; set; }

    [JsonPropertyName("tools")]
    public List<AnthropicToolDto>? Tools { get; set; }

    [JsonPropertyName("tool_choice")]
    public AnthropicToolChoiceDto? ToolChoice { get; set; }

    [JsonPropertyName("thinking")]
    public AnthropicThinkingDto? Thinking { get; set; }

    [JsonPropertyName("output_config")]
    public AnthropicOutputConfigDto? OutputConfig { get; set; }
}

internal sealed class AnthropicThinkingDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("budget_tokens")]
    public int? BudgetTokens { get; set; }
}

internal sealed class AnthropicOutputConfigDto
{
    [JsonPropertyName("effort")]
    public string? Effort { get; set; }
}

internal sealed class AnthropicRequestMessageDto
{
    [JsonPropertyName("role")]
    public string? Role { get; set; }

    /// <summary>Either a string or an array of content blocks; both are accepted.</summary>
    [JsonPropertyName("content")]
    public JsonElement? Content { get; set; }
}

internal sealed class AnthropicToolDto
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("description")]
    public string? Description { get; set; }

    /// <summary>The JSON Schema for the tool's input. Named <c>input_schema</c>, not
    /// <c>parameters</c>.</summary>
    [JsonPropertyName("input_schema")]
    public JsonElement? InputSchema { get; set; }
}

internal sealed class AnthropicToolChoiceDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("name")]
    public string? Name { get; set; }
}

/// <summary>
/// A complete message: the non-streaming response body, and the payload of <c>message_start</c>.
/// </summary>
internal sealed class AnthropicMessageDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("type")]
    public string Type { get; set; } = "message";

    [JsonPropertyName("role")]
    public string Role { get; set; } = "assistant";

    [JsonPropertyName("content")]
    public List<AnthropicContentBlockDto> Content { get; set; } = [];

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    /// <summary>
    /// Why generation stopped, or null while the message is still open.
    /// </summary>
    /// <remarks>
    /// Written even when null. The documented examples carry it in <c>message_start</c> as an
    /// explicit null, and ollama's <c>omitempty</c> tag drops it instead, which is a different
    /// shape from the one clients are typed against.
    /// </remarks>
    [JsonPropertyName("stop_reason")]
    public string? StopReason { get; set; }

    /// <summary>The stop sequence that fired, or null.</summary>
    [JsonPropertyName("stop_sequence")]
    public string? StopSequence { get; set; }

    [JsonPropertyName("usage")]
    public AnthropicUsageDto Usage { get; set; } = new();
}

/// <summary>One content block: text, thinking, or a tool use.</summary>
/// <remarks>
/// One type with optional members rather than a polymorphic hierarchy. The blocks differ by three
/// fields and the discriminator is written first either way, so a hierarchy would buy nothing and
/// cost a converter.
/// </remarks>
internal sealed class AnthropicContentBlockDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "text";

    [JsonPropertyName("text")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Text { get; set; }

    [JsonPropertyName("thinking")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Thinking { get; set; }

    /// <summary>
    /// The thinking block's signature.
    /// </summary>
    /// <remarks>
    /// Required on a thinking block by the specification, and empty here: a signature attests that
    /// a block came from Anthropic's models, which is not a claim a local model can make.
    /// </remarks>
    [JsonPropertyName("signature")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Signature { get; set; }

    [JsonPropertyName("id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Id { get; set; }

    [JsonPropertyName("name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; set; }

    /// <summary>
    /// A tool use block's arguments, always an object.
    /// </summary>
    /// <remarks>
    /// Present as an empty object on the opening block of a stream, because the specification's
    /// <c>ToolUseBlock</c> requires it and the SDKs merge <c>input_json_delta</c> fragments into it.
    /// llama.cpp omits the key entirely on <c>content_block_start</c>.
    /// </remarks>
    [JsonPropertyName("input")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RawJson? Input { get; set; }
}

internal sealed class AnthropicUsageDto
{
    [JsonPropertyName("input_tokens")]
    public int InputTokens { get; set; }

    [JsonPropertyName("output_tokens")]
    public int OutputTokens { get; set; }
}

internal sealed class AnthropicMessageStartDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "message_start";

    [JsonPropertyName("message")]
    public AnthropicMessageDto Message { get; set; } = new();
}

internal sealed class AnthropicContentBlockStartDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "content_block_start";

    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("content_block")]
    public AnthropicContentBlockDto ContentBlock { get; set; } = new();
}

internal sealed class AnthropicContentBlockDeltaDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "content_block_delta";

    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("delta")]
    public AnthropicDeltaDto Delta { get; set; } = new();
}

internal sealed class AnthropicDeltaDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "text_delta";

    [JsonPropertyName("text")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Text { get; set; }

    /// <summary>
    /// A fragment of a tool call's JSON arguments.
    /// </summary>
    /// <remarks>
    /// A fragment, not a document: the specification says the deltas are partial JSON strings and
    /// the client concatenates them, parsing only after <c>content_block_stop</c>.
    /// </remarks>
    [JsonPropertyName("partial_json")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PartialJson { get; set; }

    [JsonPropertyName("thinking")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Thinking { get; set; }

    [JsonPropertyName("signature")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Signature { get; set; }
}

internal sealed class AnthropicContentBlockStopDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "content_block_stop";

    [JsonPropertyName("index")]
    public int Index { get; set; }
}

internal sealed class AnthropicMessageDeltaDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "message_delta";

    [JsonPropertyName("delta")]
    public AnthropicMessageDeltaBodyDto Delta { get; set; } = new();

    [JsonPropertyName("usage")]
    public AnthropicUsageDto Usage { get; set; } = new();
}

internal sealed class AnthropicMessageDeltaBodyDto
{
    [JsonPropertyName("stop_reason")]
    public string? StopReason { get; set; }

    [JsonPropertyName("stop_sequence")]
    public string? StopSequence { get; set; }
}

internal sealed class AnthropicMessageStopDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "message_stop";
}

/// <summary>The Anthropic error envelope, which wraps the body in its own <c>type</c>.</summary>
/// <remarks>
/// The outer <c>"type": "error"</c> is the difference from the OpenAI envelope, which is otherwise
/// nearly identical. A proxy that returned the OpenAI shape to Claude Code produced
/// <c>"type":"None"</c> in the field clients branch on — BerriAI/litellm
/// <see href="https://github.com/BerriAI/litellm/issues/16679">#16679</see>.
/// </remarks>
internal sealed class AnthropicErrorEnvelopeDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "error";

    [JsonPropertyName("error")]
    public AnthropicErrorBodyDto Error { get; set; } = new();
}

internal sealed class AnthropicErrorBodyDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "api_error";

    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;
}

/// <summary>JSON that is already serialized and is written through unchanged.</summary>
/// <param name="Json">The document text.</param>
/// <remarks>
/// A tool call's arguments arrive as a string and have to leave as an object. Reserializing them
/// through a model type would require knowing their schema, and
/// <see cref="JsonSerializer.SerializeToElement{TValue}(TValue, JsonSerializerOptions?)"/> is
/// reflection-based and rejected by the AOT gate.
/// </remarks>
internal sealed record RawJson(string Json)
{
    /// <summary>An empty JSON object.</summary>
    public static RawJson EmptyObject { get; } = new("{}");

    /// <summary>An empty JSON array.</summary>
    public static RawJson EmptyArray { get; } = new("[]");
}

/// <summary>Writes a <see cref="RawJson"/> verbatim and reads one back as its raw text.</summary>
/// <remarks>
/// Hand-written rather than generated, so nothing reflects over a type at run time.
/// </remarks>
internal sealed class RawJsonConverter : JsonConverter<RawJson>
{
    /// <inheritdoc/>
    public override RawJson Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        using var document = JsonDocument.ParseValue(ref reader);
        return new RawJson(document.RootElement.GetRawText());
    }

    /// <inheritdoc/>
    public override void Write(Utf8JsonWriter writer, RawJson value, JsonSerializerOptions options)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        writer.WriteRawValue(value.Json);
    }
}

[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    UseStringEnumConverter = false,
    Converters = [typeof(RawJsonConverter)])]
[JsonSerializable(typeof(AnthropicMessagesRequestDto))]
[JsonSerializable(typeof(AnthropicMessageDto))]
[JsonSerializable(typeof(AnthropicMessageStartDto))]
[JsonSerializable(typeof(AnthropicContentBlockStartDto))]
[JsonSerializable(typeof(AnthropicContentBlockDeltaDto))]
[JsonSerializable(typeof(AnthropicContentBlockStopDto))]
[JsonSerializable(typeof(AnthropicMessageDeltaDto))]
[JsonSerializable(typeof(AnthropicMessageStopDto))]
[JsonSerializable(typeof(AnthropicErrorEnvelopeDto))]
internal sealed partial class AnthropicJsonContext : JsonSerializerContext;

/// <summary>
/// Serialization metadata for the Anthropic surface, written with the relaxed encoder.
/// </summary>
/// <remarks>
/// A separate type rather than static members on the context: fields declared in the context's own
/// partial run before the generated <c>Default</c> is initialized, so reading <c>Default.Options</c>
/// there throws a <see cref="TypeInitializationException"/> wrapping a null reference.
/// </remarks>
internal static class AnthropicJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for an incoming request.</summary>
    public static JsonTypeInfo<AnthropicMessagesRequestDto> Request { get; }
        = Info<AnthropicMessagesRequestDto>();

    /// <summary>Metadata for a complete message.</summary>
    public static JsonTypeInfo<AnthropicMessageDto> Message { get; } = Info<AnthropicMessageDto>();

    /// <summary>Metadata for the <c>message_start</c> payload.</summary>
    public static JsonTypeInfo<AnthropicMessageStartDto> MessageStart { get; }
        = Info<AnthropicMessageStartDto>();

    /// <summary>Metadata for the <c>content_block_start</c> payload.</summary>
    public static JsonTypeInfo<AnthropicContentBlockStartDto> BlockStart { get; }
        = Info<AnthropicContentBlockStartDto>();

    /// <summary>Metadata for the <c>content_block_delta</c> payload.</summary>
    public static JsonTypeInfo<AnthropicContentBlockDeltaDto> BlockDelta { get; }
        = Info<AnthropicContentBlockDeltaDto>();

    /// <summary>Metadata for the <c>content_block_stop</c> payload.</summary>
    public static JsonTypeInfo<AnthropicContentBlockStopDto> BlockStop { get; }
        = Info<AnthropicContentBlockStopDto>();

    /// <summary>Metadata for the <c>message_delta</c> payload.</summary>
    public static JsonTypeInfo<AnthropicMessageDeltaDto> MessageDelta { get; }
        = Info<AnthropicMessageDeltaDto>();

    /// <summary>Metadata for the <c>message_stop</c> payload.</summary>
    public static JsonTypeInfo<AnthropicMessageStopDto> MessageStop { get; }
        = Info<AnthropicMessageStopDto>();

    /// <summary>Metadata for an error envelope.</summary>
    public static JsonTypeInfo<AnthropicErrorEnvelopeDto> Failure { get; }
        = Info<AnthropicErrorEnvelopeDto>();

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(AnthropicJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }

    private static JsonTypeInfo<T> Info<T>() => (JsonTypeInfo<T>)RelaxedOptions.GetTypeInfo(typeof(T));
}
