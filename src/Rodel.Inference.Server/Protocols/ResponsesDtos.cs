// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Server;

// The wire shapes of the OpenAI Responses API, transcribed from the published specification and
// checked against the two Stainless-generated SDKs, which are the only machine-readable statement
// of which fields are in the specification's `required:` arrays. Neither upstream implementation
// was used as the source: llama.cpp omits four required fields outright and ollama reports every
// response as `completed`.

/// <summary>An incoming Responses request.</summary>
/// <remarks>
/// The polymorphic fields are read as <see cref="JsonElement"/> and interpreted by hand rather than
/// modelled. <c>input</c> is a string or a heterogeneous item array, and <c>tools</c>,
/// <c>tool_choice</c> and <c>text</c> have to be echoed back on the response verbatim — a typed
/// model would have to be re-serialized to echo, which is how an echo comes to disagree with what
/// was actually sent.
/// </remarks>
internal sealed class ResponsesRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    /// <summary>A bare string, or an array of input items.</summary>
    [JsonPropertyName("input")]
    public JsonElement? Input { get; set; }

    /// <summary>
    /// Conversation-level instructions.
    /// </summary>
    /// <remarks>
    /// A top-level field, not a message. The specification is explicit that instructions are not
    /// carried across turns, which is the whole reason they are not part of <c>input</c>.
    /// </remarks>
    [JsonPropertyName("instructions")]
    public string? Instructions { get; set; }

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }

    [JsonPropertyName("max_output_tokens")]
    public int? MaxOutputTokens { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    /// <summary>Function tools, in the flat Responses shape rather than the nested Chat one.</summary>
    [JsonPropertyName("tools")]
    public JsonElement? Tools { get; set; }

    [JsonPropertyName("tool_choice")]
    public JsonElement? ToolChoice { get; set; }

    /// <summary>Output text configuration, whose <c>format</c> is this surface's structured output.</summary>
    [JsonPropertyName("text")]
    public JsonElement? Text { get; set; }

    /// <summary>
    /// The response to continue from.
    /// </summary>
    /// <remarks>
    /// Read only so it can be refused. Honouring it needs a response store, and ignoring it drops
    /// the entire prior conversation with nothing to say so.
    /// </remarks>
    [JsonPropertyName("previous_response_id")]
    public string? PreviousResponseId { get; set; }

    /// <summary>Whether to run the request out of band. Read only so it can be refused.</summary>
    [JsonPropertyName("background")]
    public bool? Background { get; set; }

    /// <summary>
    /// Whether the platform should retain the response.
    /// </summary>
    /// <remarks>
    /// Accepted and ignored, and deliberately not echoed: <c>store</c> is a request-only field and
    /// does not exist on the <c>Response</c> object, so there is nowhere honest to report it. The
    /// consequence of ignoring it surfaces at the only moment it matters, as the refusal of a later
    /// <c>previous_response_id</c>.
    /// </remarks>
    [JsonPropertyName("store")]
    public bool? Store { get; set; }

    [JsonPropertyName("reasoning")]
    public ResponsesReasoningRequestDto? Reasoning { get; set; }

    [JsonPropertyName("reasoning_budget_tokens")]
    public int? ReasoningBudgetTokens { get; set; }
}

internal sealed class ResponsesReasoningRequestDto
{
    [JsonPropertyName("effort")]
    public string? Effort { get; set; }
}

/// <summary>
/// The <c>Response</c> object: the non-streaming body, and the payload of every lifecycle event.
/// </summary>
/// <remarks>
/// Every field the specification lists as required is written, including the ones that are required
/// but nullable. A proxy that serialized this shape while dropping nulls stripped exactly those and
/// Codex CLI failed with <c>OutputTextDelta without active item</c> — BerriAI/litellm
/// <see href="https://github.com/BerriAI/litellm/issues/20975">#20975</see>.
/// </remarks>
internal sealed class ResponsesResponseDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("object")]
    public string Object { get; set; } = "response";

    [JsonPropertyName("created_at")]
    public long CreatedAt { get; set; }

    [JsonPropertyName("status")]
    public string Status { get; set; } = "in_progress";

    [JsonPropertyName("error")]
    public ResponsesErrorDto? Error { get; set; }

    /// <summary>Why the response stopped short, or null when it did not.</summary>
    [JsonPropertyName("incomplete_details")]
    public ResponsesIncompleteDetailsDto? IncompleteDetails { get; set; }

    [JsonPropertyName("instructions")]
    public string? Instructions { get; set; }

    [JsonPropertyName("max_output_tokens")]
    public int? MaxOutputTokens { get; set; }

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    /// <summary>
    /// The output items, never null.
    /// </summary>
    /// <remarks>
    /// A null here crashes the official Python SDK inside <c>parse_response</c> with
    /// <c>TypeError: 'NoneType' object is not iterable</c> — openai/openai-python
    /// <see href="https://github.com/openai/openai-python/issues/3459">#3459</see>. An empty array
    /// is a legitimate response; null is never one.
    /// </remarks>
    [JsonPropertyName("output")]
    public List<ResponsesOutputItemDto> Output { get; set; } = [];

    [JsonPropertyName("parallel_tool_calls")]
    public bool ParallelToolCalls { get; set; } = true;

    /// <summary>Always null: this surface is stateless and refuses to be asked otherwise.</summary>
    [JsonPropertyName("previous_response_id")]
    public string? PreviousResponseId { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("text")]
    public RawJson Text { get; set; } = ResponsesJsonValues.DefaultTextConfig;

    [JsonPropertyName("tool_choice")]
    public RawJson ToolChoice { get; set; } = ResponsesJsonValues.AutoToolChoice;

    [JsonPropertyName("tools")]
    public RawJson Tools { get; set; } = RawJson.EmptyArray;

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    [JsonPropertyName("usage")]
    public ResponsesUsageDto? Usage { get; set; }

    [JsonPropertyName("metadata")]
    public RawJson? Metadata { get; set; }
}

/// <summary>Why a response is <c>incomplete</c>.</summary>
internal sealed class ResponsesIncompleteDetailsDto
{
    /// <summary>Either <c>max_output_tokens</c> or <c>content_filter</c>.</summary>
    [JsonPropertyName("reason")]
    public string Reason { get; set; } = "max_output_tokens";
}

/// <summary>The failure carried on a failed response.</summary>
/// <remarks>
/// Distinct from the streaming <c>error</c> event: this <c>code</c> is drawn from a closed
/// enumeration, while the event's is free-form.
/// </remarks>
internal sealed class ResponsesErrorDto
{
    [JsonPropertyName("code")]
    public string Code { get; set; } = "server_error";

    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;
}

/// <summary>One item in a response's output: a message, a reasoning item, or a function call.</summary>
/// <remarks>
/// One type with optional members rather than a hierarchy, for the same reason as the Anthropic
/// content block: the shapes differ by a handful of fields and the discriminator is written either
/// way, so a hierarchy would buy nothing and cost a converter.
/// </remarks>
internal sealed class ResponsesOutputItemDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("type")]
    public string Type { get; set; } = "message";

    [JsonPropertyName("status")]
    public string Status { get; set; } = "in_progress";

    [JsonPropertyName("role")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Role { get; set; }

    /// <summary>Content parts, for a message item and for a reasoning item.</summary>
    [JsonPropertyName("content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<ResponsesContentPartDto>? Content { get; set; }

    /// <summary>
    /// A reasoning item's summaries, required on the item and always empty here.
    /// </summary>
    /// <remarks>
    /// Empty because what a local model emits is its raw reasoning, not a summary of it. ollama
    /// puts the raw text here and additionally reports it as <c>encrypted_content</c>, which claims
    /// two things about it that are not true. The raw text goes in <c>content</c> instead.
    /// </remarks>
    [JsonPropertyName("summary")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RawJson? Summary { get; set; }

    /// <summary>The handle a client sends back on a <c>function_call_output</c> item.</summary>
    [JsonPropertyName("call_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CallId { get; set; }

    [JsonPropertyName("name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; set; }

    /// <summary>The complete JSON argument document, as a string.</summary>
    [JsonPropertyName("arguments")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Arguments { get; set; }
}

/// <summary>One content part: <c>output_text</c> on a message, <c>reasoning_text</c> on reasoning.</summary>
internal sealed class ResponsesContentPartDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "output_text";

    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;

    /// <summary>Required on an <c>output_text</c> part, and absent from a reasoning part.</summary>
    [JsonPropertyName("annotations")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RawJson? Annotations { get; set; }

    [JsonPropertyName("logprobs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RawJson? Logprobs { get; set; }
}

/// <summary>Token accounting, which is not the Chat Completions shape.</summary>
internal sealed class ResponsesUsageDto
{
    [JsonPropertyName("input_tokens")]
    public int InputTokens { get; set; }

    [JsonPropertyName("input_tokens_details")]
    public ResponsesInputTokensDetailsDto InputTokensDetails { get; set; } = new();

    [JsonPropertyName("output_tokens")]
    public int OutputTokens { get; set; }

    [JsonPropertyName("output_tokens_details")]
    public ResponsesOutputTokensDetailsDto OutputTokensDetails { get; set; } = new();

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

internal sealed class ResponsesInputTokensDetailsDto
{
    [JsonPropertyName("cached_tokens")]
    public int CachedTokens { get; set; }

    /// <summary>Required by the specification; always zero because the backend never reports it.</summary>
    [JsonPropertyName("cache_write_tokens")]
    public int CacheWriteTokens { get; set; }
}

internal sealed class ResponsesOutputTokensDetailsDto
{
    /// <summary>
    /// Reasoning tokens, always zero.
    /// </summary>
    /// <remarks>
    /// The canonical stream separates reasoning from text but the worker bills them together, so
    /// this cannot be split without counting tokens here. Zero is the honest answer; a guess would
    /// be indistinguishable from a measurement.
    /// </remarks>
    [JsonPropertyName("reasoning_tokens")]
    public int ReasoningTokens { get; set; }
}

/// <summary>
/// The payload of <c>response.created</c>, <c>.in_progress</c>, <c>.completed</c>,
/// <c>.incomplete</c> and <c>.failed</c>, which share one shape.
/// </summary>
internal sealed class ResponsesLifecycleEventDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "response.created";

    [JsonPropertyName("sequence_number")]
    public int SequenceNumber { get; set; }

    [JsonPropertyName("response")]
    public ResponsesResponseDto Response { get; set; } = new();
}

/// <summary>The payload of <c>response.output_item.added</c> and <c>.done</c>.</summary>
internal sealed class ResponsesOutputItemEventDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "response.output_item.added";

    [JsonPropertyName("sequence_number")]
    public int SequenceNumber { get; set; }

    [JsonPropertyName("output_index")]
    public int OutputIndex { get; set; }

    [JsonPropertyName("item")]
    public ResponsesOutputItemDto Item { get; set; } = new();
}

/// <summary>The payload of <c>response.content_part.added</c> and <c>.done</c>.</summary>
internal sealed class ResponsesContentPartEventDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "response.content_part.added";

    [JsonPropertyName("sequence_number")]
    public int SequenceNumber { get; set; }

    [JsonPropertyName("item_id")]
    public string ItemId { get; set; } = string.Empty;

    [JsonPropertyName("output_index")]
    public int OutputIndex { get; set; }

    [JsonPropertyName("content_index")]
    public int ContentIndex { get; set; }

    [JsonPropertyName("part")]
    public ResponsesContentPartDto Part { get; set; } = new();
}

/// <summary>
/// The payload of <c>response.output_text.delta</c>/<c>.done</c> and
/// <c>response.reasoning_text.delta</c>/<c>.done</c>.
/// </summary>
/// <remarks>
/// One shape for four events because they differ only in which of <c>delta</c> and <c>text</c> is
/// carried, and in whether <c>logprobs</c> applies. Text events require <c>logprobs</c> even when
/// none were asked for — openai/openai-python
/// <see href="https://github.com/openai/openai-python/issues/2489">#2489</see> is every third-party
/// server failing validation when SDK 1.97.1 made it required.
/// </remarks>
internal sealed class ResponsesContentTextEventDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "response.output_text.delta";

    [JsonPropertyName("sequence_number")]
    public int SequenceNumber { get; set; }

    [JsonPropertyName("item_id")]
    public string ItemId { get; set; } = string.Empty;

    [JsonPropertyName("output_index")]
    public int OutputIndex { get; set; }

    [JsonPropertyName("content_index")]
    public int ContentIndex { get; set; }

    [JsonPropertyName("delta")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Delta { get; set; }

    [JsonPropertyName("text")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Text { get; set; }

    [JsonPropertyName("logprobs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RawJson? Logprobs { get; set; }
}

/// <summary>
/// The payload of <c>response.function_call_arguments.delta</c> and <c>.done</c>.
/// </summary>
/// <remarks>
/// The done event carries <c>name</c> because the specification requires it. Omitting it broke the
/// SDK's discriminated union — openai/openai-python
/// <see href="https://github.com/openai/openai-python/issues/2723">#2723</see> — and without it a
/// client cannot tell which call was finalized except by correlating an earlier event.
/// </remarks>
internal sealed class ResponsesFunctionArgumentsEventDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "response.function_call_arguments.delta";

    [JsonPropertyName("sequence_number")]
    public int SequenceNumber { get; set; }

    [JsonPropertyName("item_id")]
    public string ItemId { get; set; } = string.Empty;

    [JsonPropertyName("output_index")]
    public int OutputIndex { get; set; }

    [JsonPropertyName("delta")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Delta { get; set; }

    [JsonPropertyName("arguments")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Arguments { get; set; }

    [JsonPropertyName("name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; set; }
}

/// <summary>Constant JSON documents this surface writes verbatim.</summary>
internal static class ResponsesJsonValues
{
    /// <summary>What <c>text</c> echoes when the request did not set it.</summary>
    public static RawJson DefaultTextConfig { get; } = new("{\"format\":{\"type\":\"text\"}}");

    /// <summary>What <c>tool_choice</c> echoes when the request did not set it.</summary>
    public static RawJson AutoToolChoice { get; } = new("\"auto\"");
}

[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    UseStringEnumConverter = false,
    Converters = [typeof(RawJsonConverter)])]
[JsonSerializable(typeof(ResponsesRequestDto))]
[JsonSerializable(typeof(ResponsesResponseDto))]
[JsonSerializable(typeof(ResponsesLifecycleEventDto))]
[JsonSerializable(typeof(ResponsesOutputItemEventDto))]
[JsonSerializable(typeof(ResponsesContentPartEventDto))]
[JsonSerializable(typeof(ResponsesContentTextEventDto))]
[JsonSerializable(typeof(ResponsesFunctionArgumentsEventDto))]
internal sealed partial class ResponsesJsonContext : JsonSerializerContext;

/// <summary>
/// Serialization metadata for the Responses surface, written with the relaxed encoder.
/// </summary>
/// <remarks>
/// A separate type rather than static members on the context, for the ordering reason recorded on
/// <see cref="AnthropicJson"/>.
/// </remarks>
internal static class ResponsesJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for an incoming request.</summary>
    public static JsonTypeInfo<ResponsesRequestDto> Request { get; } = Info<ResponsesRequestDto>();

    /// <summary>Metadata for a complete response.</summary>
    public static JsonTypeInfo<ResponsesResponseDto> Response { get; } = Info<ResponsesResponseDto>();

    /// <summary>Metadata for a lifecycle event.</summary>
    public static JsonTypeInfo<ResponsesLifecycleEventDto> Lifecycle { get; }
        = Info<ResponsesLifecycleEventDto>();

    /// <summary>Metadata for an output item event.</summary>
    public static JsonTypeInfo<ResponsesOutputItemEventDto> OutputItem { get; }
        = Info<ResponsesOutputItemEventDto>();

    /// <summary>Metadata for a content part event.</summary>
    public static JsonTypeInfo<ResponsesContentPartEventDto> ContentPart { get; }
        = Info<ResponsesContentPartEventDto>();

    /// <summary>Metadata for a text delta or done event.</summary>
    public static JsonTypeInfo<ResponsesContentTextEventDto> ContentText { get; }
        = Info<ResponsesContentTextEventDto>();

    /// <summary>Metadata for a function call arguments event.</summary>
    public static JsonTypeInfo<ResponsesFunctionArgumentsEventDto> FunctionArguments { get; }
        = Info<ResponsesFunctionArgumentsEventDto>();

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(ResponsesJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }

    private static JsonTypeInfo<T> Info<T>() => (JsonTypeInfo<T>)RelaxedOptions.GetTypeInfo(typeof(T));
}
