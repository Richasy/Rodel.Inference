// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Server;

// The wire shapes of the OpenAI Chat Completions API, written out rather than generated so the
// exact field names and null handling are visible and reviewable. Everything is source-generated
// for JSON because the executable publishes with NativeAOT.

/// <summary>An incoming OpenAI chat completion request.</summary>
internal sealed class ChatCompletionRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("messages")]
    public List<RequestMessageDto>? Messages { get; set; }

    [JsonPropertyName("stream")]
    public bool Stream { get; set; }

    [JsonPropertyName("stream_options")]
    public RequestStreamOptionsDto? StreamOptions { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; set; }

    [JsonPropertyName("repeat_penalty")]
    public float? RepeatPenalty { get; set; }

    [JsonPropertyName("frequency_penalty")]
    public float? FrequencyPenalty { get; set; }

    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; set; }

    /// <summary>The newer spelling of <c>max_tokens</c>; accepted because current clients send it.</summary>
    [JsonPropertyName("max_completion_tokens")]
    public int? MaxCompletionTokens { get; set; }

    [JsonPropertyName("seed")]
    public ulong? Seed { get; set; }

    [JsonPropertyName("stop")]
    public JsonElement? Stop { get; set; }

    [JsonPropertyName("tools")]
    public List<RequestToolDto>? Tools { get; set; }

    [JsonPropertyName("tool_choice")]
    public JsonElement? ToolChoice { get; set; }

    [JsonPropertyName("response_format")]
    public RequestResponseFormatDto? ResponseFormat { get; set; }

    /// <summary>
    /// A raw GBNF grammar, llama.cpp's extension to this route rather than part of the OpenAI
    /// specification.
    /// </summary>
    /// <remarks>
    /// <c>llama-server</c> reads exactly this field on its own <c>/v1/chat/completions</c> and
    /// enforces it at the sampler, so a client already pointed at one keeps working when it is
    /// pointed here instead.
    /// </remarks>
    [JsonPropertyName("grammar")]
    public string? Grammar { get; set; }

    [JsonPropertyName("reasoning_effort")]
    public string? ReasoningEffort { get; set; }

    [JsonPropertyName("reasoning_budget_tokens")]
    public int? ReasoningBudgetTokens { get; set; }
}

internal sealed class RequestStreamOptionsDto
{
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; set; }
}

internal sealed class RequestMessageDto
{
    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("role")]
    public string? Role { get; set; }

    /// <summary>Either a string or an array of content parts; both are accepted.</summary>
    [JsonPropertyName("content")]
    public JsonElement? Content { get; set; }

    [JsonPropertyName("tool_call_id")]
    public string? ToolCallId { get; set; }

    [JsonPropertyName("tool_calls")]
    public List<ResponseToolCallDto>? ToolCalls { get; set; }
}

internal sealed class RequestToolDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("function")]
    public RequestFunctionDto? Function { get; set; }
}

internal sealed class RequestFunctionDto
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("description")]
    public string? Description { get; set; }

    [JsonPropertyName("parameters")]
    public JsonElement? Parameters { get; set; }
}

internal sealed class RequestResponseFormatDto
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("json_schema")]
    public RequestJsonSchemaDto? JsonSchema { get; set; }
}

internal sealed class RequestJsonSchemaDto
{
    [JsonPropertyName("schema")]
    public JsonElement? Schema { get; set; }
}

/// <summary>One streamed chunk, or one complete response when <c>object</c> says so.</summary>
internal sealed class ChatCompletionChunkDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("object")]
    public string Object { get; set; } = "chat.completion.chunk";

    [JsonPropertyName("created")]
    public long Created { get; set; }

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("choices")]
    public List<ChunkChoiceDto> Choices { get; set; } = [];

    [JsonPropertyName("usage")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public UsageDto? Usage { get; set; }

    /// <summary>Rides on the same trailing frame as the usage it explains.</summary>
    [JsonPropertyName("timings")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public TimingsDto? Timings { get; set; }
}

internal sealed class ChunkChoiceDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("delta")]
    public DeltaDto Delta { get; set; } = new();

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class DeltaDto
{
    [JsonPropertyName("role")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Role { get; set; }

    [JsonPropertyName("content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Content { get; set; }

    /// <summary>
    /// Reasoning kept on its own field rather than merged into <see cref="Content"/>.
    /// </summary>
    /// <remarks>
    /// Chat Completions has no standard slot for reasoning, and <c>reasoning_content</c> is the
    /// name both llama.cpp and ollama settled on. Merging it into the answer would make a model's
    /// thinking indistinguishable from what it decided to say.
    /// </remarks>
    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("tool_calls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<ResponseToolCallDto>? ToolCalls { get; set; }
}

internal sealed class ResponseToolCallDto
{
    /// <summary>
    /// Which call in the response this fragment belongs to.
    /// </summary>
    /// <remarks>
    /// Always the real position, never a constant. ollama
    /// <see href="https://github.com/ollama/ollama/issues/15457">#15457</see> emitted zero for
    /// every call, which merges parallel calls into one on the client.
    /// </remarks>
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Id { get; set; }

    [JsonPropertyName("type")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Type { get; set; }

    [JsonPropertyName("function")]
    public ResponseFunctionDto Function { get; set; } = new();
}

internal sealed class ResponseFunctionDto
{
    [JsonPropertyName("name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; set; }

    [JsonPropertyName("arguments")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Arguments { get; set; }
}

internal sealed class UsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }

    /// <summary>
    /// How much of the prompt was served from a reused prefix.
    /// </summary>
    /// <remarks>
    /// The one observable that says prefix caching is working. It is omitted rather than reported as
    /// zero when the backend did not say, because a hard zero is a claim that nothing was cached and
    /// "not reported" is not the same statement.
    /// </remarks>
    [JsonPropertyName("prompt_tokens_details")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public PromptTokensDetailsDto? PromptTokensDetails { get; set; }
}

internal sealed class PromptTokensDetailsDto
{
    [JsonPropertyName("cached_tokens")]
    public int CachedTokens { get; set; }
}

/// <summary>
/// How long the work took, under the field names <c>llama-server</c> uses.
/// </summary>
/// <remarks>
/// <para>
/// Not part of the OpenAI specification. It is published because there is no other channel for
/// throughput on this surface, and under upstream's names because a client already written against
/// <c>llama-server</c> then finds what it looks for rather than a second spelling of it.
/// </para>
/// <para>
/// <b>Upstream's two <c>per_token_ms</c> fields are deliberately absent.</b> They are the
/// reciprocals of the two rates published here, and nothing in llama.cpp's own web UI, tests or
/// benchmark script reads them — only the producer and its documentation mention them. A field this
/// surface emits is a field it has to keep correct forever.
/// </para>
/// <para>
/// Every member is nullable, and the block as a whole is omitted when no duration was measured: a
/// backend that reported nothing and a backend that measured zero are different statements.
/// </para>
/// </remarks>
internal sealed class TimingsDto
{
    [JsonPropertyName("draft_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? DraftTokens { get; set; }

    [JsonPropertyName("draft_n_accepted")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AcceptedDraftTokens { get; set; }

    /// <summary>Prompt tokens served from a reused KV prefix.</summary>
    [JsonPropertyName("cache_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? CacheTokens { get; set; }

    /// <summary>Prompt tokens actually computed, which is what the prefill rate is measured over.</summary>
    [JsonPropertyName("prompt_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PromptTokens { get; set; }

    [JsonPropertyName("prompt_ms")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PromptMilliseconds { get; set; }

    [JsonPropertyName("prompt_per_second")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PromptPerSecond { get; set; }

    [JsonPropertyName("predicted_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PredictedTokens { get; set; }

    [JsonPropertyName("predicted_ms")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PredictedMilliseconds { get; set; }

    [JsonPropertyName("predicted_per_second")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PredictedPerSecond { get; set; }
}

/// <summary>A complete, non-streamed chat completion.</summary>
internal sealed class ChatCompletionDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("object")]
    public string Object { get; set; } = "chat.completion";

    [JsonPropertyName("created")]
    public long Created { get; set; }

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("choices")]
    public List<CompletionChoiceDto> Choices { get; set; } = [];

    [JsonPropertyName("usage")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public UsageDto? Usage { get; set; }

    /// <summary>Alongside the usage, as upstream also does on its non-streamed shape.</summary>
    [JsonPropertyName("timings")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public TimingsDto? Timings { get; set; }
}

internal sealed class CompletionChoiceDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("message")]
    public DeltaDto Message { get; set; } = new();

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class ModelListDto
{
    [JsonPropertyName("object")]
    public string Object { get; set; } = "list";

    [JsonPropertyName("data")]
    public List<ModelDto> Data { get; set; } = [];
}

internal sealed class ModelDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("object")]
    public string Object { get; set; } = "model";

    [JsonPropertyName("created")]
    public long Created { get; set; }

    [JsonPropertyName("owned_by")]
    public string OwnedBy { get; set; } = "rodel-inference";
}

/// <summary>The OpenAI error envelope.</summary>
internal sealed class ErrorEnvelopeDto
{
    [JsonPropertyName("error")]
    public ErrorBodyDto Error { get; set; } = new();
}

internal sealed class ErrorBodyDto
{
    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;

    [JsonPropertyName("type")]
    public string Type { get; set; } = "api_error";

    [JsonPropertyName("param")]
    public string? Param { get; set; }

    [JsonPropertyName("code")]
    public string? Code { get; set; }
}

// The relaxed encoder rather than the default. The default escapes every non-ASCII character as
// \uXXXX, which roughly triples a Chinese or Japanese token stream and makes the frames unreadable
// while debugging; it also writes \u0022 where every other implementation writes \". "Unsafe" here
// means it does not escape HTML-significant characters, which matters only when JSON is pasted
// into markup - these frames are read by API clients, never by a browser parser.
[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    UseStringEnumConverter = false)]
[JsonSerializable(typeof(ChatCompletionRequestDto))]
[JsonSerializable(typeof(ChatCompletionChunkDto))]
[JsonSerializable(typeof(ChatCompletionDto))]
[JsonSerializable(typeof(ModelListDto))]
[JsonSerializable(typeof(ErrorEnvelopeDto))]
internal sealed partial class OpenAiJsonContext : JsonSerializerContext;

/// <summary>
/// Serialization metadata for the OpenAI surface, written with the relaxed encoder.
/// </summary>
/// <remarks>
/// <para>
/// A separate type rather than static members on the context: fields declared in the context's own
/// partial run before the generated <c>Default</c> is initialized, so reading <c>Default.Options</c>
/// there throws a <see cref="TypeInitializationException"/> wrapping a null reference, which reads
/// like a serializer fault rather than an ordering mistake.
/// </para>
/// <para>
/// The relaxed encoder matters for more than tidiness. The default escapes every non-ASCII
/// character as <c>\uXXXX</c>, which roughly triples a Chinese or Japanese token stream on the
/// wire, and writes <c>\u0022</c> where every other implementation writes <c>\"</c>. "Unsafe" refers
/// to not escaping HTML-significant characters, which matters only when JSON is pasted into markup;
/// these frames are read by API clients.
/// </para>
/// </remarks>
internal static class OpenAiJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for a streamed chunk.</summary>
    public static JsonTypeInfo<ChatCompletionChunkDto> Chunk { get; } = Info<ChatCompletionChunkDto>();

    /// <summary>Metadata for a complete response.</summary>
    public static JsonTypeInfo<ChatCompletionDto> Completion { get; } = Info<ChatCompletionDto>();

    /// <summary>Metadata for the model list.</summary>
    public static JsonTypeInfo<ModelListDto> Models { get; } = Info<ModelListDto>();

    /// <summary>Metadata for one model, as the retrieve endpoint returns it.</summary>
    public static JsonTypeInfo<ModelDto> Model { get; } = Info<ModelDto>();

    /// <summary>Metadata for an error envelope.</summary>
    public static JsonTypeInfo<ErrorEnvelopeDto> Failure { get; } = Info<ErrorEnvelopeDto>();

    /// <summary>Metadata for an incoming request.</summary>
    public static JsonTypeInfo<ChatCompletionRequestDto> Request { get; } = Info<ChatCompletionRequestDto>();

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(OpenAiJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }

    // Resolved through the source-generated resolver, so nothing reflects over a type at run time.
    private static JsonTypeInfo<T> Info<T>() => (JsonTypeInfo<T>)RelaxedOptions.GetTypeInfo(typeof(T));
}
