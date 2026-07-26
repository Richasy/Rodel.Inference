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

    [JsonPropertyName("response_format")]
    public RequestResponseFormatDto? ResponseFormat { get; set; }
}

internal sealed class RequestStreamOptionsDto
{
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; set; }
}

internal sealed class RequestMessageDto
{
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

/// <summary>What the daemon is holding in memory, in this project's own shape.</summary>
/// <remarks>
/// Not shaped like ollama's <c>/api/ps</c>. Claiming a competitor's protocol means implementing all
/// of it, and a route that half-matches is worse than one that plainly does not.
/// </remarks>
internal sealed class ResidencyDto
{
    [JsonPropertyName("models")]
    public List<ResidentModelDto> Models { get; set; } = [];
}

internal sealed class ResidentModelDto
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("digest")]
    public string? Digest { get; set; }

    [JsonPropertyName("device_memory_bytes")]
    public Dictionary<string, ulong> DeviceMemoryBytes { get; set; } = [];

    [JsonPropertyName("active_requests")]
    public int ActiveRequests { get; set; }

    [JsonPropertyName("context_length")]
    public int? ContextLength { get; set; }

    [JsonPropertyName("keep_alive_seconds")]
    public double KeepAliveSeconds { get; set; }

    [JsonPropertyName("last_used")]
    public DateTimeOffset LastUsed { get; set; }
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
[JsonSerializable(typeof(ResidencyDto))]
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

    /// <summary>Metadata for an error envelope.</summary>
    public static JsonTypeInfo<ErrorEnvelopeDto> Failure { get; } = Info<ErrorEnvelopeDto>();

    /// <summary>Metadata for the residency view.</summary>
    public static JsonTypeInfo<ResidencyDto> Residency { get; } = Info<ResidencyDto>();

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
