// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.LlamaCpp;

internal sealed class ChatRequestDto
{
    [JsonPropertyName("messages")]
    public List<ChatMessageDto> Messages { get; set; } = [];

    [JsonPropertyName("stream")]
    public bool Stream { get; set; } = true;

    [JsonPropertyName("stream_options")]
    public StreamOptionsDto StreamOptions { get; set; } = new();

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

    [JsonPropertyName("seed")]
    public ulong? Seed { get; set; }

    [JsonPropertyName("stop")]
    public List<string>? Stop { get; set; }

    [JsonPropertyName("json_schema")]
    public JsonElement? JsonSchema { get; set; }

    [JsonPropertyName("grammar")]
    public string? Grammar { get; set; }

    [JsonPropertyName("tools")]
    public List<ToolSpecDto>? Tools { get; set; }

    [JsonPropertyName("tool_choice")]
    public JsonNode? ToolChoice { get; set; }

    [JsonPropertyName("reasoning_effort")]
    public string? ReasoningEffort { get; set; }

    [JsonPropertyName("reasoning_budget_tokens")]
    public int? ReasoningBudgetTokens { get; set; }
}

/// <summary>A tool offered to the worker, in the shape `llama-server` expects.</summary>
internal sealed class ToolSpecDto
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "function";

    [JsonPropertyName("function")]
    public ToolFunctionSpecDto Function { get; set; } = new();
}

internal sealed class ToolFunctionSpecDto
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("description")]
    public string Description { get; set; } = string.Empty;

    [JsonPropertyName("parameters")]
    public JsonElement Parameters { get; set; }
}

internal sealed class StreamOptionsDto
{
    // Without this the final chunk carries no usage, and every caller that reports token counts
    // would have to estimate them.
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; set; } = true;
}

internal sealed class ChatMessageDto
{
    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("role")]
    public string Role { get; set; } = "user";

    [JsonPropertyName("content")]
    public ChatContentDto Content { get; set; } = ChatContentDto.FromText(string.Empty);

    [JsonPropertyName("tool_call_id")]
    public string? ToolCallId { get; set; }

    [JsonPropertyName("tool_calls")]
    public List<HistoryToolCallDto>? ToolCalls { get; set; }
}

/// <summary>An assistant's earlier tool call, replayed as conversation history.</summary>
internal sealed class HistoryToolCallDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("type")]
    public string Type { get; set; } = "function";

    [JsonPropertyName("function")]
    public HistoryFunctionDto Function { get; set; } = new();
}

internal sealed class HistoryFunctionDto
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("arguments")]
    public string Arguments { get; set; } = string.Empty;
}

/// <summary>An embedding request in the shape `llama-server` accepts.</summary>
internal sealed class EmbeddingRequestDto
{
    [JsonPropertyName("input")]
    public List<string> Input { get; set; } = [];
}

internal sealed class EmbeddingResponseDto
{
    [JsonPropertyName("data")]
    public List<EmbeddingDataDto>? Data { get; set; }

    [JsonPropertyName("usage")]
    public UsageDto? Usage { get; set; }
}

internal sealed class EmbeddingDataDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("embedding")]
    public float[]? Embedding { get; set; }
}

/// <summary>A rerank request in the shape `llama-server` accepts.</summary>
/// <remarks>
/// The field is <c>documents</c>, never <c>texts</c>: llama-server switches to its Text Embeddings
/// Inference dialect the moment <c>texts</c> is present (<c>bool is_tei_format =
/// body.contains("texts")</c>), which renames <c>relevance_score</c> to <c>score</c> and drops the
/// envelope for a bare array.
/// <para>
/// <c>top_n</c> is deliberately not sent. Truncating is a presentation choice and this layer is not
/// the presentation; the surface applies it after the canonical result exists, so nothing downstream
/// has to know whether the backend honoured it.
/// </para>
/// </remarks>
internal sealed class RerankTaskDto
{
    [JsonPropertyName("query")]
    public string Query { get; set; } = string.Empty;

    [JsonPropertyName("documents")]
    public List<string> Documents { get; set; } = [];
}

internal sealed class RerankScoresDto
{
    [JsonPropertyName("results")]
    public List<RerankScoreDto>? Results { get; set; }

    [JsonPropertyName("usage")]
    public UsageDto? Usage { get; set; }
}

internal sealed class RerankScoreDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>
    /// The model's score, as the model produced it.
    /// </summary>
    /// <remarks>
    /// A double rather than a float, and never rescaled here. A BERT cross-encoder returns a raw
    /// logit, which is routinely negative and unbounded; a Qwen3 reranker returns a softmax output
    /// in [0, 1], because llama.cpp applies <c>ggml_soft_max</c> for that architecture and for no
    /// other. Normalising would erase a difference the model intended and would make a threshold
    /// tuned against one family silently wrong for the other.
    /// </remarks>
    [JsonPropertyName("relevance_score")]
    public double RelevanceScore { get; set; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ChatRequestDto))]
[JsonSerializable(typeof(EmbeddingRequestDto))]
[JsonSerializable(typeof(EmbeddingResponseDto))]
[JsonSerializable(typeof(RerankTaskDto))]
[JsonSerializable(typeof(RerankScoresDto))]
internal sealed partial class LlamaServerRequestContext : JsonSerializerContext;

/// <summary>
/// A <c>llama-server</c> child process serving one model.
/// </summary>
/// <remarks>
/// The process boundary is the architecture, not an implementation detail: an access violation, a
/// native assertion or a driver fault in the inference kernel kills this process and leaves the
/// control plane running. See ADR 0001 D2.
/// </remarks>
public sealed class LlamaServerWorker : IInferenceWorker
{
    private readonly Process _process;
    private readonly HttpClient _http;
    private readonly ProcessJob? _job;
    private int _activeRequests;
    private DateTimeOffset? _idleSince = DateTimeOffset.UtcNow;
    private bool _disposed;

    internal LlamaServerWorker(
        ModelId model,
        ModelLoadOptions loadOptions,
        Process process,
        HttpClient http,
        Uri baseAddress,
        ProcessJob? job,
        LlamaServerMemoryReport memory)
    {
        Model = model;
        LoadOptions = loadOptions;
        _process = process;
        _http = http;
        BaseAddress = baseAddress;
        _job = job;
        Memory = memory;
    }

    /// <inheritdoc />
    public ModelId Model { get; }

    /// <inheritdoc />
    public ModelLoadOptions LoadOptions { get; }

    /// <inheritdoc />
    public bool IsHealthy => !_disposed && !_process.HasExited;

    /// <summary>The worker process identifier, for diagnostics.</summary>
    public int ProcessId => _process.Id;

    /// <summary>The loopback address the worker listens on.</summary>
    public Uri BaseAddress { get; }

    /// <summary>What the worker reported allocating, as it loaded.</summary>
    /// <remarks>
    /// This is the measurement the pre-load estimate is reconciled against. See ADR 0003 D3.
    /// </remarks>
    public LlamaServerMemoryReport Memory { get; }

    /// <inheritdoc />
    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        Interlocked.Increment(ref _activeRequests);
        _idleSince = null;

        try
        {
            if (!IsHealthy)
            {
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    $"Worker for '{Model}' is not running."));
                yield break;
            }

            await foreach (var evt in StreamAsync(request, cancellationToken).ConfigureAwait(false))
            {
                yield return evt;
            }
        }
        finally
        {
            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                _idleSince = DateTimeOffset.UtcNow;
            }
        }
    }

    /// <inheritdoc />
    public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        ulong resident = 0;
        try
        {
            _process.Refresh();
            if (!_process.HasExited)
            {
                resident = (ulong)_process.WorkingSet64;
            }
        }
        catch (InvalidOperationException)
        {
            // The process exited between the check and the read; zero is the honest answer.
        }

        return ValueTask.FromResult(new WorkerMetrics(
            resident,
            Memory.DeviceMemoryBytes(),
            Volatile.Read(ref _activeRequests),
            _idleSince));
    }

    /// <inheritdoc />
    public async ValueTask<EmbeddingResult> EmbedAsync(
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (LoadOptions.Purpose is not WorkerPurpose.Embed)
        {
            throw new InvalidOperationException(
                $"The worker for '{Model}' was started to generate text, not to embed. "
                    + "An embedding worker is launched separately, with --embeddings.");
        }

        // Counted like any other request so the scheduler cannot evict this worker while a batch is
        // in flight, and so an idle embedding model expires on the same clock as a chat one.
        Interlocked.Increment(ref _activeRequests);
        _idleSince = null;

        try
        {
            var payload = new EmbeddingRequestDto { Input = [.. request.Inputs] };

            using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(BaseAddress, "v1/embeddings"))
            {
                Content = JsonContent.Create(payload, LlamaServerRequestContext.Default.EmbeddingRequestDto),
            };

            using var response = await _http.SendAsync(message, cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                var body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
                throw new InvalidOperationException(
                    $"The worker returned {(int)response.StatusCode} for an embedding request: {body}");
            }

            var result = await response.Content
                .ReadFromJsonAsync(LlamaServerRequestContext.Default.EmbeddingResponseDto, cancellationToken)
                .ConfigureAwait(false);

            if (result?.Data is not { } data)
            {
                throw new InvalidOperationException("The worker returned no embeddings.");
            }

            // Ordered by the index the worker reported rather than by arrival. A batch is answered
            // by several slots, so the response order is not the request order, and a caller
            // pairing vectors with its own inputs positionally would silently mismatch them.
            var vectors = new ReadOnlyMemory<float>[data.Count];
            foreach (var item in data)
            {
                if (item.Index < 0 || item.Index >= vectors.Length)
                {
                    throw new InvalidOperationException(
                        $"The worker reported embedding index {item.Index} for a batch of {vectors.Length}.");
                }

                vectors[item.Index] = item.Embedding ?? [];
            }

            return new EmbeddingResult(
                vectors,
                new InferenceUsage(result.Usage?.PromptTokens ?? 0, 0));
        }
        finally
        {
            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                _idleSince = DateTimeOffset.UtcNow;
            }
        }
    }

    /// <inheritdoc />
    public async ValueTask<RerankResult> RerankAsync(
        RerankRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (LoadOptions.Purpose is not WorkerPurpose.Rerank)
        {
            throw new InvalidOperationException(
                $"The worker for '{Model}' was not started to rerank. A reranking worker is launched "
                    + "separately, with --reranking.");
        }

        if (request.Documents.Count == 0)
        {
            throw new InvalidOperationException("A rerank request needs at least one document.");
        }

        Interlocked.Increment(ref _activeRequests);
        _idleSince = null;

        try
        {
            // `documents`, never `texts`. The presence of `texts` switches llama-server into its
            // Text Embeddings Inference dialect, which renames the score field and returns a bare
            // array instead of the documented envelope.
            var payload = new RerankTaskDto
            {
                Query = request.Query,
                Documents = [.. request.Documents],
            };

            using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(BaseAddress, "v1/rerank"))
            {
                Content = JsonContent.Create(payload, LlamaServerRequestContext.Default.RerankTaskDto),
            };

            using var response = await _http.SendAsync(message, cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                var body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
                throw new InvalidOperationException(
                    $"The worker returned {(int)response.StatusCode} for a rerank request: {body}");
            }

            var result = await response.Content
                .ReadFromJsonAsync(LlamaServerRequestContext.Default.RerankScoresDto, cancellationToken)
                .ConfigureAwait(false);

            if (result?.Results is not { } scored)
            {
                throw new InvalidOperationException("The worker returned no rerank results.");
            }

            var documents = new List<RerankedDocument>(scored.Count);
            foreach (var item in scored)
            {
                // Checked for the same reason embedding indices are: the index is the only handle a
                // caller has on which document a score belongs to, and one out of range would pair a
                // score with the wrong text rather than fail.
                if (item.Index < 0 || item.Index >= request.Documents.Count)
                {
                    throw new InvalidOperationException(
                        $"The worker reported document index {item.Index} for a batch of "
                            + $"{request.Documents.Count}.");
                }

                documents.Add(new RerankedDocument(item.Index, item.RelevanceScore));
            }

            return new RerankResult(
                documents,
                new InferenceUsage(result.Usage?.PromptTokens ?? 0, 0));
        }
        finally
        {
            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                _idleSince = DateTimeOffset.UtcNow;
            }
        }
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        try
        {
            if (!_process.HasExited)
            {
                // Killing the tree matters: llama-server can spawn helpers, and terminating only the
                // direct child leaves orphans holding VRAM until the user notices.
                _process.Kill(entireProcessTree: true);
                await _process.WaitForExitAsync().ConfigureAwait(false);
            }
        }
        catch (InvalidOperationException)
        {
            // Already gone.
        }
        finally
        {
            _process.Dispose();
            _http.Dispose();

            // Closing the job is the backstop that reaps anything the kill missed.
            _job?.Dispose();
        }
    }

    private async IAsyncEnumerable<InferenceEvent> StreamAsync(
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if (LoadOptions.ProjectorMode == ProjectorMode.Disabled
            && request.Messages.Any(message => message.Content.Any(part => part is ContentPart.Image or ContentPart.Audio)))
        {
            yield return new InferenceEvent.Failed(new InferenceError(
                InferenceErrorKind.InvalidRequest,
                "Multimodal input is disabled because this worker was loaded with ProjectorMode.Disabled."));
            yield break;
        }

        ChatRequestDto? payload = null;
        string? invalidMessage = null;
        try
        {
            payload = BuildRequest(request);
        }
        catch (ArgumentException invalid)
        {
            invalidMessage = invalid.Message;
        }

        if (invalidMessage is not null || payload is null)
        {
            yield return new InferenceEvent.Failed(new InferenceError(
                InferenceErrorKind.InvalidRequest,
                invalidMessage ?? "Invalid request."));
            yield break;
        }

        using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(BaseAddress, "v1/chat/completions"))
        {
            Content = JsonContent.Create(payload, LlamaServerRequestContext.Default.ChatRequestDto),
        };

        HttpResponseMessage? response = null;
        InferenceError? transportFailure = null;
        try
        {
            response = await _http
                .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (HttpRequestException ex)
        {
            transportFailure = new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                $"Worker for '{Model}' could not be reached.",
                ex.Message);
        }

        if (transportFailure is not null || response is null)
        {
            yield return new InferenceEvent.Failed(transportFailure ?? new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                $"Worker for '{Model}' returned no response."));
            yield break;
        }

        using (response)
        {
            if (!response.IsSuccessStatusCode)
            {
                var body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
                yield return new InferenceEvent.Failed(new InferenceError(
                    response.StatusCode switch
                    {
                        HttpStatusCode.ServiceUnavailable => InferenceErrorKind.ModelLoadFailed,

                        // The worker answers ERROR_TYPE_INVALID_REQUEST with 400, and it reaches
                        // here only for something the caller wrote — a grammar that will not parse
                        // is the reachable case. Reporting it as an internal failure would tell the
                        // caller their request was fine and this machine was broken.
                        HttpStatusCode.BadRequest => InferenceErrorKind.InvalidRequest,
                        _ => InferenceErrorKind.Internal,
                    },
                    $"Worker returned {(int)response.StatusCode}.",
                    DescribeFailure(body)));
                yield break;
            }

            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                using var reader = new StreamReader(stream, Encoding.UTF8);

                // Cancellation flows into the reader, and abandoning the response disposes the
                // connection, which is what actually stops the worker generating. Merely dropping
                // the enumerator would leave a slot occupied and tokens being produced.
                await foreach (var evt in LlamaServerStreamReader
                    .ReadAsync(reader, Model, cancellationToken)
                    .ConfigureAwait(false))
                {
                    yield return evt;
                }
            }
        }
    }

    /// <summary>
    /// Renders a message's content parts into the shape the worker parses.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A message whose parts are all text is rendered as a bare string, exactly as it was before
    /// media existed. Anything else becomes an array in the caller's order, because where an image
    /// sits relative to the text around it is part of the question.
    /// </para>
    /// <para>
    /// Media arrives here as bytes and leaves as base64. Upstream accepts a <c>data:</c> URI, a
    /// bare base64 string, an <c>http(s)://</c> URL it will fetch itself, and a <c>file://</c> path;
    /// only the first is used. The two remote forms are refused at the wire surface — a URL handed
    /// through would make the worker fetch it, which is the SSRF that vLLM
    /// (<see href="https://github.com/vllm-project/vllm/security/advisories/GHSA-3f6c-7fw2-ppm4">GHSA-3f6c-7fw2-ppm4</see>)
    /// and llama-cpp-python both shipped, and upstream offers no switch to turn it off.
    /// </para>
    /// </remarks>
    private static ChatContentDto BuildContent(IReadOnlyList<ContentPart> content)
    {
        if (!content.Any(part => part is ContentPart.Image or ContentPart.Audio))
        {
            return ChatContentDto.FromText(
                string.Concat(content.OfType<ContentPart.Text>().Select(part => part.Value)));
        }

        var parts = new List<ChatPartDto>(content.Count);

        foreach (var part in content)
        {
            parts.Add(part switch
            {
                ContentPart.Text text => new ChatPartDto { Type = "text", Text = text.Value },
                ContentPart.Image image => new ChatPartDto
                {
                    Type = "image_url",
                    Url = $"data:{image.MediaType};base64,{Convert.ToBase64String(image.Data.Span)}",
                },
                ContentPart.Audio audio => new ChatPartDto
                {
                    Type = "input_audio",
                    Data = Convert.ToBase64String(audio.Data.Span),
                    Format = AudioFormat(audio.MediaType),
                },
                _ => throw new NotSupportedException($"Unknown content part '{part.GetType().Name}'."),
            });
        }

        return ChatContentDto.FromParts(parts);
    }

    /// <summary>Maps an audio media type onto the container token the shape asks for.</summary>
    /// <remarks>
    /// Upstream reads the bytes and ignores this, so an unrecognised type is answered with the
    /// commonest container rather than refused: the request would work either way, and refusing it
    /// here would reject audio the worker can actually decode.
    /// </remarks>
    private static string AudioFormat(string mediaType) => mediaType switch
    {
        "audio/mpeg" or "audio/mp3" => "mp3",
        _ => "wav",
    };

    /// <summary>
    /// Reduces the worker's error body to the sentence it actually says.
    /// </summary>
    /// <param name="body">The response body, which is normally llama.cpp's error envelope.</param>
    /// <returns>The worker's own message, or the body unchanged when it is not that shape.</returns>
    /// <remarks>
    /// Internal rather than private so the extraction can be asserted without a worker. Passing the
    /// envelope through instead lands a second JSON document inside the <c>message</c> string of
    /// the one this daemon renders, so the caller has to unescape a nested object to read one
    /// sentence — and the sentence is the whole value of forwarding it.
    /// </remarks>
    internal static string DescribeFailure(string body)
    {
        if (string.IsNullOrWhiteSpace(body))
        {
            return body;
        }

        try
        {
            using var document = JsonDocument.Parse(body);
            if (document.RootElement.ValueKind is JsonValueKind.Object
                && document.RootElement.TryGetProperty("error", out var error)
                && error.ValueKind is JsonValueKind.Object
                && error.TryGetProperty("message", out var message)
                && message.ValueKind is JsonValueKind.String)
            {
                return message.GetString() ?? body;
            }
        }
        catch (JsonException)
        {
            // Not an envelope. The body is still the most informative thing available.
        }

        return body;
    }

    /// <summary>
    /// Builds the request the worker is sent.
    /// </summary>
    /// <remarks>
    /// Internal rather than private so the bytes can be asserted directly. What reaches the worker
    /// is the thing that was wrong — an image was parsed correctly and then dropped here — and a
    /// test of the translator alone would have stayed green through all of it.
    /// </remarks>
    /// <param name="request">The canonical request.</param>
    /// <returns>The worker-shaped payload.</returns>
    internal static ChatRequestDto BuildRequest(InferenceRequest request)
    {
        var payload = new ChatRequestDto();

        foreach (var message in request.Messages)
        {
            var dto = new ChatMessageDto
            {
                Role = message.Role switch
                {
                    ChatRole.System => "system",
                    ChatRole.Assistant => "assistant",
                    ChatRole.Tool => "tool",
                    _ => "user",
                },
                Content = BuildContent(message.Content),
                ToolCallId = message.ToolCallId,
                ReasoningContent = message.ReasoningContent,
            };

            if (message.ToolCalls is { Count: > 0 } calls)
            {
                dto.ToolCalls = [];
                foreach (var call in calls)
                {
                    dto.ToolCalls.Add(new HistoryToolCallDto
                    {
                        Id = call.Id,
                        Function = new HistoryFunctionDto
                        {
                            Name = call.ToolName,
                            Arguments = call.ArgumentsJson,
                        },
                    });
                }
            }

            payload.Messages.Add(dto);
        }

        if (request.Sampling is { } sampling)
        {
            payload.Temperature = sampling.Temperature;
            payload.TopP = sampling.TopP;
            payload.TopK = sampling.TopK;
            payload.RepeatPenalty = sampling.RepeatPenalty;
            payload.FrequencyPenalty = sampling.FrequencyPenalty;
            payload.MaxTokens = sampling.MaxTokens;
            payload.Seed = sampling.Seed;
            payload.Stop = sampling.StopSequences.Count > 0 ? [.. sampling.StopSequences] : null;
            payload.ReasoningEffort = sampling.ReasoningEffort;
            payload.ReasoningBudgetTokens = sampling.ReasoningBudgetTokens;
        }

        // Schemas and grammars are handed to the worker untouched. Compiling a schema to a grammar
        // here would duplicate work llama.cpp already does, and do it worse.
        switch (request.Constraint)
        {
            case OutputConstraint.JsonSchema schema:
                payload.JsonSchema = JsonDocument.Parse(schema.Schema).RootElement.Clone();
                break;
            case OutputConstraint.Grammar grammar:
                payload.Grammar = grammar.Gbnf;
                break;
        }

        request.ToolChoice?.Validate(request.Tools);

        // Without this the worker has no tools to choose from and will answer in prose, so the
        // caller's tool definitions would be silently ignored rather than refused. llama-server
        // parses the call out of the model's output and streams the arguments back as incremental
        // deltas, which is why nothing here has to reassemble them.
        //
        // For ToolChoice.Named, narrowing `tools` to the single matched declaration paired with
        // string `tool_choice: "required"` enforces the exact function on both llama.cpp v1.0
        // (b12359, which silently downgrades object-valued `tool_choice` to `"auto"`) and v1.1+/v1.2+.
        if (request.ToolChoice is not ToolChoice.None && request.Tools is { Count: > 0 } tools)
        {
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in tools)
            {
                if (!seenNames.Add(tool.Name))
                {
                    throw new ArgumentException($"Duplicate tool name '{tool.Name}' in Tools.", nameof(request));
                }
            }

            var offered = request.ToolChoice is ToolChoice.Named named
                ? tools.Where(tool => string.Equals(tool.Name, named.Name, StringComparison.Ordinal))
                : tools;

            payload.Tools = [];
            foreach (var tool in offered)
            {
                payload.Tools.Add(new ToolSpecDto
                {
                    Function = new ToolFunctionSpecDto
                    {
                        Name = tool.Name,
                        Description = tool.Description,
                        Parameters = JsonDocument.Parse(tool.ParametersSchema).RootElement.Clone(),
                    },
                });
            }

            if (request.ToolChoice is ToolChoice.Required or ToolChoice.Named)
            {
                payload.ToolChoice = JsonValue.Create("required");
            }
        }

        return payload;
    }
}
