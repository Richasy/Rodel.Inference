using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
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
    [JsonPropertyName("role")]
    public string Role { get; set; } = "user";

    [JsonPropertyName("content")]
    public string Content { get; set; } = string.Empty;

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

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ChatRequestDto))]
[JsonSerializable(typeof(EmbeddingRequestDto))]
[JsonSerializable(typeof(EmbeddingResponseDto))]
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
    private readonly Uri _baseAddress;
    private readonly LlamaServerMemoryReport _memory;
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
        _baseAddress = baseAddress;
        _job = job;
        _memory = memory;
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
    public Uri BaseAddress => _baseAddress;

    /// <summary>What the worker reported allocating, as it loaded.</summary>
    /// <remarks>
    /// This is the measurement the pre-load estimate is reconciled against. See ADR 0003 D3.
    /// </remarks>
    public LlamaServerMemoryReport Memory => _memory;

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
            _memory.DeviceMemoryBytes(),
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

            using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(_baseAddress, "v1/embeddings"))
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
        var payload = BuildRequest(request);

        using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(_baseAddress, "v1/chat/completions"))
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
                    response.StatusCode is HttpStatusCode.ServiceUnavailable
                        ? InferenceErrorKind.ModelLoadFailed
                        : InferenceErrorKind.Internal,
                    $"Worker returned {(int)response.StatusCode}.",
                    body));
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

    private static ChatRequestDto BuildRequest(InferenceRequest request)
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
                Content = string.Concat(message.Content.OfType<ContentPart.Text>().Select(t => t.Value)),
                ToolCallId = message.ToolCallId,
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
            payload.MaxTokens = sampling.MaxTokens;
            payload.Seed = sampling.Seed;
            payload.Stop = sampling.StopSequences.Count > 0 ? [.. sampling.StopSequences] : null;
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

        // Without this the worker has no tools to choose from and will answer in prose, so the
        // caller's tool definitions would be silently ignored rather than refused. llama-server
        // parses the call out of the model's output and streams the arguments back as incremental
        // deltas, which is why nothing here has to reassemble them.
        if (request.Tools is { Count: > 0 } tools)
        {
            payload.Tools = [];
            foreach (var tool in tools)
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
        }

        return payload;
    }
}
