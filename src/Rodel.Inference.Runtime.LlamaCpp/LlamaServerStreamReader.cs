// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.LlamaCpp;

internal sealed class ChatChunkDto
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("created")]
    public long Created { get; set; }

    [JsonPropertyName("choices")]
    public List<ChoiceDto>? Choices { get; set; }

    [JsonPropertyName("usage")]
    public UsageDto? Usage { get; set; }

    /// <summary>
    /// The backend's own timing block, which is where the prefix-cache hit and the rates live.
    /// </summary>
    /// <remarks>
    /// Not part of the OpenAI shape. <c>llama-server</c> attaches it to the final chunk and reports
    /// the reused prefix as <c>cache_n</c>; OpenAI's own equivalent, <c>cached_tokens</c>, sits under
    /// <c>usage.prompt_tokens_details</c> and llama-server does not fill it. The same block is the
    /// only channel carrying how long the work took, so it is also where a throughput figure can
    /// come from at all. It is attached whenever <c>prompt_n >= 0</c>, which is every final chunk —
    /// <c>timings_per_token</c> only governs the <em>intermediate</em> ones.
    /// </remarks>
    [JsonPropertyName("timings")]
    public TimingsDto? Timings { get; set; }
}

internal sealed class TimingsDto
{
    /// <summary>Prompt tokens served from a reused KV prefix rather than recomputed.</summary>
    [JsonPropertyName("cache_n")]
    public int CacheTokens { get; set; }

    /// <summary>Prompt tokens the backend actually computed.</summary>
    /// <remarks>
    /// Read rather than derived from the usage block. Upstream keeps three separate counters — the
    /// task's token count, the reused prefix length and this one, incremented as chunks are
    /// processed — so "total minus cached" is an assumption about truncation and context shifting
    /// rather than a fact, and this field is stated.
    /// </remarks>
    [JsonPropertyName("prompt_n")]
    public int? PromptTokensProcessed { get; set; }

    /// <summary>Wall time spent processing the prompt.</summary>
    /// <remarks>
    /// Nullable because these are doubles on the wire and the C++ JSON writer emits a non-finite
    /// value as <c>null</c>. Only the raw accumulated durations are read here, never upstream's
    /// derived <c>per_second</c> and <c>per_token_ms</c> quotients: those are the ones that can be
    /// non-finite, and a rate cannot be summed across turns anyway.
    /// </remarks>
    [JsonPropertyName("prompt_ms")]
    public double? PromptMilliseconds { get; set; }

    /// <summary>Wall time spent generating.</summary>
    [JsonPropertyName("predicted_ms")]
    public double? CompletionMilliseconds { get; set; }

    [JsonPropertyName("draft_n")]
    public int? DraftTokens { get; set; }

    [JsonPropertyName("draft_n_accepted")]
    public int? AcceptedDraftTokens { get; set; }
}

internal sealed class ChoiceDto
{
    [JsonPropertyName("delta")]
    public DeltaDto? Delta { get; set; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; set; }
}

internal sealed class DeltaDto
{
    [JsonPropertyName("content")]
    public string? Content { get; set; }

    [JsonPropertyName("reasoning_content")]
    public string? ReasoningContent { get; set; }

    [JsonPropertyName("tool_calls")]
    public List<ToolCallDto>? ToolCalls { get; set; }
}

internal sealed class ToolCallDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("function")]
    public FunctionDto? Function { get; set; }
}

internal sealed class FunctionDto
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("arguments")]
    public string? Arguments { get; set; }
}

internal sealed class UsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }
}

internal sealed class ErrorEnvelopeDto
{
    [JsonPropertyName("error")]
    public ErrorDto? Error { get; set; }
}

internal sealed class ErrorDto
{
    [JsonPropertyName("code")]
    public int Code { get; set; }

    [JsonPropertyName("message")]
    public string? Message { get; set; }

    [JsonPropertyName("type")]
    public string? Type { get; set; }
}

[JsonSerializable(typeof(ChatChunkDto))]
[JsonSerializable(typeof(ErrorEnvelopeDto))]
internal sealed partial class LlamaServerJsonContext : JsonSerializerContext;

/// <summary>
/// Translates a <c>llama-server</c> chat completion stream into the canonical event stream.
/// </summary>
/// <remarks>
/// <para>
/// This is the seam ADR 0001 D5 is built around. Every backend produces this one stream, and each
/// wire protocol renders it independently, so the cost is backends plus protocols rather than
/// backends times protocols.
/// </para>
/// <para>
/// Written as a static translation over a line reader so it can be tested against captured SSE text
/// without a process, a model or a GPU.
/// </para>
/// </remarks>
public static class LlamaServerStreamReader
{
    private const string DataPrefix = "data: ";
    private const string DoneMarker = "[DONE]";

    /// <summary>
    /// Reads server-sent events and yields canonical inference events.
    /// </summary>
    /// <param name="reader">The response body.</param>
    /// <param name="model">The model serving the request.</param>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The canonical event stream.</returns>
    public static async IAsyncEnumerable<InferenceEvent> ReadAsync(
        TextReader reader,
        ModelId model,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentNullException.ThrowIfNull(model);

        var started = false;
        var openToolCalls = new Dictionary<int, string>();
        InferenceUsage? usage = null;
        var finishReason = InferenceFinishReason.Stop;
        var sawDone = false;

        while (!cancellationToken.IsCancellationRequested)
        {
            var line = await reader.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            if (line is null)
            {
                break;
            }

            if (line.Length == 0)
            {
                // Blank lines separate events and carry no payload.
                continue;
            }

            if (!line.StartsWith(DataPrefix, StringComparison.Ordinal))
            {
                // A body that is not SSE at all is an error response; surface it rather than
                // silently ending the stream with no output.
                if (TryReadError(line, out var failure))
                {
                    yield return new InferenceEvent.Failed(failure);
                    yield break;
                }

                continue;
            }

            var payload = line[DataPrefix.Length..];
            if (payload == DoneMarker)
            {
                sawDone = true;
                break;
            }

            ChatChunkDto? chunk = null;
            InferenceError? parseFailure = null;
            try
            {
                chunk = JsonSerializer.Deserialize(payload, LlamaServerJsonContext.Default.ChatChunkDto);
            }
            catch (JsonException)
            {
                parseFailure = new InferenceError(
                    InferenceErrorKind.Internal,
                    "The worker sent a malformed stream chunk.",
                    payload);
            }

            if (parseFailure is not null)
            {
                yield return new InferenceEvent.Failed(parseFailure);
                yield break;
            }

            if (chunk is null)
            {
                continue;
            }

            if (!started)
            {
                started = true;
                yield return new InferenceEvent.Started(
                    chunk.Id ?? Guid.NewGuid().ToString("N"),
                    model,
                    chunk.Created > 0
                        ? DateTimeOffset.FromUnixTimeSeconds(chunk.Created)
                        : DateTimeOffset.UtcNow);
            }

            if (chunk.Usage is { } reported)
            {
                // The cache count and the durations ride on the backend's timings block rather than
                // in usage, and they arrive on the same final chunk. Carried through so the OpenAI
                // surface can report prompt_tokens_details.cached_tokens, which is the one
                // observable that says prefix caching is working at all, and so anything above can
                // state a throughput without timing the stream itself.
                usage = new InferenceUsage(
                    reported.PromptTokens,
                    reported.CompletionTokens,
                    chunk.Timings?.CacheTokens ?? 0,
                    chunk.Timings?.PromptTokensProcessed,
                    chunk.Timings?.PromptMilliseconds,
                    chunk.Timings?.CompletionMilliseconds)
                {
                    DraftTokens = chunk.Timings?.DraftTokens,
                    AcceptedDraftTokens = chunk.Timings?.AcceptedDraftTokens,
                };
            }

            foreach (var choice in chunk.Choices ?? [])
            {
                if (choice.Delta?.ReasoningContent is { Length: > 0 } reasoning)
                {
                    yield return new InferenceEvent.ReasoningDelta(reasoning);
                }

                if (choice.Delta?.Content is { Length: > 0 } content)
                {
                    yield return new InferenceEvent.TextDelta(content);
                }

                foreach (var call in choice.Delta?.ToolCalls ?? [])
                {
                    // A tool call announces itself once, with an id and a name, and then streams
                    // argument fragments that carry neither. Correlating by index is what lets the
                    // fragments be attributed, and is why parallel calls work at all.
                    if (!openToolCalls.TryGetValue(call.Index, out var callId))
                    {
                        callId = call.Id ?? $"call_{call.Index}";
                        openToolCalls[call.Index] = callId;

                        yield return new InferenceEvent.ToolCallStarted(
                            callId,
                            call.Index,
                            call.Function?.Name ?? string.Empty);
                    }

                    if (call.Function?.Arguments is { Length: > 0 } arguments)
                    {
                        yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
                    }
                }

                if (choice.FinishReason is { Length: > 0 } reason)
                {
                    finishReason = ParseFinishReason(reason);
                }
            }
        }

        cancellationToken.ThrowIfCancellationRequested();

        foreach (var callId in openToolCalls.Values)
        {
            yield return new InferenceEvent.ToolCallCompleted(callId);
        }

        if (usage is { } final)
        {
            yield return new InferenceEvent.UsageReported(final);
        }

        // A stream that ends without [DONE] was truncated. Reporting it as a clean completion would
        // hand callers a silently short answer, which is worse than an explicit failure.
        if (!sawDone && started)
        {
            yield return new InferenceEvent.Failed(new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                "The worker closed the stream before it completed."));
            yield break;
        }

        yield return new InferenceEvent.Completed(finishReason, usage);
    }

    private static InferenceFinishReason ParseFinishReason(string reason) => reason switch
    {
        "length" => InferenceFinishReason.Length,
        "tool_calls" => InferenceFinishReason.ToolCalls,
        _ => InferenceFinishReason.Stop,
    };

    private static bool TryReadError(string line, out InferenceError error)
    {
        error = null!;

        if (!line.StartsWith('{'))
        {
            return false;
        }

        try
        {
            var envelope = JsonSerializer.Deserialize(line, LlamaServerJsonContext.Default.ErrorEnvelopeDto);
            if (envelope?.Error is not { } failure)
            {
                return false;
            }

            error = new InferenceError(
                MapErrorKind(failure.Code, failure.Type),
                failure.Message ?? "The worker reported an error.",
                failure.Type);

            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static InferenceErrorKind MapErrorKind(int code, string? type) => (code, type) switch
    {
        (401 or 403, _) => InferenceErrorKind.Unauthorized,
        (503, _) => InferenceErrorKind.ModelLoadFailed,
        ( >= 400 and < 500, _) => InferenceErrorKind.InvalidRequest,
        _ => InferenceErrorKind.Internal,
    };
}
