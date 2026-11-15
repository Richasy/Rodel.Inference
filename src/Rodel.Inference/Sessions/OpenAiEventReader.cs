// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Reads an OpenAI event stream back into the canonical events it was rendered from.
/// </summary>
/// <remarks>
/// <para>
/// The point of coming back to <see cref="InferenceEvent"/> rather than straight to the
/// consumer-facing types is that everything above this line is then written once. A client that
/// translated the wire format directly into <c>ChatResponseUpdate</c> would be a second, independent
/// rendering of the same conversation, kept in step with the in-process one by nothing but care.
/// </para>
/// <para>
/// Two details of the daemon's rendering shape this reader, and both are load-bearing:
/// </para>
/// <para>
/// <b>Usage arrives after the finish frame.</b> The specification puts token counts in a trailing
/// chunk whose <c>choices</c> array is empty, so a <see cref="InferenceEvent.Completed"/> emitted
/// the moment <c>finish_reason</c> is seen would always report no usage. The finish reason is
/// therefore held until the stream terminates.
/// </para>
/// <para>
/// <b>Chat Completions has no "this tool call is complete" marker.</b> There is nothing to render
/// <see cref="InferenceEvent.ToolCallCompleted"/> as, so it does not survive the wire and is not
/// reconstructed. Anything downstream that needs to know a call is finished must take that from the
/// end of the response, which is what the OpenAI adapter in <c>Microsoft.Extensions.AI</c> does too.
/// </para>
/// </remarks>
internal sealed class OpenAiEventReader
{
    /// <summary>The payload of the frame that terminates every OpenAI-compatible stream.</summary>
    public const string DonePayload = "[DONE]";

    private readonly Dictionary<int, string> _callIds = [];
    private InferenceFinishReason? _finish;
    private InferenceUsage? _usage;
    private bool _failed;

    /// <summary>
    /// Turns one frame payload into the canonical events it carries.
    /// </summary>
    /// <param name="payload">The text after <c>data: </c>, excluding the frame terminator.</param>
    /// <returns>Zero or more events, in order.</returns>
    public IEnumerable<InferenceEvent> Read(string payload)
    {
        if (string.IsNullOrWhiteSpace(payload) || payload == DonePayload)
        {
            return [];
        }

        WireChunk? chunk;
        try
        {
            chunk = JsonSerializer.Deserialize(payload, ClientWireContext.Default.WireChunk);
        }
        catch (JsonException)
        {
            // A frame this reader cannot parse is not a reason to lose the frames around it. The
            // stream still terminates, and a genuinely broken daemon fails the handshake instead.
            return [];
        }

        return chunk is null ? [] : Interpret(chunk);
    }

    /// <summary>
    /// Emits whatever was held back until the stream ended.
    /// </summary>
    /// <param name="terminated">Whether the terminal marker was actually seen.</param>
    /// <returns>The terminal event, or nothing when the stream already failed.</returns>
    /// <remarks>
    /// A stream that stopped without its terminal marker was cut off, and reporting that as a normal
    /// stop would hand back a silently truncated answer — the worst possible failure for a caller,
    /// because nothing distinguishes it from the model finishing. A dead service, a closed
    /// connection and a proxy timing out all arrive here as an early end of stream.
    /// </remarks>
    public IEnumerable<InferenceEvent> Complete(bool terminated)
    {
        if (_failed)
        {
            yield break;
        }

        if (!terminated)
        {
            yield return new InferenceEvent.Failed(new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                "The service closed the response before it was complete."));

            yield break;
        }

        yield return new InferenceEvent.Completed(_finish ?? InferenceFinishReason.Stop, _usage);
    }

    private static InferenceFinishReason ToFinishReason(string reason) => reason switch
    {
        "length" => InferenceFinishReason.Length,
        "tool_calls" => InferenceFinishReason.ToolCalls,
        _ => InferenceFinishReason.Stop,
    };

    private static InferenceErrorKind ToErrorKind(string? type) => type switch
    {
        "invalid_request_error" => InferenceErrorKind.InvalidRequest,
        "not_found_error" => InferenceErrorKind.ModelNotFound,
        "authentication_error" => InferenceErrorKind.Unauthorized,
        _ => InferenceErrorKind.Internal,
    };

    private IEnumerable<InferenceEvent> Interpret(WireChunk chunk)
    {
        if (chunk.Error is { } error)
        {
            _failed = true;
            yield return new InferenceEvent.Failed(
                new InferenceError(ToErrorKind(error.Type), error.Message ?? "The service reported a failure."));
            yield break;
        }

        if (chunk.Usage is { } usage)
        {
            // The cached count was previously dropped here, so a client attached to a service could
            // never see that prefix caching was working while the daemon had already rendered it.
            _usage = new InferenceUsage(
                usage.PromptTokens,
                usage.CompletionTokens,
                usage.PromptTokensDetails?.CachedTokens ?? 0,
                chunk.Timings?.PromptTokens,
                chunk.Timings?.PromptMilliseconds,
                chunk.Timings?.PredictedMilliseconds)
            {
                DraftTokens = chunk.Timings?.DraftTokens,
                AcceptedDraftTokens = chunk.Timings?.AcceptedDraftTokens,
            };
        }

        foreach (var choice in chunk.Choices ?? [])
        {
            foreach (var evt in InterpretChoice(chunk, choice))
            {
                yield return evt;
            }
        }
    }

    private IEnumerable<InferenceEvent> InterpretChoice(WireChunk chunk, WireChunkChoice choice)
    {
        if (choice.Delta is { } delta)
        {
            if (delta.Role is { Length: > 0 })
            {
                // The daemon announces the role once, in a frame carrying no content, which is
                // exactly where the canonical stream starts. The identifiers are read back off the
                // wire rather than invented, so the response a caller sees is the one the daemon
                // logged. The digest is the one thing that cannot come back: Chat Completions has
                // nowhere to put it, so an attached engine knows the model by name only.
                yield return new InferenceEvent.Started(
                    chunk.Id ?? string.Empty,
                    new ModelId { Name = chunk.Model ?? string.Empty },
                    DateTimeOffset.FromUnixTimeSeconds(chunk.Created));
            }

            if (delta.Content is { Length: > 0 } content)
            {
                yield return new InferenceEvent.TextDelta(content);
            }

            if (delta.ReasoningContent is { Length: > 0 } reasoning)
            {
                yield return new InferenceEvent.ReasoningDelta(reasoning);
            }

            foreach (var call in delta.ToolCalls ?? [])
            {
                foreach (var evt in InterpretToolCall(call))
                {
                    yield return evt;
                }
            }
        }

        if (choice.FinishReason is { Length: > 0 } reason)
        {
            _finish = ToFinishReason(reason);
        }
    }

    private IEnumerable<InferenceEvent> InterpretToolCall(WireToolCall call)
    {
        // Fragments after the first carry only the index, so the identifier announced with the name
        // is what correlates them. Keying by index is what the OpenAI adapter in
        // Microsoft.Extensions.AI does for the same reason.
        if (call.Id is { Length: > 0 } id)
        {
            _callIds[call.Index] = id;
        }

        if (!_callIds.TryGetValue(call.Index, out var callId))
        {
            yield break;
        }

        if (call.Function?.Name is { Length: > 0 } name)
        {
            yield return new InferenceEvent.ToolCallStarted(callId, call.Index, name);
        }

        if (call.Function?.Arguments is { Length: > 0 } arguments)
        {
            yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
        }
    }
}
