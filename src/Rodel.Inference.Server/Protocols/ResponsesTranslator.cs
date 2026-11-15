// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Everything a response echoes back about the request that produced it.
/// </summary>
/// <remarks>
/// Carried separately from <see cref="InferenceRequest"/> because none of it reaches the model: the
/// <c>Response</c> object is required to restate the configuration it ran under, and the request
/// fields are echoed as the raw JSON they arrived as so an echo cannot drift from what was sent.
/// </remarks>
internal sealed record ResponsesEnvelope
{
    /// <summary>The response identifier, echoed by every event.</summary>
    public required string Id { get; init; }

    /// <summary>The model actually serving the request.</summary>
    public required string Model { get; init; }

    /// <summary>Unix seconds at which the response was created.</summary>
    public required long CreatedAt { get; init; }

    /// <summary>The request's top-level instructions, or null.</summary>
    public string? Instructions { get; init; }

    /// <summary>The generation budget the caller set, or null.</summary>
    public int? MaxOutputTokens { get; init; }

    /// <summary>The sampling temperature the caller set, or null.</summary>
    public float? Temperature { get; init; }

    /// <summary>The nucleus threshold the caller set, or null.</summary>
    public float? TopP { get; init; }

    /// <summary>The <c>text</c> configuration, verbatim.</summary>
    public RawJson Text { get; init; } = ResponsesJsonValues.DefaultTextConfig;

    /// <summary>The <c>tool_choice</c> value, verbatim.</summary>
    public RawJson ToolChoice { get; init; } = ResponsesJsonValues.AutoToolChoice;

    /// <summary>The <c>tools</c> array, verbatim.</summary>
    public RawJson Tools { get; init; } = RawJson.EmptyArray;
}

/// <summary>
/// Renders the canonical event stream as an OpenAI Responses response, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Rendered from the canonical stream, not converted into Chat Completions and back. llama.cpp
/// rewrites a Responses request into a Chat one and renders the result through the Chat path
/// (<c>server_chat_convert_responses_to_chatcmpl</c>), which is why four fields the specification
/// marks required — <c>sequence_number</c>, <c>output_index</c>, <c>content_index</c> and
/// <c>logprobs</c> — have nowhere to come from and are simply absent.
/// </para>
/// <para>
/// The streaming and non-streaming shapes are produced by driving one item sequencer. A streamed
/// event's <c>output_index</c> and <c>content_index</c> are subscripts into the response both SDK
/// accumulators are building, so the two shapes are one fact and computing them twice is how they
/// come to disagree.
/// </para>
/// </remarks>
internal static partial class ResponsesTranslator
{
    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="envelope">What the response echoes about the request.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    /// <remarks>
    /// There is no terminal <c>data: [DONE]</c> marker, and adding one is not a cosmetic mistake:
    /// Codex CLI fails to parse it, then ends the session reporting success with no output and no
    /// tools run — BerriAI/litellm
    /// <see href="https://github.com/BerriAI/litellm/issues/14846">#14846</see>.
    /// </remarks>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        ResponsesEnvelope envelope,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(envelope);

        var items = new ItemSequencer(envelope.Id);
        var sequence = 0;
        var finished = false;
        InferenceUsage? usage = null;

        // Emitted before the first canonical event rather than in response to one. Both official
        // accumulators throw outright if the first event they see is anything else: the Python SDK
        // raises RuntimeError("Expected to have received 'response.created' ...") and the Node SDK
        // throws OpenAIError. A worker that fails before it starts would otherwise open the stream
        // with a failure event and take the client's SDK down with it.
        yield return Lifecycle("response.created", "in_progress", envelope, [], null, null, null, ref sequence);
        yield return Lifecycle("response.in_progress", "in_progress", envelope, [], null, null, null, ref sequence);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // token, so a renderer that only forwards it keeps producing frames for a client that
            // has gone away — which is the defect llama.cpp's Responses endpoint still has,
            // ggml-org/llama.cpp#19173.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started:
                    break;

                case InferenceEvent.TextDelta text:
                    foreach (var frame in Render(items.Text(text.Text), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    foreach (var frame in Render(items.Reasoning(reasoning.Text), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallStarted call:
                    foreach (var frame in Render(items.StartTool(call.CallId, call.ToolName), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    foreach (var frame in Render(
                        items.ToolArguments(arguments.CallId, arguments.ArgumentsJson),
                        ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;

                    foreach (var frame in Close(items, envelope, completed.Reason, usage, ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.Failed failure:
                    // A failure after the headers are sent cannot become a status code. It is the
                    // terminal lifecycle event, carrying the whole response with `error` populated,
                    // rather than the bare `error` event: the accumulators settle their snapshot on
                    // a lifecycle event, and a bare error carries no response to settle.
                    foreach (var frame in Render(items.CloseOpen(), ref sequence))
                    {
                        yield return frame;
                    }

                    yield return Lifecycle(
                        "response.failed",
                        "failed",
                        envelope,
                        items.Materialize(),
                        null,
                        ToError(failure.Error),
                        ToUsage(usage),
                        ref sequence);
                    yield break;
            }
        }

        // A source that stopped without a terminal event still has to leave a well-formed stream
        // behind: both SDKs raise when asked for the final response having never seen a terminal
        // lifecycle event.
        if (!finished)
        {
            foreach (var frame in Close(items, envelope, InferenceFinishReason.Stop, usage, ref sequence))
            {
                yield return frame;
            }
        }
    }

    /// <summary>
    /// Collects a canonical stream into one complete response.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="envelope">What the response echoes about the request.</param>
    /// <returns>The response, or the failure that ended the stream.</returns>
    public static (ResponsesResponseDto? Response, InferenceError? Error) ToResponse(
        IEnumerable<InferenceEvent> events,
        ResponsesEnvelope envelope)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(envelope);

        var items = new ItemSequencer(envelope.Id);
        InferenceUsage? usage = null;
        var reason = InferenceFinishReason.Stop;

        foreach (var evt in events)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    Drain(items.Text(text.Text));
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    Drain(items.Reasoning(reasoning.Text));
                    break;

                case InferenceEvent.ToolCallStarted call:
                    Drain(items.StartTool(call.CallId, call.ToolName));
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    Drain(items.ToolArguments(arguments.CallId, arguments.ArgumentsJson));
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    usage = completed.Usage ?? usage;
                    reason = completed.Reason;
                    break;

                case InferenceEvent.Failed failure:
                    return (null, failure.Error);
            }
        }

        Drain(items.CloseOpen());

        return (
            Build(
                StatusOf(reason),
                envelope,
                items.Materialize(),
                IncompleteDetails(reason),
                null,
                ToUsage(usage)),
            null);
    }

    private static List<string> Close(
        ItemSequencer items,
        ResponsesEnvelope envelope,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        ref int sequence)
    {
        var frames = new List<string>();

        foreach (var frame in Render(items.CloseOpen(), ref sequence))
        {
            frames.Add(frame);
        }

        var status = StatusOf(reason);

        // The event name follows the status rather than the reason. There is no `response.cancelled`
        // in the specification's event union — `cancelled` exists only as a status — and the Node
        // accumulator ends its event switch in assertNever, so inventing one would throw inside the
        // client. Sending nothing is worse still: a client that is still connected waits for a
        // terminal event forever. `response.incomplete` is the one event whose name does not claim
        // the response finished.
        frames.Add(Lifecycle(
            status is "completed" ? "response.completed" : "response.incomplete",
            status,
            envelope,
            items.Materialize(),
            IncompleteDetails(reason),
            null,
            ToUsage(usage),
            ref sequence));

        return frames;
    }

    /// <summary>
    /// Maps a canonical finish reason onto the response status.
    /// </summary>
    /// <remarks>
    /// A truncated response is <c>incomplete</c>, never <c>completed</c>. Reporting the latter made
    /// the official Node SDK throw <c>SyntaxError: Unterminated string in JSON</c>, because it
    /// parses the accumulated text believing the model finished — openai/openai-node
    /// <see href="https://github.com/openai/openai-node/pull/1852">#1852</see>, fixing #1839. Both
    /// upstream implementations hard-code <c>completed</c>.
    /// </remarks>
    private static string StatusOf(InferenceFinishReason reason) => reason switch
    {
        InferenceFinishReason.Length => "incomplete",
        InferenceFinishReason.Cancelled => "cancelled",
        _ => "completed",
    };

    private static ResponsesIncompleteDetailsDto? IncompleteDetails(InferenceFinishReason reason)
        => reason is InferenceFinishReason.Length
            ? new ResponsesIncompleteDetailsDto { Reason = "max_output_tokens" }
            : null;

    private static ResponsesErrorDto ToError(InferenceError error) => new()
    {
        // Drawn from the specification's closed enumeration, which is mostly about images. Only
        // three of its members describe anything a local daemon can fail with.
        Code = error.Kind switch
        {
            InferenceErrorKind.InvalidRequest => "invalid_prompt",
            InferenceErrorKind.Overloaded => "rate_limit_exceeded",
            _ => "server_error",
        },
        Message = error.Detail is { Length: > 0 } detail ? $"{error.Message} {Trim(detail)}" : error.Message,
    };

    private static string Trim(string detail)
    {
        const int Limit = 400;
        var single = detail.ReplaceLineEndings(" ").Trim();
        return single.Length <= Limit ? single : single[..Limit] + "...";
    }

    private static ResponsesUsageDto? ToUsage(InferenceUsage? usage) => usage is { } counts
        ? new ResponsesUsageDto
        {
            InputTokens = counts.PromptTokens,
            InputTokensDetails = new ResponsesInputTokensDetailsDto { CachedTokens = counts.CachedPromptTokens },
            OutputTokens = counts.CompletionTokens,
            TotalTokens = counts.TotalTokens,
        }
        : null;

    private static ResponsesResponseDto Build(
        string status,
        ResponsesEnvelope envelope,
        List<ResponsesOutputItemDto> output,
        ResponsesIncompleteDetailsDto? incomplete,
        ResponsesErrorDto? error,
        ResponsesUsageDto? usage) => new()
        {
            Id = envelope.Id,
            CreatedAt = envelope.CreatedAt,
            Status = status,
            Error = error,
            IncompleteDetails = incomplete,
            Instructions = envelope.Instructions,
            MaxOutputTokens = envelope.MaxOutputTokens,
            Model = envelope.Model,
            Output = output,
            Temperature = envelope.Temperature,
            Text = envelope.Text,
            ToolChoice = envelope.ToolChoice,
            Tools = envelope.Tools,
            TopP = envelope.TopP,
            Usage = usage,
        };

    private static string Lifecycle(
        string type,
        string status,
        ResponsesEnvelope envelope,
        List<ResponsesOutputItemDto> output,
        ResponsesIncompleteDetailsDto? incomplete,
        ResponsesErrorDto? error,
        ResponsesUsageDto? usage,
        ref int sequence) => Frame(type, JsonSerializer.Serialize(
            new ResponsesLifecycleEventDto
            {
                Type = type,
                SequenceNumber = sequence++,
                Response = Build(status, envelope, output, incomplete, error, usage),
            },
            ResponsesJson.Lifecycle));

    private static List<string> Render(IEnumerable<ItemEvent> events, ref int sequence)
    {
        var frames = new List<string>();

        foreach (var evt in events)
        {
            frames.Add(Render(evt, sequence++));
        }

        return frames;
    }

    private static string Render(ItemEvent evt, int sequence) => evt.Kind switch
    {
        ItemEventKind.ItemAdded or ItemEventKind.ItemDone => Frame(
            evt.Kind is ItemEventKind.ItemAdded ? "response.output_item.added" : "response.output_item.done",
            JsonSerializer.Serialize(
                new ResponsesOutputItemEventDto
                {
                    Type = evt.Kind is ItemEventKind.ItemAdded
                        ? "response.output_item.added"
                        : "response.output_item.done",
                    SequenceNumber = sequence,
                    OutputIndex = evt.OutputIndex,
                    Item = evt.Item!,
                },
                ResponsesJson.OutputItem)),

        ItemEventKind.PartAdded or ItemEventKind.PartDone => Frame(
            evt.Kind is ItemEventKind.PartAdded ? "response.content_part.added" : "response.content_part.done",
            JsonSerializer.Serialize(
                new ResponsesContentPartEventDto
                {
                    Type = evt.Kind is ItemEventKind.PartAdded
                        ? "response.content_part.added"
                        : "response.content_part.done",
                    SequenceNumber = sequence,
                    ItemId = evt.ItemId,
                    OutputIndex = evt.OutputIndex,
                    ContentIndex = evt.ContentIndex,
                    Part = evt.Part!,
                },
                ResponsesJson.ContentPart)),

        ItemEventKind.TextDelta or ItemEventKind.TextDone => RenderText(evt, sequence),

        _ => RenderArguments(evt, sequence),
    };

    private static string RenderText(ItemEvent evt, int sequence)
    {
        var delta = evt.Kind is ItemEventKind.TextDelta;
        var type = (evt.IsReasoning, delta) switch
        {
            (true, true) => "response.reasoning_text.delta",
            (true, false) => "response.reasoning_text.done",
            (false, true) => "response.output_text.delta",
            (false, false) => "response.output_text.done",
        };

        return Frame(type, JsonSerializer.Serialize(
            new ResponsesContentTextEventDto
            {
                Type = type,
                SequenceNumber = sequence,
                ItemId = evt.ItemId,
                OutputIndex = evt.OutputIndex,
                ContentIndex = evt.ContentIndex,
                Delta = delta ? evt.Text : null,
                Text = delta ? null : evt.Text,

                // Required on a text event even when no logprobs were asked for, and absent from a
                // reasoning event. Omitting it is what broke every third-party server against SDK
                // 1.97.1 — openai/openai-python#2489.
                Logprobs = evt.IsReasoning ? null : RawJson.EmptyArray,
            },
            ResponsesJson.ContentText));
    }

    private static string RenderArguments(ItemEvent evt, int sequence)
    {
        var delta = evt.Kind is ItemEventKind.ArgumentsDelta;
        var type = delta
            ? "response.function_call_arguments.delta"
            : "response.function_call_arguments.done";

        return Frame(type, JsonSerializer.Serialize(
            new ResponsesFunctionArgumentsEventDto
            {
                Type = type,
                SequenceNumber = sequence,
                ItemId = evt.ItemId,
                OutputIndex = evt.OutputIndex,
                Delta = delta ? evt.Text : null,
                Arguments = delta ? null : evt.Text,
                Name = delta ? null : evt.Name,
            },
            ResponsesJson.FunctionArguments));
    }

    private static void Drain(IEnumerable<ItemEvent> events)
    {
        foreach (var _ in events)
        {
        }
    }

    private static string Frame(string name, string payload)
        => string.Create(CultureInfo.InvariantCulture, $"event: {name}\ndata: {payload}\n\n");
}
