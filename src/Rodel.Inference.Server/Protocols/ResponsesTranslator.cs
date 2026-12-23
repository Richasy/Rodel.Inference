// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Pipelines;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Everything a response echoes back about the request that produced it.
/// </summary>
/// <remarks>
/// Carried separately from <see cref="InferenceRequest"/> because none of it reaches the model: the
/// <c>Response</c> object is required to restate the configuration it ran under, and the request
/// fields are canonicalized to single-line JSON once on input so an echo cannot drift or split SSE.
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

    /// <summary>The <c>text</c> configuration, canonicalized to compact JSON.</summary>
    public RawJson Text { get; init; } = ResponsesJsonValues.DefaultTextConfig;

    /// <summary>The <c>tool_choice</c> value, canonicalized to compact JSON.</summary>
    public RawJson ToolChoice { get; init; } = ResponsesJsonValues.AutoToolChoice;

    /// <summary>The <c>tools</c> array, canonicalized to compact JSON.</summary>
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
    private static ReadOnlySpan<byte> FrameSuffixUtf8 => "\n\n"u8;

    /// <summary>
    /// Writes a canonical stream directly as UTF-8 SSE frames to an HTTP response <see cref="PipeWriter"/>,
    /// flushing after every frame without intermediate string or DTO allocations on hot deltas.
    /// </summary>
    public static async Task WriteStreamAsync(
        IAsyncEnumerable<InferenceEvent> events,
        PipeWriter output,
        ResponsesEnvelope envelope,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(envelope);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var pending = new List<ItemEvent>(4);
        var items = new ItemSequencer(envelope.Id);
        var sequence = 0;
        var finished = false;
        InferenceUsage? usage = null;

        WriteLifecycleFrame(buffer, jsonWriter, "response.created", "in_progress", envelope, [], null, null, null, sequence++);
        await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);

        WriteLifecycleFrame(buffer, jsonWriter, "response.in_progress", "in_progress", envelope, [], null, null, null, sequence++);
        await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;
                    sequence = await FlushCloseAsync(
                        buffer,
                        jsonWriter,
                        items,
                        pending,
                        envelope,
                        completed.Reason,
                        usage,
                        sequence,
                        output,
                        cancellationToken).ConfigureAwait(false);
                    break;

                case InferenceEvent.Failed failure:
                    items.CloseOpen(pending);
                    sequence = await FlushItemEventsAsync(buffer, jsonWriter, pending, sequence, output, cancellationToken)
                        .ConfigureAwait(false);

                    WriteLifecycleFrame(
                        buffer,
                        jsonWriter,
                        "response.failed",
                        "failed",
                        envelope,
                        items.Materialize(),
                        null,
                        ToError(failure.Error),
                        ToUsage(usage),
                        sequence++);
                    await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
                    return;

                default:
                    ApplyNonTerminalEvent(evt, items, pending, ref usage);
                    if (pending.Count > 0)
                    {
                        sequence = await FlushItemEventsAsync(buffer, jsonWriter, pending, sequence, output, cancellationToken)
                            .ConfigureAwait(false);
                    }

                    break;
            }
        }

        if (!finished)
        {
            await FlushCloseAsync(
                buffer,
                jsonWriter,
                items,
                pending,
                envelope,
                InferenceFinishReason.Stop,
                usage,
                sequence,
                output,
                cancellationToken).ConfigureAwait(false);
        }
    }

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
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(envelope);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var pending = new List<ItemEvent>(4);
        var items = new ItemSequencer(envelope.Id);
        var sequence = 0;
        var finished = false;
        InferenceUsage? usage = null;

        // Emitted before the first canonical event rather than in response to one. Both official
        // accumulators throw outright if the first event they see is anything else: the Python SDK
        // raises RuntimeError("Expected to have received 'response.created' ...") and the Node SDK
        // throws OpenAIError. A worker that fails before it starts would otherwise open the stream
        // with a failure event and take the client's SDK down with it.
        WriteLifecycleFrame(buffer, jsonWriter, "response.created", "in_progress", envelope, [], null, null, null, sequence++);
        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);

        WriteLifecycleFrame(buffer, jsonWriter, "response.in_progress", "in_progress", envelope, [], null, null, null, sequence++);
        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // token, so a renderer that only forwards it keeps producing frames for a client that
            // has gone away — which is the defect llama.cpp's Responses endpoint still has,
            // ggml-org/llama.cpp#19173.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;

                    items.CloseOpen(pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteItemEventFrame(buffer, jsonWriter, pending[i], sequence++);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    WriteTerminalLifecycleFrame(buffer, jsonWriter, items, envelope, completed.Reason, usage, sequence++);
                    yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    break;

                case InferenceEvent.Failed failure:
                    // A failure after the headers are sent cannot become a status code. It is the
                    // terminal lifecycle event, carrying the whole response with `error` populated,
                    // rather than the bare `error` event: the accumulators settle their snapshot on
                    // a lifecycle event, and a bare error carries no response to settle.
                    items.CloseOpen(pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteItemEventFrame(buffer, jsonWriter, pending[i], sequence++);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    WriteLifecycleFrame(
                        buffer,
                        jsonWriter,
                        "response.failed",
                        "failed",
                        envelope,
                        items.Materialize(),
                        null,
                        ToError(failure.Error),
                        ToUsage(usage),
                        sequence++);
                    yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    yield break;

                default:
                    ApplyNonTerminalEvent(evt, items, pending, ref usage);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteItemEventFrame(buffer, jsonWriter, pending[i], sequence++);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;
            }
        }

        // A source that stopped without a terminal event still has to leave a well-formed stream
        // behind: both SDKs raise when asked for the final response having never seen a terminal
        // lifecycle event.
        if (!finished)
        {
            items.CloseOpen(pending);
            for (var i = 0; i < pending.Count; i++)
            {
                WriteItemEventFrame(buffer, jsonWriter, pending[i], sequence++);
                yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
            }

            pending.Clear();
            WriteTerminalLifecycleFrame(buffer, jsonWriter, items, envelope, InferenceFinishReason.Stop, usage, sequence++);
            yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
        }
    }

    /// <summary>Creates an incremental non-streaming accumulator for one response.</summary>
    public static ResponseAccumulator CreateAccumulator(ResponsesEnvelope envelope)
        => new(envelope);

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

        var accumulator = new ResponseAccumulator(envelope);
        foreach (var evt in events)
        {
            if (!accumulator.Accept(evt))
            {
                break;
            }
        }

        return accumulator.Complete();
    }

    /// <summary>Incremental non-streaming accumulator for OpenAI Responses.</summary>
    internal sealed class ResponseAccumulator
    {
        private readonly ResponsesEnvelope _envelope;
        private readonly ItemSequencer _items;
        private InferenceUsage? _usage;
        private InferenceFinishReason _reason = InferenceFinishReason.Stop;
        private InferenceError? _failure;

        public ResponseAccumulator(ResponsesEnvelope envelope)
        {
            ArgumentNullException.ThrowIfNull(envelope);
            _envelope = envelope;
            _items = new ItemSequencer(envelope.Id);
        }

        public bool Accept(InferenceEvent evt)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    _items.Text(text.Text, emit: null);
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    _items.Reasoning(reasoning.Text, emit: null);
                    break;

                case InferenceEvent.ToolCallStarted call:
                    _items.StartTool(call.CallId, call.ToolName, emit: null);
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    _items.ToolArguments(arguments.CallId, arguments.ArgumentsJson, emit: null);
                    break;

                case InferenceEvent.ToolCallCompleted completedTool:
                    _items.CompleteTool(completedTool.CallId, emit: null);
                    break;

                case InferenceEvent.UsageReported reported:
                    _usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    _usage = completed.Usage ?? _usage;
                    _reason = completed.Reason;
                    break;

                case InferenceEvent.Failed failure:
                    _failure = failure.Error;
                    return false;
            }

            return true;
        }

        public (ResponsesResponseDto? Response, InferenceError? Error) Complete()
        {
            if (_failure is not null)
            {
                return (null, _failure);
            }

            _items.CloseOpen(emit: null);

            return (
                Build(
                    StatusOf(_reason),
                    _envelope,
                    _items.Materialize(),
                    IncompleteDetails(_reason),
                    null,
                    ToUsage(_usage)),
                null);
        }
    }

    private static void ApplyNonTerminalEvent(
        InferenceEvent evt,
        ItemSequencer items,
        List<ItemEvent> pending,
        ref InferenceUsage? usage)
    {
        switch (evt)
        {
            case InferenceEvent.TextDelta text:
                items.Text(text.Text, pending);
                break;

            case InferenceEvent.ReasoningDelta reasoning:
                items.Reasoning(reasoning.Text, pending);
                break;

            case InferenceEvent.ToolCallStarted call:
                items.StartTool(call.CallId, call.ToolName, pending);
                break;

            case InferenceEvent.ToolCallArgumentsDelta arguments:
                items.ToolArguments(arguments.CallId, arguments.ArgumentsJson, pending);
                break;

            case InferenceEvent.ToolCallCompleted completedTool:
                items.CompleteTool(completedTool.CallId, pending);
                break;

            case InferenceEvent.UsageReported reported:
                usage = reported.Usage;
                break;
        }
    }

    private static async ValueTask<int> FlushItemEventsAsync(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        List<ItemEvent> pending,
        int sequence,
        PipeWriter output,
        CancellationToken cancellationToken)
    {
        for (var i = 0; i < pending.Count; i++)
        {
            WriteItemEventFrame(buffer, writer, pending[i], sequence++);
            await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        }

        pending.Clear();
        return sequence;
    }

    private static async ValueTask<int> FlushCloseAsync(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ItemSequencer items,
        List<ItemEvent> pending,
        ResponsesEnvelope envelope,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        int sequence,
        PipeWriter output,
        CancellationToken cancellationToken)
    {
        items.CloseOpen(pending);
        sequence = await FlushItemEventsAsync(buffer, writer, pending, sequence, output, cancellationToken)
            .ConfigureAwait(false);

        WriteTerminalLifecycleFrame(buffer, writer, items, envelope, reason, usage, sequence++);
        await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        return sequence;
    }

    private static ValueTask FlushFrameAsync(
        PipeWriter output,
        ReadOnlySpan<byte> frame,
        CancellationToken cancellationToken)
        => JsonShape.FlushFrameAsync(output, frame, cancellationToken);

    private static void WriteTerminalLifecycleFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ItemSequencer items,
        ResponsesEnvelope envelope,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        int sequence)
    {
        var status = StatusOf(reason);

        // The event name follows the status rather than the reason. There is no `response.cancelled`
        // in the specification's event union — `cancelled` exists only as a status — and the Node
        // accumulator ends its event switch in assertNever, so inventing one would throw inside the
        // client. Sending nothing is worse still: a client that is still connected waits for a
        // terminal event forever. `response.incomplete` is the one event whose name does not claim
        // the response finished.
        WriteLifecycleFrame(
            buffer,
            writer,
            status is "completed" ? "response.completed" : "response.incomplete",
            status,
            envelope,
            items.Materialize(),
            IncompleteDetails(reason),
            null,
            ToUsage(usage),
            sequence);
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

    private static void WriteLifecycleFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        string type,
        string status,
        ResponsesEnvelope envelope,
        List<ResponsesOutputItemDto> output,
        ResponsesIncompleteDetailsDto? incomplete,
        ResponsesErrorDto? error,
        ResponsesUsageDto? usage,
        int sequence)
    {
        buffer.ResetWrittenCount();
        buffer.Write("event: "u8);
        buffer.Write(type switch
        {
            "response.created" => "response.created"u8,
            "response.in_progress" => "response.in_progress"u8,
            "response.completed" => "response.completed"u8,
            "response.incomplete" => "response.incomplete"u8,
            _ => "response.failed"u8,
        });
        buffer.Write("\ndata: "u8);
        writer.Reset(buffer);
        JsonSerializer.Serialize(
            writer,
            new ResponsesLifecycleEventDto
            {
                Type = type,
                SequenceNumber = sequence,
                Response = Build(status, envelope, output, incomplete, error, usage),
            },
            ResponsesJson.Lifecycle);
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteItemEventFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ItemEvent evt,
        int sequence)
    {
        buffer.ResetWrittenCount();
        switch (evt.Kind)
        {
            case ItemEventKind.ItemAdded:
            case ItemEventKind.ItemDone:
                var itemAdded = evt.Kind is ItemEventKind.ItemAdded;
                buffer.Write(itemAdded
                    ? "event: response.output_item.added\ndata: "u8
                    : "event: response.output_item.done\ndata: "u8);
                writer.Reset(buffer);
                JsonSerializer.Serialize(
                    writer,
                    new ResponsesOutputItemEventDto
                    {
                        Type = itemAdded ? "response.output_item.added" : "response.output_item.done",
                        SequenceNumber = sequence,
                        OutputIndex = evt.OutputIndex,
                        Item = evt.Item!,
                    },
                    ResponsesJson.OutputItem);
                break;

            case ItemEventKind.PartAdded:
            case ItemEventKind.PartDone:
                var partAdded = evt.Kind is ItemEventKind.PartAdded;
                buffer.Write(partAdded
                    ? "event: response.content_part.added\ndata: "u8
                    : "event: response.content_part.done\ndata: "u8);
                writer.Reset(buffer);
                JsonSerializer.Serialize(
                    writer,
                    new ResponsesContentPartEventDto
                    {
                        Type = partAdded ? "response.content_part.added" : "response.content_part.done",
                        SequenceNumber = sequence,
                        ItemId = evt.ItemId,
                        OutputIndex = evt.OutputIndex,
                        ContentIndex = evt.ContentIndex,
                        Part = evt.Part!,
                    },
                    ResponsesJson.ContentPart);
                break;

            case ItemEventKind.TextDelta:
            case ItemEventKind.TextDone:
                WriteTextEvent(buffer, writer, evt, sequence);
                break;

            default:
                WriteArgumentsEvent(buffer, writer, evt, sequence);
                break;
        }

        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteTextEvent(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ItemEvent evt,
        int sequence)
    {
        var delta = evt.Kind is ItemEventKind.TextDelta;
        ReadOnlySpan<byte> prefix;
        ReadOnlySpan<byte> typeUtf8;

        if (evt.IsReasoning)
        {
            if (delta)
            {
                prefix = "event: response.reasoning_text.delta\ndata: "u8;
                typeUtf8 = "response.reasoning_text.delta"u8;
            }
            else
            {
                prefix = "event: response.reasoning_text.done\ndata: "u8;
                typeUtf8 = "response.reasoning_text.done"u8;
            }
        }
        else if (delta)
        {
            prefix = "event: response.output_text.delta\ndata: "u8;
            typeUtf8 = "response.output_text.delta"u8;
        }
        else
        {
            prefix = "event: response.output_text.done\ndata: "u8;
            typeUtf8 = "response.output_text.done"u8;
        }

        buffer.Write(prefix);
        writer.Reset(buffer);
        writer.WriteStartObject();
        writer.WriteString("type"u8, typeUtf8);
        writer.WriteNumber("sequence_number"u8, sequence);
        writer.WriteString("item_id"u8, evt.ItemId);
        writer.WriteNumber("output_index"u8, evt.OutputIndex);
        writer.WriteNumber("content_index"u8, evt.ContentIndex);
        if (delta)
        {
            writer.WriteString("delta"u8, evt.Text);
        }
        else
        {
            writer.WriteString("text"u8, evt.Text);
        }

        // Required on a text event even when no logprobs were asked for, and absent from a
        // reasoning event. Omitting it is what broke every third-party server against SDK
        // 1.97.1 — openai/openai-python#2489.
        if (!evt.IsReasoning)
        {
            writer.WriteStartArray("logprobs"u8);
            writer.WriteEndArray();
        }

        writer.WriteEndObject();
    }

    private static void WriteArgumentsEvent(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ItemEvent evt,
        int sequence)
    {
        var delta = evt.Kind is ItemEventKind.ArgumentsDelta;
        buffer.Write(delta
            ? "event: response.function_call_arguments.delta\ndata: "u8
            : "event: response.function_call_arguments.done\ndata: "u8);
        writer.Reset(buffer);
        writer.WriteStartObject();
        writer.WriteString(
            "type"u8,
            delta
                ? "response.function_call_arguments.delta"u8
                : "response.function_call_arguments.done"u8);
        writer.WriteNumber("sequence_number"u8, sequence);
        writer.WriteString("item_id"u8, evt.ItemId);
        writer.WriteNumber("output_index"u8, evt.OutputIndex);
        if (delta)
        {
            writer.WriteString("delta"u8, evt.Text);
        }
        else
        {
            writer.WriteString("arguments"u8, evt.Text);
            writer.WriteString("name"u8, evt.Name);
        }

        writer.WriteEndObject();
    }
}
