// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Pipelines;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Renders the canonical event stream as Anthropic Messages, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Pure and synchronous on both sides, for the same reason as the OpenAI surface: a protocol
/// adapter's defects are byte-level, and none of them need a socket to reproduce.
/// </para>
/// <para>
/// The streaming and non-streaming shapes are produced by driving one block sequencer, not by two
/// algorithms that happen to agree. The specification says a streamed block's <c>index</c>
/// "corresponds to its index in the final Message <c>content</c> array", so computing the two
/// separately is precisely how they come to disagree.
/// </para>
/// </remarks>
internal static partial class AnthropicMessagesTranslator
{
    private static ReadOnlySpan<byte> FrameSuffixUtf8 => "\n\n"u8;
    private static ReadOnlySpan<byte> MessageStopFrameUtf8 =>
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"u8;

    private const string MessageStopFrame = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    /// <summary>
    /// Writes a canonical stream directly as UTF-8 SSE frames to an HTTP response <see cref="PipeWriter"/>,
    /// flushing after every frame without retaining generated text history.
    /// </summary>
    public static async Task WriteStreamAsync(
        IAsyncEnumerable<InferenceEvent> events,
        PipeWriter output,
        string responseId,
        string model,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(output);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var pending = new List<BlockEvent>(4);
        var blocks = new BlockSequencer(retainContent: false);
        var started = false;
        var finished = false;
        InferenceUsage? usage = null;

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started:
                    started = true;
                    WriteMessageStartFrame(buffer, jsonWriter, responseId, model);
                    await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
                    break;

                case InferenceEvent.TextDelta text:
                    blocks.Text(text.Text, pending);
                    await FlushBlockEventsAsync(buffer, jsonWriter, pending, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    blocks.Thinking(reasoning.Text, pending);
                    await FlushBlockEventsAsync(buffer, jsonWriter, pending, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.ToolCallStarted call:
                    blocks.StartTool(call.CallId, call.ToolName, pending);
                    await FlushBlockEventsAsync(buffer, jsonWriter, pending, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    blocks.ToolArguments(arguments.CallId, arguments.ArgumentsJson, pending);
                    await FlushBlockEventsAsync(buffer, jsonWriter, pending, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.ToolCallCompleted completedTool:
                    blocks.CompleteTool(completedTool.CallId, pending);
                    await FlushBlockEventsAsync(buffer, jsonWriter, pending, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;
                    await FlushCloseAsync(buffer, jsonWriter, blocks, pending, completed.Reason, usage, output, cancellationToken)
                        .ConfigureAwait(false);
                    break;

                case InferenceEvent.Failed failure:
                    WriteErrorFrame(buffer, jsonWriter, failure.Error);
                    await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
                    return;
            }
        }

        if (!finished && started)
        {
            await FlushCloseAsync(buffer, jsonWriter, blocks, pending, InferenceFinishReason.Stop, usage, output, cancellationToken)
                .ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the message.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var pending = new List<BlockEvent>(4);
        var blocks = new BlockSequencer(retainContent: false);
        var started = false;
        var finished = false;
        InferenceUsage? usage = null;

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // token, so a renderer that only forwards it keeps producing frames for a client that
            // has gone away.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started:
                    started = true;
                    WriteMessageStartFrame(buffer, jsonWriter, responseId, model);
                    yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    break;

                case InferenceEvent.TextDelta text:
                    blocks.Text(text.Text, pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    blocks.Thinking(reasoning.Text, pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;

                case InferenceEvent.ToolCallStarted call:
                    blocks.StartTool(call.CallId, call.ToolName, pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    blocks.ToolArguments(arguments.CallId, arguments.ArgumentsJson, pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;

                case InferenceEvent.ToolCallCompleted completedTool:
                    blocks.CompleteTool(completedTool.CallId, pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;
                    blocks.CloseAll(pending);
                    for (var i = 0; i < pending.Count; i++)
                    {
                        WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                        yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    }

                    pending.Clear();
                    WriteMessageDeltaFrame(buffer, jsonWriter, StopReason(completed.Reason, blocks.HasToolCalls), usage);
                    yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    yield return MessageStopFrame;
                    break;

                case InferenceEvent.Failed failure:
                    // An error after the headers are sent cannot become a status code, so it is
                    // delivered as the stream's own error event. Unlike the OpenAI surface there is
                    // no terminal marker to send afterwards: the specification makes the error
                    // event itself terminal, and the SDKs raise on it.
                    WriteErrorFrame(buffer, jsonWriter, failure.Error);
                    yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                    yield break;
            }
        }

        // A source that stopped without a terminal event still has to leave a well-formed stream
        // behind. Every SDK settles its accumulated message on message_stop and waits indefinitely
        // without one.
        if (!finished && started)
        {
            blocks.CloseAll(pending);
            for (var i = 0; i < pending.Count; i++)
            {
                WriteBlockEventFrame(buffer, jsonWriter, pending[i]);
                yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
            }

            pending.Clear();
            WriteMessageDeltaFrame(buffer, jsonWriter, StopReason(InferenceFinishReason.Stop, blocks.HasToolCalls), usage);
            yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
            yield return MessageStopFrame;
        }
    }

    /// <summary>Creates an incremental non-streaming accumulator for one message.</summary>
    public static MessageAccumulator CreateAccumulator(string responseId, string model)
        => new(responseId, model);

    /// <summary>
    /// Collects a canonical stream into one complete message.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the message.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <returns>The message, or the failure that ended the stream.</returns>
    public static (AnthropicMessageDto? Message, InferenceError? Error) ToMessage(
        IEnumerable<InferenceEvent> events,
        string responseId,
        string model)
    {
        ArgumentNullException.ThrowIfNull(events);

        var accumulator = new MessageAccumulator(responseId, model);
        foreach (var evt in events)
        {
            if (!accumulator.Accept(evt))
            {
                break;
            }
        }

        return accumulator.Complete();
    }

    /// <summary>Incremental non-streaming accumulator for Anthropic Messages.</summary>
    internal sealed class MessageAccumulator(string responseId, string model)
    {
        private readonly BlockSequencer _blocks = new(retainContent: true);
        private InferenceUsage? _usage;
        private InferenceFinishReason _reason = InferenceFinishReason.Stop;
        private InferenceError? _failure;

        public bool Accept(InferenceEvent evt)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    _blocks.Text(text.Text, emit: null);
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    _blocks.Thinking(reasoning.Text, emit: null);
                    break;

                case InferenceEvent.ToolCallStarted call:
                    _blocks.StartTool(call.CallId, call.ToolName, emit: null);
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    _blocks.ToolArguments(arguments.CallId, arguments.ArgumentsJson, emit: null);
                    break;

                case InferenceEvent.ToolCallCompleted completedTool:
                    _blocks.CompleteTool(completedTool.CallId, emit: null);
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

        public (AnthropicMessageDto? Message, InferenceError? Error) Complete()
        {
            if (_failure is not null)
            {
                return (null, _failure);
            }

            _blocks.CloseAll(emit: null);

            return (
                new AnthropicMessageDto
                {
                    Id = responseId,
                    Model = model,
                    Content = _blocks.Materialize(),
                    StopReason = StopReason(_reason, _blocks.HasToolCalls),
                    StopSequence = null,
                    Usage = ToUsage(_usage),
                },
                null);
        }
    }

    /// <summary>
    /// Maps a canonical finish reason onto the Anthropic vocabulary.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A turn that produced a tool call reports <c>tool_use</c> whatever stopped generation.
    /// Clients key their agent loop on it, and a proxy reporting <c>end_turn</c> for a turn holding
    /// a <c>tool_use</c> block made SDK consumers drop the call silently — maximhq/bifrost
    /// <see href="https://github.com/maximhq/bifrost/issues/4065">#4065</see>.
    /// </para>
    /// <para>
    /// A cancelled turn reports null rather than a value. Anthropic has no vocabulary for "the
    /// caller went away", and every available word would assert something false; <c>stop_reason</c>
    /// is nullable precisely because a message can lack one. ollama maps anything it does not
    /// recognise — including a closed connection — onto <c>stop_sequence</c>, which tells a client
    /// a stop sequence fired when none did.
    /// </para>
    /// <para>
    /// <c>stop_sequence</c> is never produced. llama-server's OpenAI surface reports
    /// <c>finish_reason: "stop"</c> for an end-of-sequence token and for a matched stop string
    /// alike, and it removes the matched string from the output, so neither which sequence fired
    /// nor whether one fired at all reaches this process.
    /// </para>
    /// </remarks>
    private static string? StopReason(InferenceFinishReason reason, bool hadToolCalls) => reason switch
    {
        InferenceFinishReason.ToolCalls => "tool_use",
        _ when hadToolCalls => "tool_use",
        InferenceFinishReason.Length => "max_tokens",
        InferenceFinishReason.Cancelled => null,
        _ => "end_turn",
    };

    private static async ValueTask FlushBlockEventsAsync(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        List<BlockEvent> pending,
        PipeWriter output,
        CancellationToken cancellationToken)
    {
        for (var i = 0; i < pending.Count; i++)
        {
            WriteBlockEventFrame(buffer, writer, pending[i]);
            await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        }

        pending.Clear();
    }

    private static async ValueTask FlushCloseAsync(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        BlockSequencer blocks,
        List<BlockEvent> pending,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        PipeWriter output,
        CancellationToken cancellationToken)
    {
        blocks.CloseAll(pending);
        await FlushBlockEventsAsync(buffer, writer, pending, output, cancellationToken).ConfigureAwait(false);

        WriteMessageDeltaFrame(buffer, writer, StopReason(reason, blocks.HasToolCalls), usage);
        await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        await FlushFrameAsync(output, MessageStopFrameUtf8, cancellationToken).ConfigureAwait(false);
    }

    private static ValueTask FlushFrameAsync(
        PipeWriter output,
        ReadOnlySpan<byte> frame,
        CancellationToken cancellationToken)
        => JsonShape.FlushFrameAsync(output, frame, cancellationToken);

    private static void WriteMessageStartFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        string responseId,
        string model)
    {
        buffer.ResetWrittenCount();
        buffer.Write("event: message_start\ndata: "u8);
        writer.Reset(buffer);
        writer.WriteStartObject();
        writer.WriteString("type"u8, "message_start"u8);
        writer.WriteStartObject("message"u8);
        writer.WriteString("id"u8, responseId);
        writer.WriteString("type"u8, "message"u8);
        writer.WriteString("role"u8, "assistant"u8);
        writer.WriteStartArray("content"u8);
        writer.WriteEndArray();
        writer.WriteString("model"u8, model);
        writer.WriteNull("stop_reason"u8);
        writer.WriteNull("stop_sequence"u8);

        // Zero rather than a guess. The canonical stream reports token counts when the worker does,
        // which is at the end; the real numbers arrive in message_delta, whose usage is cumulative.
        writer.WriteStartObject("usage"u8);
        writer.WriteNumber("input_tokens"u8, 0);
        writer.WriteNumber("output_tokens"u8, 0);
        writer.WriteEndObject();
        writer.WriteEndObject();
        writer.WriteEndObject();
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteBlockEventFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        BlockEvent evt)
    {
        buffer.ResetWrittenCount();
        switch (evt.Kind)
        {
            case BlockEventKind.StartText:
                buffer.Write("event: content_block_start\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_start"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("content_block"u8);
                writer.WriteString("type"u8, "text"u8);
                writer.WriteString("text"u8, string.Empty);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.StartThinking:
                buffer.Write("event: content_block_start\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_start"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("content_block"u8);
                writer.WriteString("type"u8, "thinking"u8);
                writer.WriteString("thinking"u8, string.Empty);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.StartTool:
                buffer.Write("event: content_block_start\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_start"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("content_block"u8);
                writer.WriteString("type"u8, "tool_use"u8);
                writer.WriteString("id"u8, evt.Primary);
                writer.WriteString("name"u8, evt.Secondary);

                // An empty object, not an absent key. The SDKs merge the fragments that follow
                // into it, and the specification's ToolUseBlock requires it.
                writer.WriteStartObject("input"u8);
                writer.WriteEndObject();
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.TextDelta:
                buffer.Write("event: content_block_delta\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_delta"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("delta"u8);
                writer.WriteString("type"u8, "text_delta"u8);
                writer.WriteString("text"u8, evt.Primary);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.ThinkingDelta:
                buffer.Write("event: content_block_delta\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_delta"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("delta"u8);
                writer.WriteString("type"u8, "thinking_delta"u8);
                writer.WriteString("thinking"u8, evt.Primary);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.SignatureDelta:
                buffer.Write("event: content_block_delta\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_delta"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("delta"u8);
                writer.WriteString("type"u8, "signature_delta"u8);
                writer.WriteString("signature"u8, string.Empty);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            case BlockEventKind.InputJsonDelta:
                buffer.Write("event: content_block_delta\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_delta"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteStartObject("delta"u8);
                writer.WriteString("type"u8, "input_json_delta"u8);
                writer.WriteString("partial_json"u8, evt.Primary);
                writer.WriteEndObject();
                writer.WriteEndObject();
                break;

            default:
                buffer.Write("event: content_block_stop\ndata: "u8);
                writer.Reset(buffer);
                writer.WriteStartObject();
                writer.WriteString("type"u8, "content_block_stop"u8);
                writer.WriteNumber("index"u8, evt.Index);
                writer.WriteEndObject();
                break;
        }

        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteMessageDeltaFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        string? stopReason,
        InferenceUsage? usage)
    {
        buffer.ResetWrittenCount();
        buffer.Write("event: message_delta\ndata: "u8);
        writer.Reset(buffer);
        writer.WriteStartObject();
        writer.WriteString("type"u8, "message_delta"u8);
        writer.WriteStartObject("delta"u8);
        if (stopReason is null)
        {
            writer.WriteNull("stop_reason"u8);
        }
        else
        {
            writer.WriteString("stop_reason"u8, stopReason);
        }

        writer.WriteNull("stop_sequence"u8);
        writer.WriteEndObject();
        writer.WriteStartObject("usage"u8);
        writer.WriteNumber("input_tokens"u8, usage?.PromptTokens ?? 0);
        writer.WriteNumber("output_tokens"u8, usage?.CompletionTokens ?? 0);
        writer.WriteEndObject();
        writer.WriteEndObject();
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteErrorFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        InferenceError error)
    {
        buffer.ResetWrittenCount();
        buffer.Write("event: error\ndata: "u8);
        writer.Reset(buffer);
        JsonSerializer.Serialize(writer, AnthropicError.Envelope(error), AnthropicJson.Failure);
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static AnthropicUsageDto ToUsage(InferenceUsage? usage) => new()
    {
        InputTokens = usage?.PromptTokens ?? 0,
        OutputTokens = usage?.CompletionTokens ?? 0,
    };
}
