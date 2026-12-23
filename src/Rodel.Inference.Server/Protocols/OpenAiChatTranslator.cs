// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Pipelines;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Renders the canonical event stream as OpenAI Chat Completions, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Pure and synchronous on both sides. A protocol adapter's defects are byte-level — a missing
/// terminal frame, a buffered argument fragment, an index that is always zero — and none of them
/// need a socket to reproduce. Keeping the translation a function over a sequence is what lets the
/// exact bytes a client receives be pinned as a snapshot.
/// </para>
/// <para>
/// This renders from <see cref="InferenceEvent"/> rather than forwarding the worker's own SSE.
/// Proxying would be less code today and would defeat the point of the canonical stream: a second
/// backend that does not speak OpenAI, or a second protocol that this one does not, would have
/// nothing to hook into. See ADR 0001 D5.
/// </para>
/// </remarks>
internal static partial class OpenAiChatTranslator
{
    private static ReadOnlySpan<byte> DataPrefixUtf8 => "data: "u8;
    private static ReadOnlySpan<byte> FrameSuffixUtf8 => "\n\n"u8;
    private static ReadOnlySpan<byte> DoneFrameUtf8 => "data: [DONE]\n\n"u8;

    /// <summary>The terminal frame every OpenAI-compatible stream ends with.</summary>
    public const string DoneFrame = "data: [DONE]\n\n";

    /// <summary>
    /// Writes a canonical stream directly as UTF-8 SSE frames to an HTTP response <see cref="PipeWriter"/>,
    /// flushing after every frame with zero per-token DTO or string allocations.
    /// </summary>
    public static async Task WriteStreamAsync(
        IAsyncEnumerable<InferenceEvent> events,
        PipeWriter output,
        string responseId,
        string model,
        long created,
        bool includeUsage,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(output);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var state = new StreamState(responseId, model, created);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (evt is InferenceEvent.Failed failure)
            {
                WriteErrorFrame(buffer, jsonWriter, failure.Error);
                await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
                await FlushFrameAsync(output, DoneFrameUtf8, cancellationToken).ConfigureAwait(false);
                return;
            }

            if (TryWriteEventFrame(buffer, jsonWriter, ref state, evt))
            {
                await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
            }
        }

        if (!state.Finished && state.OpenedRole)
        {
            WriteFinishFrame(buffer, jsonWriter, in state, "stop");
            await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        }

        if (includeUsage && state.Usage is { } counted)
        {
            WriteUsageFrame(buffer, jsonWriter, in state, counted);
            await FlushFrameAsync(output, buffer.WrittenSpan, cancellationToken).ConfigureAwait(false);
        }

        await FlushFrameAsync(output, DoneFrameUtf8, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier repeated in every frame.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="created">Creation timestamp, in Unix seconds.</param>
    /// <param name="includeUsage">Whether the caller asked for a usage frame.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    /// <remarks>
    /// Asynchronous only because its source is. Nothing is buffered: one event in, its frames out,
    /// which is what makes a test that feeds a scripted list assert the exact bytes on the wire.
    /// </remarks>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        long created,
        bool includeUsage,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);

        cancellationToken.ThrowIfCancellationRequested();

        var buffer = new ArrayBufferWriter<byte>(512);
        using var jsonWriter = new Utf8JsonWriter(buffer, JsonShape.RelaxedWriterOptions);
        var state = new StreamState(responseId, model, created);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. A client that has disconnected is not waiting
            // for a terminal frame, and rendering on would keep a worker slot producing tokens
            // nobody receives.
            cancellationToken.ThrowIfCancellationRequested();

            if (evt is InferenceEvent.Failed failure)
            {
                // An error after the headers are sent cannot become a status code, so it is
                // delivered in the stream and the stream is still terminated properly. A client
                // that never sees [DONE] reports a transport fault instead of the real reason.
                WriteErrorFrame(buffer, jsonWriter, failure.Error);
                yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
                yield return DoneFrame;
                yield break;
            }

            if (TryWriteEventFrame(buffer, jsonWriter, ref state, evt))
            {
                yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
            }
        }

        if (!state.Finished && state.OpenedRole)
        {
            WriteFinishFrame(buffer, jsonWriter, in state, "stop");
            yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
        }

        if (includeUsage && state.Usage is { } counted)
        {
            WriteUsageFrame(buffer, jsonWriter, in state, counted);
            yield return Encoding.UTF8.GetString(buffer.WrittenSpan);
        }

        yield return DoneFrame;
    }

    /// <summary>Creates an incremental non-streaming accumulator for one response.</summary>
    public static CompletionAccumulator CreateAccumulator(string responseId, string model, long created)
        => new(responseId, model, created);

    /// <summary>
    /// Collects a canonical stream into one complete response.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the response.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="created">Creation timestamp, in Unix seconds.</param>
    /// <returns>The response, or the failure that ended the stream.</returns>
    public static (ChatCompletionDto? Response, InferenceError? Error) ToCompletion(
        IEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        long created)
    {
        ArgumentNullException.ThrowIfNull(events);

        var accumulator = new CompletionAccumulator(responseId, model, created);
        foreach (var evt in events)
        {
            if (!accumulator.Accept(evt))
            {
                break;
            }
        }

        return accumulator.Complete();
    }

    /// <summary>Incremental non-streaming accumulator for OpenAI Chat Completions.</summary>
    internal sealed class CompletionAccumulator(string responseId, string model, long created)
    {
        private readonly StringBuilder _content = new();
        private readonly StringBuilder _reasoning = new();
        private List<ResponseToolCallDto>? _calls;
        private Dictionary<string, StringBuilder>? _arguments;
        private Dictionary<string, ResponseToolCallDto>? _slots;
        private InferenceUsage? _usage;
        private string _reason = "stop";
        private InferenceError? _failure;

        public bool Accept(InferenceEvent evt)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    _content.Append(text.Text);
                    break;

                case InferenceEvent.ReasoningDelta thinking:
                    _reasoning.Append(thinking.Text);
                    break;

                case InferenceEvent.ToolCallStarted started:
                    var slot = new ResponseToolCallDto
                    {
                        Index = started.Index,
                        Id = started.CallId,
                        Type = "function",
                        Function = new ResponseFunctionDto { Name = started.ToolName, Arguments = string.Empty },
                    };

                    _slots ??= new Dictionary<string, ResponseToolCallDto>(StringComparer.Ordinal);
                    _arguments ??= new Dictionary<string, StringBuilder>(StringComparer.Ordinal);
                    _calls ??= [];
                    _slots[started.CallId] = slot;
                    _arguments[started.CallId] = new StringBuilder();
                    _calls.Add(slot);
                    break;

                case InferenceEvent.ToolCallArgumentsDelta delta:
                    if (_arguments is not null && _arguments.TryGetValue(delta.CallId, out var buffer))
                    {
                        buffer.Append(delta.ArgumentsJson);
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    _usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    _usage = completed.Usage ?? _usage;
                    _reason = FinishReason(completed.Reason, _calls is { Count: > 0 });
                    break;

                case InferenceEvent.Failed failure:
                    _failure = failure.Error;
                    return false;
            }

            return true;
        }

        public (ChatCompletionDto? Response, InferenceError? Error) Complete()
        {
            if (_failure is not null)
            {
                return (null, _failure);
            }

            if (_arguments is not null && _slots is not null)
            {
                foreach (var (callId, buffer) in _arguments)
                {
                    _slots[callId].Function.Arguments = buffer.ToString();
                }
            }

            var message = new DeltaDto
            {
                Role = "assistant",
                Content = _content.ToString(),
                ReasoningContent = _reasoning.Length > 0 ? _reasoning.ToString() : null,
                ToolCalls = _calls is { Count: > 0 } ? _calls : null,
            };

            return (
                new ChatCompletionDto
                {
                    Id = responseId,
                    Created = created,
                    Model = model,
                    Choices = [new CompletionChoiceDto { Index = 0, Message = message, FinishReason = _reason }],
                    Usage = _usage is { } counted ? ToUsage(counted) : null,
                    Timings = _usage is { } timed ? ToTimings(timed) : null,
                },
                null);
        }
    }

    private struct StreamState(string responseId, string model, long created)
    {
        public string ResponseId { get; } = responseId;

        public string Model { get; } = model;

        public JsonEncodedText EncodedId { get; } = JsonEncodedText.Encode(
            responseId,
            JavaScriptEncoder.UnsafeRelaxedJsonEscaping);

        public JsonEncodedText EncodedModel { get; } = JsonEncodedText.Encode(
            model,
            JavaScriptEncoder.UnsafeRelaxedJsonEscaping);

        public long Created { get; } = created;

        public Dictionary<string, int>? Indexes { get; set; }

        public bool HasToolCalls { get; set; }

        public bool OpenedRole { get; set; }

        public bool Finished { get; set; }

        public InferenceUsage? Usage { get; set; }
    }

    private static bool TryWriteEventFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        ref StreamState state,
        InferenceEvent evt)
    {
        switch (evt)
        {
            case InferenceEvent.Started:
                // The role is announced once, in its own frame with no content, because that is
                // the shape clients key their "assistant is answering" state off.
                state.OpenedRole = true;
                BeginChunkFrame(buffer, writer, in state);
                writer.WriteString("role"u8, "assistant"u8);
                EndChunkFrame(buffer, writer, finishReason: null);
                return true;

            case InferenceEvent.TextDelta text:
                BeginChunkFrame(buffer, writer, in state);
                writer.WriteString("content"u8, text.Text);
                EndChunkFrame(buffer, writer, finishReason: null);
                return true;

            case InferenceEvent.ReasoningDelta reasoning:
                BeginChunkFrame(buffer, writer, in state);
                writer.WriteString("reasoning_content"u8, reasoning.Text);
                EndChunkFrame(buffer, writer, finishReason: null);
                return true;

            case InferenceEvent.ToolCallStarted started:
                state.Indexes ??= new Dictionary<string, int>(StringComparer.Ordinal);
                state.Indexes[started.CallId] = started.Index;
                state.HasToolCalls = true;

                // The opening frame carries the identity; arguments follow separately. Sending
                // the name and the arguments together would mean waiting for the arguments.
                BeginChunkFrame(buffer, writer, in state);
                writer.WriteStartArray("tool_calls"u8);
                writer.WriteStartObject();
                writer.WriteNumber("index"u8, started.Index);
                writer.WriteString("id"u8, started.CallId);
                writer.WriteString("type"u8, "function"u8);
                writer.WriteStartObject("function"u8);
                writer.WriteString("name"u8, started.ToolName);
                writer.WriteEndObject();
                writer.WriteEndObject();
                writer.WriteEndArray();
                EndChunkFrame(buffer, writer, finishReason: null);
                return true;

            case InferenceEvent.ToolCallArgumentsDelta arguments:
                // Forwarded as it arrives. Accumulating and emitting once is what breaks
                // streaming for every client that renders arguments as they are produced.
                var toolIndex = state.Indexes is not null
                    && state.Indexes.TryGetValue(arguments.CallId, out var found)
                        ? found
                        : 0;
                BeginChunkFrame(buffer, writer, in state);
                writer.WriteStartArray("tool_calls"u8);
                writer.WriteStartObject();
                writer.WriteNumber("index"u8, toolIndex);
                writer.WriteStartObject("function"u8);
                writer.WriteString("arguments"u8, arguments.ArgumentsJson);
                writer.WriteEndObject();
                writer.WriteEndObject();
                writer.WriteEndArray();
                EndChunkFrame(buffer, writer, finishReason: null);
                return true;

            case InferenceEvent.UsageReported reported:
                state.Usage = reported.Usage;
                return false;

            case InferenceEvent.Completed completed:
                state.Finished = true;
                state.Usage = completed.Usage ?? state.Usage;
                WriteFinishFrame(buffer, writer, in state, FinishReason(completed.Reason, state.HasToolCalls));
                return true;

            default:
                return false;
        }
    }

    private static void BeginChunkFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        in StreamState state)
    {
        buffer.ResetWrittenCount();
        buffer.Write(DataPrefixUtf8);
        writer.Reset(buffer);
        writer.WriteStartObject();
        writer.WriteString("id"u8, state.EncodedId);
        writer.WriteString("object"u8, "chat.completion.chunk"u8);
        writer.WriteNumber("created"u8, state.Created);
        writer.WriteString("model"u8, state.EncodedModel);
        writer.WriteStartArray("choices"u8);
        writer.WriteStartObject();
        writer.WriteNumber("index"u8, 0);
        writer.WriteStartObject("delta"u8);
    }

    private static void EndChunkFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        string? finishReason)
    {
        writer.WriteEndObject();
        if (finishReason is null)
        {
            writer.WriteNull("finish_reason"u8);
        }
        else
        {
            writer.WriteString("finish_reason"u8, finishReason);
        }

        writer.WriteEndObject();
        writer.WriteEndArray();
        writer.WriteEndObject();
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteFinishFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        in StreamState state,
        string finishReason)
    {
        BeginChunkFrame(buffer, writer, in state);
        EndChunkFrame(buffer, writer, finishReason);
    }

    private static void WriteUsageFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        in StreamState state,
        InferenceUsage counted)
    {
        // Its own frame with an empty choices array, which is what the specification says and
        // what clients that report token counts look for.
        var chunk = new ChatCompletionChunkDto
        {
            Id = state.ResponseId,
            Created = state.Created,
            Model = state.Model,
            Choices = [],
            Usage = ToUsage(counted),
            Timings = ToTimings(counted),
        };

        buffer.ResetWrittenCount();
        buffer.Write(DataPrefixUtf8);
        writer.Reset(buffer);
        JsonSerializer.Serialize(writer, chunk, OpenAiJson.Chunk);
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static void WriteErrorFrame(
        ArrayBufferWriter<byte> buffer,
        Utf8JsonWriter writer,
        InferenceError error)
    {
        buffer.ResetWrittenCount();
        buffer.Write(DataPrefixUtf8);
        writer.Reset(buffer);
        JsonSerializer.Serialize(writer, OpenAiError.Envelope(error), OpenAiJson.Failure);
        writer.Flush();
        buffer.Write(FrameSuffixUtf8);
    }

    private static ValueTask FlushFrameAsync(
        PipeWriter output,
        ReadOnlySpan<byte> frame,
        CancellationToken cancellationToken)
        => JsonShape.FlushFrameAsync(output, frame, cancellationToken);

    /// <summary>
    /// Maps a canonical finish reason onto the OpenAI vocabulary.
    /// </summary>
    /// <remarks>
    /// A response containing tool calls reports <c>tool_calls</c> whatever stopped generation.
    /// Clients branch on this to decide whether to run a tool, and reporting <c>stop</c> for a turn
    /// that asked for one makes the call silently ignored.
    /// </remarks>
    private static string FinishReason(InferenceFinishReason reason, bool hadToolCalls) => reason switch
    {
        InferenceFinishReason.ToolCalls => "tool_calls",
        _ when hadToolCalls => "tool_calls",
        InferenceFinishReason.Length => "length",
        InferenceFinishReason.Cancelled => "stop",
        _ => "stop",
    };

    private static UsageDto ToUsage(InferenceUsage usage) => new()
    {
        PromptTokens = usage.PromptTokens,
        CompletionTokens = usage.CompletionTokens,
        TotalTokens = usage.PromptTokens + usage.CompletionTokens,

        // Written only when the backend reported a hit. Reporting a hard zero would assert that
        // nothing was cached, which is a different statement from having no measurement.
        PromptTokensDetails = usage.CachedPromptTokens > 0
            ? new PromptTokensDetailsDto { CachedTokens = usage.CachedPromptTokens }
            : null,
    };

    /// <summary>
    /// Renders the timing block, or nothing when no duration was measured.
    /// </summary>
    /// <remarks>
    /// The rates come from <see cref="InferenceUsage"/>'s own guarded division rather than being
    /// computed here, so a zero-length measurement yields an absent field instead of an infinity —
    /// which is what upstream's unguarded quotient produces and what the JSON writer then refuses.
    /// </remarks>
    private static TimingsDto? ToTimings(InferenceUsage usage)
    {
        if (usage.PromptMilliseconds is null && usage.CompletionMilliseconds is null && usage.DraftTokens is null)
        {
            return null;
        }

        return new TimingsDto
        {
            CacheTokens = usage.CachedPromptTokens > 0 ? usage.CachedPromptTokens : null,
            PromptTokens = usage.PromptTokensProcessed,
            PromptMilliseconds = usage.PromptMilliseconds,
            PromptPerSecond = usage.PromptTokensPerSecond,
            PredictedTokens = usage.CompletionTokens,
            PredictedMilliseconds = usage.CompletionMilliseconds,
            PredictedPerSecond = usage.CompletionTokensPerSecond,
            DraftTokens = usage.DraftTokens,
            AcceptedDraftTokens = usage.AcceptedDraftTokens,
        };
    }
}
