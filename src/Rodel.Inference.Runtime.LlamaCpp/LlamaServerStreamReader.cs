// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Serialization;
using static Rodel.Inference.Runtime.LlamaCpp.LlamaServerChunkParser;

namespace Rodel.Inference.Runtime.LlamaCpp;

internal sealed class UsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; set; }
}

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
/// Parses directly over pooled UTF-8 byte buffers with <see cref="System.Text.Json.Utf8JsonReader"/> so steady-state
/// token deltas allocate only the canonical <see cref="InferenceEvent"/> and its delta string.
/// </para>
/// </remarks>
public static class LlamaServerStreamReader
{
    private const int DefaultReadBufferSize = 16 * 1024;
    private const int DefaultScratchBufferSize = 4 * 1024;

    /// <summary>
    /// Reads server-sent events from a text reader and yields canonical inference events.
    /// </summary>
    /// <param name="reader">The response body.</param>
    /// <param name="model">The model serving the request.</param>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The canonical event stream.</returns>
    public static IAsyncEnumerable<InferenceEvent> ReadAsync(
        TextReader reader,
        ModelId model,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentNullException.ThrowIfNull(model);

        return ReadCoreAsync(stream: null, reader, model, cancellationToken);
    }

    /// <summary>
    /// Reads server-sent events directly from a UTF-8 byte stream without intermediate
    /// <see cref="StreamReader"/> line allocations.
    /// </summary>
    internal static IAsyncEnumerable<InferenceEvent> ReadAsync(
        Stream stream,
        ModelId model,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(model);

        return ReadCoreAsync(stream, reader: null, model, cancellationToken);
    }

    private static async IAsyncEnumerable<InferenceEvent> ReadCoreAsync(
        Stream? stream,
        TextReader? reader,
        ModelId model,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var byteReadBuffer = stream is not null ? ArrayPool<byte>.Shared.Rent(DefaultReadBufferSize) : null;
        var charReadBuffer = reader is not null ? ArrayPool<char>.Shared.Rent(DefaultScratchBufferSize) : null;
        var lineBytes = new PooledByteBuffer(stream is not null ? DefaultScratchBufferSize : 0);
        var lineChars = new PooledCharBuffer(reader is not null ? DefaultScratchBufferSize : 0);
        var utf8Scratch = new PooledByteBuffer(reader is not null ? DefaultScratchBufferSize : 0);
        var eventBuffer = new PooledByteBuffer(DefaultScratchBufferSize);
        var rawBodyBuffer = new PooledByteBuffer(0);
        var state = new StreamState();
        var scratch = new ChunkScratch();
        var pendingCr = false;
        var checkedBom = false;

        try
        {
            var eof = false;
            while (!eof)
            {
                cancellationToken.ThrowIfCancellationRequested();

                int read;
                InferenceError? transportFailure;
                if (stream is not null)
                {
                    (read, transportFailure) = await ReadStreamChunkAsync(
                        stream,
                        byteReadBuffer.AsMemory(0, DefaultReadBufferSize),
                        model,
                        cancellationToken).ConfigureAwait(false);
                }
                else
                {
                    (read, transportFailure) = await ReadTextChunkAsync(
                        reader!,
                        charReadBuffer.AsMemory(0, DefaultScratchBufferSize),
                        model,
                        cancellationToken).ConfigureAwait(false);
                }

                if (transportFailure is not null)
                {
                    yield return new InferenceEvent.Failed(transportFailure);
                    yield break;
                }

                if (read == 0)
                {
                    eof = true;
                }

                var pos = 0;
                if (!eof && !checkedBom)
                {
                    checkedBom = true;
                    if (byteReadBuffer is not null)
                    {
                        if (read >= 3 && byteReadBuffer[0] == 0xEF && byteReadBuffer[1] == 0xBB && byteReadBuffer[2] == 0xBF)
                        {
                            pos = 3;
                        }
                    }
                    else if (charReadBuffer![0] == '\uFEFF')
                    {
                        pos = 1;
                    }
                }

                while (true)
                {
                    LineAction action;
                    if (!eof)
                    {
                        if (pos >= read)
                        {
                            break;
                        }

                        if (byteReadBuffer is not null)
                        {
                            if (pendingCr)
                            {
                                pendingCr = false;
                                if (byteReadBuffer[pos] == (byte)'\n')
                                {
                                    pos++;
                                    continue;
                                }
                            }

                            var remaining = byteReadBuffer.AsSpan(pos, read - pos);
                            var newlineIndex = remaining.IndexOfAny((byte)'\r', (byte)'\n');
                            if (newlineIndex < 0)
                            {
                                lineBytes.Append(remaining);
                                break;
                            }

                            pendingCr = remaining[newlineIndex] == (byte)'\r';
                            var segment = remaining[..newlineIndex];
                            pos += newlineIndex + 1;

                            if (lineBytes.Length == 0)
                            {
                                action = ProcessLine(segment, state, ref eventBuffer, ref rawBodyBuffer, scratch);
                            }
                            else
                            {
                                lineBytes.Append(segment);
                                action = ProcessLine(lineBytes.Span, state, ref eventBuffer, ref rawBodyBuffer, scratch);
                                lineBytes.Clear();
                            }
                        }
                        else
                        {
                            if (pendingCr)
                            {
                                pendingCr = false;
                                if (charReadBuffer![pos] == '\n')
                                {
                                    pos++;
                                    continue;
                                }
                            }

                            var remaining = charReadBuffer.AsSpan(pos, read - pos);
                            var newlineIndex = remaining.IndexOfAny('\r', '\n');
                            if (newlineIndex < 0)
                            {
                                lineChars.Append(remaining);
                                break;
                            }

                            pendingCr = remaining[newlineIndex] == '\r';
                            var segment = remaining[..newlineIndex];
                            pos += newlineIndex + 1;

                            ReadOnlySpan<char> lineSpan;
                            if (lineChars.Length == 0)
                            {
                                lineSpan = segment;
                            }
                            else
                            {
                                lineChars.Append(segment);
                                lineSpan = lineChars.Span;
                            }

                            utf8Scratch.Clear();
                            utf8Scratch.AppendUtf8(lineSpan);
                            lineChars.Clear();

                            action = ProcessLine(utf8Scratch.Span, state, ref eventBuffer, ref rawBodyBuffer, scratch);
                        }
                    }
                    else if (lineBytes.Length > 0)
                    {
                        action = ProcessLine(lineBytes.Span, state, ref eventBuffer, ref rawBodyBuffer, scratch);
                        lineBytes.Clear();
                    }
                    else if (lineChars.Length > 0)
                    {
                        utf8Scratch.Clear();
                        utf8Scratch.AppendUtf8(lineChars.Span);
                        lineChars.Clear();
                        action = ProcessLine(utf8Scratch.Span, state, ref eventBuffer, ref rawBodyBuffer, scratch);
                    }
                    else if (eventBuffer.HasData)
                    {
                        action = LineAction.DispatchEvent;
                    }
                    else
                    {
                        break;
                    }

                    if (action == LineAction.Continue)
                    {
                        continue;
                    }

                    if (action == LineAction.EmitRawError)
                    {
                        yield return new InferenceEvent.Failed(scratch.Error!);
                        yield break;
                    }

                    if (action == LineAction.DispatchEvent)
                    {
                        var outcome = DispatchEvent(eventBuffer.Span, state, scratch);
                        eventBuffer.Clear();

                        if (outcome == DispatchOutcome.Done)
                        {
                            goto FinalizeStream;
                        }

                        if (outcome == DispatchOutcome.Empty)
                        {
                            continue;
                        }

                        if (outcome == DispatchOutcome.Failed)
                        {
                            yield return new InferenceEvent.Failed(scratch.Error!);
                            yield break;
                        }

                        if (!state.Started)
                        {
                            state.Started = true;
                            yield return CreateStartedEvent(scratch, model);
                        }

                        if (scratch.HasUsage)
                        {
                            state.Usage = BuildUsage(scratch);
                        }

                        if (scratch.FirstReasoning is { Length: > 0 } reasoning)
                        {
                            yield return new InferenceEvent.ReasoningDelta(reasoning);
                        }

                        if (scratch.FirstContent is { Length: > 0 } content)
                        {
                            yield return new InferenceEvent.TextDelta(content);
                        }

                        if (scratch.FirstToolCalls is { Count: > 0 } firstCalls)
                        {
                            foreach (var call in firstCalls)
                            {
                                var open = state.GetOrCreateOpenToolCalls();
                                if (!open.TryGetValue(call.Index, out var callId))
                                {
                                    callId = call.Id ?? $"call_{call.Index}";
                                    open[call.Index] = callId;
                                    yield return new InferenceEvent.ToolCallStarted(
                                        callId,
                                        call.Index,
                                        call.Name ?? string.Empty);
                                }

                                if (call.Arguments is { Length: > 0 } arguments)
                                {
                                    yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
                                }
                            }
                        }

                        if (scratch.FirstHasFinishReason)
                        {
                            state.FinishReason = scratch.FirstFinishReason;
                        }

                        if (scratch.ExtraChoices is { Count: > 0 } extraChoices)
                        {
                            foreach (var choice in extraChoices)
                            {
                                if (choice.Reasoning is { Length: > 0 } extraReasoning)
                                {
                                    yield return new InferenceEvent.ReasoningDelta(extraReasoning);
                                }

                                if (choice.Content is { Length: > 0 } extraContent)
                                {
                                    yield return new InferenceEvent.TextDelta(extraContent);
                                }

                                if (choice.ToolCalls is { Count: > 0 } extraCalls)
                                {
                                    foreach (var call in extraCalls)
                                    {
                                        var open = state.GetOrCreateOpenToolCalls();
                                        if (!open.TryGetValue(call.Index, out var callId))
                                        {
                                            callId = call.Id ?? $"call_{call.Index}";
                                            open[call.Index] = callId;
                                            yield return new InferenceEvent.ToolCallStarted(
                                                callId,
                                                call.Index,
                                                call.Name ?? string.Empty);
                                        }

                                        if (call.Arguments is { Length: > 0 } arguments)
                                        {
                                            yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
                                        }
                                    }
                                }

                                if (choice.HasFinishReason)
                                {
                                    state.FinishReason = choice.FinishReason;
                                }
                            }
                        }
                    }
                }
            }

        FinalizeStream:
            cancellationToken.ThrowIfCancellationRequested();

            if (!state.SawDone && rawBodyBuffer.Length > 0 && TryReadErrorPayload(rawBodyBuffer.Span, out var trailingError))
            {
                yield return new InferenceEvent.Failed(trailingError);
                yield break;
            }

            // Fail empty or truncated streams before emitting ToolCallCompleted, UsageReported, or
            // Completed so callers never execute truncated tool arguments or accept partial answers.
            if (!state.SawDone)
            {
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    state.Started
                        ? "The worker closed the stream before it completed."
                        : "The worker closed the stream without sending any data."));
                yield break;
            }

            if (state.OpenToolCalls is { Count: > 0 } openToolCalls
                && state.FinishReason != InferenceFinishReason.Length)
            {
                foreach (var callId in openToolCalls.Values)
                {
                    yield return new InferenceEvent.ToolCallCompleted(callId);
                }
            }

            if (state.Usage is { } final)
            {
                yield return new InferenceEvent.UsageReported(final);
            }

            yield return new InferenceEvent.Completed(state.FinishReason, state.Usage);
        }
        finally
        {
            if (byteReadBuffer is not null)
            {
                ArrayPool<byte>.Shared.Return(byteReadBuffer);
            }

            if (charReadBuffer is not null)
            {
                ArrayPool<char>.Shared.Return(charReadBuffer);
            }

            lineBytes.Dispose();
            lineChars.Dispose();
            utf8Scratch.Dispose();
            eventBuffer.Dispose();
            rawBodyBuffer.Dispose();
        }
    }

    private static async ValueTask<(int Read, InferenceError? Failure)> ReadStreamChunkAsync(
        Stream stream,
        Memory<byte> buffer,
        ModelId model,
        CancellationToken cancellationToken)
    {
        try
        {
            var read = await stream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            return (read, null);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception failure) when (failure is IOException or HttpRequestException or SocketException or OperationCanceledException)
        {
            return (0, new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                $"Connection to worker for '{model}' failed while reading the stream.",
                failure.Message));
        }
    }

    private static async ValueTask<(int Read, InferenceError? Failure)> ReadTextChunkAsync(
        TextReader reader,
        Memory<char> buffer,
        ModelId model,
        CancellationToken cancellationToken)
    {
        try
        {
            var read = await reader.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            return (read, null);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception failure) when (failure is IOException or HttpRequestException or SocketException or OperationCanceledException)
        {
            return (0, new InferenceError(
                InferenceErrorKind.WorkerCrashed,
                $"Connection to worker for '{model}' failed while reading the stream.",
                failure.Message));
        }
    }

    private static LineAction ProcessLine(
        ReadOnlySpan<byte> line,
        StreamState state,
        ref PooledByteBuffer eventBuffer,
        ref PooledByteBuffer rawBodyBuffer,
        ChunkScratch scratch)
    {
        if (line.Length == 0)
        {
            return eventBuffer.HasData ? LineAction.DispatchEvent : LineAction.Continue;
        }

        // SSE comment line.
        if (line[0] == (byte)':')
        {
            return LineAction.Continue;
        }

        if (line.StartsWith("data:"u8))
        {
            var value = line[5..];
            if (value.Length > 0 && value[0] == (byte)' ')
            {
                value = value[1..];
            }

            eventBuffer.AppendDataLine(value);
            return LineAction.Continue;
        }

        if (line.SequenceEqual("data"u8))
        {
            eventBuffer.AppendDataLine([]);
            return LineAction.Continue;
        }

        if (IsIgnoredSseField(line))
        {
            return LineAction.Continue;
        }

        // A body that is not SSE at all may be a raw JSON error envelope (single-line or
        // pretty-printed across lines). Surface it rather than silently failing as truncation.
        if (!eventBuffer.HasData && !state.Started)
        {
            var trimmed = TrimAsciiStart(line);
            if (rawBodyBuffer.Length > 0 || (trimmed.Length > 0 && trimmed[0] == (byte)'{'))
            {
                if (rawBodyBuffer.Length == 0 && TryReadErrorPayload(trimmed, out var immediateError))
                {
                    scratch.Reset();
                    scratch.Error = immediateError;
                    return LineAction.EmitRawError;
                }

                if (rawBodyBuffer.Length > 0)
                {
                    rawBodyBuffer.AppendByte((byte)'\n');
                }

                rawBodyBuffer.Append(line);
                if (TryReadErrorPayload(rawBodyBuffer.Span, out var accumulatedError))
                {
                    scratch.Reset();
                    scratch.Error = accumulatedError;
                    return LineAction.EmitRawError;
                }
            }
        }

        return LineAction.Continue;
    }

    private static bool IsIgnoredSseField(ReadOnlySpan<byte> line) =>
        line.StartsWith("event:"u8)
        || line.StartsWith("id:"u8)
        || line.StartsWith("retry:"u8)
        || line.SequenceEqual("event"u8)
        || line.SequenceEqual("id"u8)
        || line.SequenceEqual("retry"u8);

    private static DispatchOutcome DispatchEvent(
        ReadOnlySpan<byte> payload,
        StreamState state,
        ChunkScratch scratch)
    {
        var trimmed = TrimAscii(payload);
        if (trimmed.Length == 0)
        {
            return DispatchOutcome.Empty;
        }

        if (trimmed.SequenceEqual("[DONE]"u8))
        {
            state.SawDone = true;
            return DispatchOutcome.Done;
        }

        scratch.Reset();
        ParseChunk(trimmed, captureStartMetadata: !state.Started, scratch);

        if (scratch.Error is not null)
        {
            return DispatchOutcome.Failed;
        }

        return scratch.IsNullLiteral ? DispatchOutcome.Empty : DispatchOutcome.Chunk;
    }

    private static InferenceEvent.Started CreateStartedEvent(ChunkScratch scratch, ModelId model) =>
        new(
            scratch.Id ?? Guid.NewGuid().ToString("N"),
            model,
            scratch.Created > 0
                ? DateTimeOffset.FromUnixTimeSeconds(scratch.Created)
                : DateTimeOffset.UtcNow);

    private static InferenceUsage BuildUsage(ChunkScratch scratch) =>
        new(
            scratch.PromptTokens,
            scratch.CompletionTokens,
            scratch.CacheTokens,
            scratch.PromptTokensProcessed,
            scratch.PromptMilliseconds,
            scratch.CompletionMilliseconds)
        {
            DraftTokens = scratch.DraftTokens,
            AcceptedDraftTokens = scratch.AcceptedDraftTokens,
        };

    private enum LineAction
    {
        Continue,
        DispatchEvent,
        EmitRawError,
    }

    private enum DispatchOutcome
    {
        Empty,
        Done,
        Failed,
        Chunk,
    }

    private sealed class StreamState
    {
        public bool Started { get; set; }

        public bool SawDone { get; set; }

        public InferenceUsage? Usage { get; set; }

        public InferenceFinishReason FinishReason { get; set; } = InferenceFinishReason.Stop;

        public Dictionary<int, string>? OpenToolCalls { get; private set; }

        public Dictionary<int, string> GetOrCreateOpenToolCalls() => OpenToolCalls ??= [];
    }

    private struct PooledByteBuffer : IDisposable
    {
        private byte[]? _buffer;
        private int _length;
        private bool _hasData;

        public PooledByteBuffer(int initialCapacity)
        {
            _buffer = initialCapacity > 0 ? ArrayPool<byte>.Shared.Rent(initialCapacity) : null;
            _length = 0;
            _hasData = false;
        }

        public readonly int Length => _length;

        public readonly bool HasData => _hasData;

        public readonly ReadOnlySpan<byte> Span =>
            _buffer is null || _length == 0 ? [] : _buffer.AsSpan(0, _length);

        public void Clear()
        {
            _length = 0;
            _hasData = false;
        }

        public void AppendByte(byte value)
        {
            EnsureCapacity(_length + 1);
            _buffer![_length++] = value;
        }

        public void Append(ReadOnlySpan<byte> data)
        {
            if (data.Length == 0)
            {
                return;
            }

            EnsureCapacity(_length + data.Length);
            data.CopyTo(_buffer.AsSpan(_length));
            _length += data.Length;
        }

        public void AppendDataLine(ReadOnlySpan<byte> data)
        {
            if (_hasData)
            {
                AppendByte((byte)'\n');
            }

            Append(data);
            _hasData = true;
        }

        public void AppendUtf8(ReadOnlySpan<char> chars)
        {
            if (chars.Length == 0)
            {
                return;
            }

            var maxBytes = Encoding.UTF8.GetMaxByteCount(chars.Length);
            EnsureCapacity(_length + maxBytes);
            _length += Encoding.UTF8.GetBytes(chars, _buffer.AsSpan(_length));
        }

        public void Dispose()
        {
            if (_buffer is not null)
            {
                ArrayPool<byte>.Shared.Return(_buffer);
                _buffer = null;
            }

            _length = 0;
            _hasData = false;
        }

        private void EnsureCapacity(int required)
        {
            if (_buffer is not null && _buffer.Length >= required)
            {
                return;
            }

            var nextSize = _buffer is null
                ? Math.Max(DefaultScratchBufferSize, required)
                : Math.Max(_buffer.Length * 2, required);

            var next = ArrayPool<byte>.Shared.Rent(nextSize);
            if (_buffer is not null)
            {
                if (_length > 0)
                {
                    _buffer.AsSpan(0, _length).CopyTo(next);
                }

                ArrayPool<byte>.Shared.Return(_buffer);
            }

            _buffer = next;
        }
    }

    private struct PooledCharBuffer : IDisposable
    {
        private char[]? _buffer;
        private int _length;

        public PooledCharBuffer(int initialCapacity)
        {
            _buffer = initialCapacity > 0 ? ArrayPool<char>.Shared.Rent(initialCapacity) : null;
            _length = 0;
        }

        public readonly int Length => _length;

        public readonly ReadOnlySpan<char> Span =>
            _buffer is null || _length == 0 ? [] : _buffer.AsSpan(0, _length);

        public void Clear() => _length = 0;

        public void Append(ReadOnlySpan<char> data)
        {
            if (data.Length == 0)
            {
                return;
            }

            EnsureCapacity(_length + data.Length);
            data.CopyTo(_buffer.AsSpan(_length));
            _length += data.Length;
        }

        public void Dispose()
        {
            if (_buffer is not null)
            {
                ArrayPool<char>.Shared.Return(_buffer);
                _buffer = null;
            }

            _length = 0;
        }

        private void EnsureCapacity(int required)
        {
            if (_buffer is not null && _buffer.Length >= required)
            {
                return;
            }

            var nextSize = _buffer is null
                ? Math.Max(DefaultScratchBufferSize, required)
                : Math.Max(_buffer.Length * 2, required);

            var next = ArrayPool<char>.Shared.Rent(nextSize);
            if (_buffer is not null)
            {
                if (_length > 0)
                {
                    _buffer.AsSpan(0, _length).CopyTo(next);
                }

                ArrayPool<char>.Shared.Return(_buffer);
            }

            _buffer = next;
        }
    }
}
