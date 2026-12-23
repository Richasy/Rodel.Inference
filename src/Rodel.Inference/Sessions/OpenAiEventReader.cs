// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using static Rodel.Inference.OpenAiChunkParser;

namespace Rodel.Inference;

/// <summary>
/// Reads an OpenAI event stream back into the canonical events it was rendered from.
/// </summary>
/// <remarks>
/// <para>
/// Parses directly over UTF-8 byte spans with <see cref="System.Text.Json.Utf8JsonReader"/> so
/// steady-state streaming allocates only canonical events and delta strings rather than per-frame
/// DTO graphs or intermediate line strings.
/// </para>
/// <para>
/// Two details of the daemon's rendering shape this reader: usage arrives in a trailing chunk
/// after <c>finish_reason</c> (held until <c>[DONE]</c>), and malformed non-empty JSON frames emit
/// one terminal <see cref="InferenceEvent.Failed"/> event while suppressing any subsequent
/// <c>[DONE]</c> success marker.
/// </para>
/// </remarks>
internal sealed class OpenAiEventReader
{
    /// <summary>The payload of the frame that terminates every OpenAI-compatible stream.</summary>
    public const string DonePayload = "[DONE]";

    private const int DefaultReadBufferSize = 16 * 1024;
    private const int DefaultScratchBufferSize = 4 * 1024;
    private const int StackUtf8Threshold = 1024;

    private readonly ChunkScratch _scratch = new();
    private Dictionary<int, string>? _callIds;
    private List<InferenceEvent>? _eventScratch;
    private InferenceFinishReason? _finish;
    private InferenceUsage? _usage;
    private bool _failed;

    /// <summary>
    /// Reads an SSE byte stream directly using pooled UTF-8 buffers without intermediate
    /// <see cref="StreamReader"/> line allocations.
    /// </summary>
    public static async IAsyncEnumerable<InferenceEvent> ReadAsync(
        Stream stream,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);

        var readBuffer = ArrayPool<byte>.Shared.Rent(DefaultReadBufferSize);
        var lineBuffer = new PooledByteBuffer(DefaultScratchBufferSize);
        var eventBuffer = new PooledByteBuffer(DefaultScratchBufferSize);
        var scratch = new ChunkScratch();
        Dictionary<int, string>? callIds = null;
        InferenceFinishReason? finish = null;
        InferenceUsage? usage = null;
        var pendingCr = false;
        var checkedBom = false;
        var terminated = false;

        try
        {
            var eof = false;
            while (!eof)
            {
                cancellationToken.ThrowIfCancellationRequested();

                var (read, transportFailure) = await ReadChunkAsync(
                    stream,
                    readBuffer.AsMemory(0, DefaultReadBufferSize),
                    cancellationToken).ConfigureAwait(false);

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
                    if (read >= 3 && readBuffer[0] == 0xEF && readBuffer[1] == 0xBB && readBuffer[2] == 0xBF)
                    {
                        pos = 3;
                    }
                }

                while (true)
                {
                    var dispatchEvent = false;
                    if (!eof)
                    {
                        if (pos >= read)
                        {
                            break;
                        }

                        if (pendingCr)
                        {
                            pendingCr = false;
                            if (readBuffer[pos] == (byte)'\n')
                            {
                                pos++;
                                continue;
                            }
                        }

                        var remaining = readBuffer.AsSpan(pos, read - pos);
                        var newlineIndex = remaining.IndexOfAny((byte)'\r', (byte)'\n');
                        if (newlineIndex < 0)
                        {
                            lineBuffer.Append(remaining);
                            break;
                        }

                        pendingCr = remaining[newlineIndex] == (byte)'\r';
                        var segment = remaining[..newlineIndex];
                        pos += newlineIndex + 1;

                        if (lineBuffer.Length == 0)
                        {
                            dispatchEvent = ProcessSseLine(segment, ref eventBuffer);
                        }
                        else
                        {
                            lineBuffer.Append(segment);
                            dispatchEvent = ProcessSseLine(lineBuffer.Span, ref eventBuffer);
                            lineBuffer.Clear();
                        }
                    }
                    else if (lineBuffer.Length > 0)
                    {
                        dispatchEvent = ProcessSseLine(lineBuffer.Span, ref eventBuffer);
                        lineBuffer.Clear();
                    }
                    else if (eventBuffer.HasData)
                    {
                        dispatchEvent = true;
                    }
                    else
                    {
                        break;
                    }

                    if (!dispatchEvent)
                    {
                        continue;
                    }

                    var payload = TrimAscii(eventBuffer.Span);
                    if (payload.IsEmpty)
                    {
                        eventBuffer.Clear();
                        continue;
                    }

                    if (payload.SequenceEqual("[DONE]"u8))
                    {
                        eventBuffer.Clear();
                        terminated = true;
                        goto FinalizeStream;
                    }

                    ParseChunk(payload, scratch);
                    eventBuffer.Clear();

                    if (scratch.Error is { } error)
                    {
                        yield return new InferenceEvent.Failed(error);
                        yield break;
                    }

                    if (scratch.HasUsage)
                    {
                        usage = BuildUsage(scratch);
                    }

                    if (scratch.FirstHasRole)
                    {
                        yield return CreateStarted(scratch);
                    }

                    if (scratch.FirstContent is { Length: > 0 } content)
                    {
                        yield return new InferenceEvent.TextDelta(content);
                    }

                    if (scratch.FirstReasoning is { Length: > 0 } reasoning)
                    {
                        yield return new InferenceEvent.ReasoningDelta(reasoning);
                    }

                    if (scratch.FirstToolCalls is { Count: > 0 } firstCalls)
                    {
                        callIds ??= [];
                        foreach (var call in firstCalls)
                        {
                            if (call.Id is { Length: > 0 } id)
                            {
                                callIds[call.Index] = id;
                            }

                            if (!callIds.TryGetValue(call.Index, out var callId))
                            {
                                continue;
                            }

                            if (call.Name is { Length: > 0 } name)
                            {
                                yield return new InferenceEvent.ToolCallStarted(callId, call.Index, name);
                            }

                            if (call.Arguments is { Length: > 0 } arguments)
                            {
                                yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
                            }
                        }
                    }

                    if (scratch.FirstHasFinishReason)
                    {
                        finish = scratch.FirstFinishReason;
                    }

                    if (scratch.ExtraChoices is { Count: > 0 } extraChoices)
                    {
                        foreach (var choice in extraChoices)
                        {
                            if (choice.HasRole)
                            {
                                yield return CreateStarted(scratch);
                            }

                            if (choice.Content is { Length: > 0 } extraContent)
                            {
                                yield return new InferenceEvent.TextDelta(extraContent);
                            }

                            if (choice.Reasoning is { Length: > 0 } extraReasoning)
                            {
                                yield return new InferenceEvent.ReasoningDelta(extraReasoning);
                            }

                            if (choice.ToolCalls is { Count: > 0 } extraCalls)
                            {
                                callIds ??= [];
                                foreach (var call in extraCalls)
                                {
                                    if (call.Id is { Length: > 0 } id)
                                    {
                                        callIds[call.Index] = id;
                                    }

                                    if (!callIds.TryGetValue(call.Index, out var callId))
                                    {
                                        continue;
                                    }

                                    if (call.Name is { Length: > 0 } name)
                                    {
                                        yield return new InferenceEvent.ToolCallStarted(callId, call.Index, name);
                                    }

                                    if (call.Arguments is { Length: > 0 } arguments)
                                    {
                                        yield return new InferenceEvent.ToolCallArgumentsDelta(callId, arguments);
                                    }
                                }
                            }

                            if (choice.HasFinishReason)
                            {
                                finish = choice.FinishReason;
                            }
                        }
                    }
                }
            }

        FinalizeStream:
            if (!terminated)
            {
                yield return new InferenceEvent.Failed(DaemonErrorMapper.FromTruncatedStream());
                yield break;
            }

            yield return new InferenceEvent.Completed(finish ?? InferenceFinishReason.Stop, usage);
        }
        finally
        {
            eventBuffer.Dispose();
            lineBuffer.Dispose();
            ArrayPool<byte>.Shared.Return(readBuffer);
        }
    }

    /// <summary>
    /// Turns one frame payload into the canonical events it carries.
    /// </summary>
    /// <param name="payload">The text after <c>data:</c>, excluding the frame terminator.</param>
    /// <returns>Zero or more events, in order.</returns>
    public IReadOnlyList<InferenceEvent> Read(string payload)
    {
        if (_failed || string.IsNullOrWhiteSpace(payload))
        {
            return [];
        }

        var maxBytes = Encoding.UTF8.GetMaxByteCount(payload.Length);
        if (maxBytes <= StackUtf8Threshold)
        {
            Span<byte> stackBuffer = stackalloc byte[maxBytes];
            var written = Encoding.UTF8.GetBytes(payload, stackBuffer);
            return Read(stackBuffer[..written]);
        }

        var rented = ArrayPool<byte>.Shared.Rent(maxBytes);
        try
        {
            var written = Encoding.UTF8.GetBytes(payload, rented);
            return Read(rented.AsSpan(0, written));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Turns one UTF-8 frame payload into the canonical events it carries.
    /// </summary>
    public IReadOnlyList<InferenceEvent> Read(ReadOnlySpan<byte> payload)
    {
        if (_failed)
        {
            return [];
        }

        var trimmed = TrimAscii(payload);
        if (trimmed.IsEmpty || trimmed[0] == (byte)':' || trimmed.SequenceEqual("[DONE]"u8))
        {
            return [];
        }

        ParseChunk(trimmed, _scratch);

        if (_scratch.Error is { } error)
        {
            _failed = true;
            return [new InferenceEvent.Failed(error)];
        }

        if (_scratch.HasUsage)
        {
            _usage = BuildUsage(_scratch);
        }

        if (_scratch.FirstHasFinishReason)
        {
            _finish = _scratch.FirstFinishReason;
        }

        var hasExtraChoices = _scratch.ExtraChoices is { Count: > 0 };
        var hasFirstTools = _scratch.FirstToolCalls is { Count: > 0 };

        // Fast path for steady-state single-delta frames (0 or 1 event, no list scratch needed).
        if (!hasExtraChoices && !hasFirstTools && !_scratch.FirstHasRole)
        {
            var content = _scratch.FirstContent;
            var reasoning = _scratch.FirstReasoning;

            if (content is { Length: > 0 } && reasoning is not { Length: > 0 })
            {
                return [new InferenceEvent.TextDelta(content)];
            }

            if (reasoning is { Length: > 0 } && content is not { Length: > 0 })
            {
                return [new InferenceEvent.ReasoningDelta(reasoning)];
            }

            if (content is not { Length: > 0 } && reasoning is not { Length: > 0 })
            {
                return [];
            }
        }

        _eventScratch ??= [];
        _eventScratch.Clear();

        AppendChoice(
            _scratch.FirstHasRole,
            _scratch.FirstContent,
            _scratch.FirstReasoning,
            _scratch.FirstToolCalls,
            _eventScratch);

        if (hasExtraChoices)
        {
            foreach (var choice in _scratch.ExtraChoices!)
            {
                AppendChoice(choice.HasRole, choice.Content, choice.Reasoning, choice.ToolCalls, _eventScratch);
                if (choice.HasFinishReason)
                {
                    _finish = choice.FinishReason;
                }
            }
        }

        return _eventScratch.Count == 0 ? [] : [.. _eventScratch];
    }

    /// <summary>
    /// Emits whatever was held back until the stream ended.
    /// </summary>
    /// <param name="terminated">Whether the terminal marker was actually seen.</param>
    /// <returns>The terminal event, or nothing when the stream already failed.</returns>
    public IReadOnlyList<InferenceEvent> Complete(bool terminated)
    {
        if (_failed)
        {
            return [];
        }

        if (!terminated)
        {
            _failed = true;
            return [new InferenceEvent.Failed(DaemonErrorMapper.FromTruncatedStream())];
        }

        return [new InferenceEvent.Completed(_finish ?? InferenceFinishReason.Stop, _usage)];
    }

    private void AppendChoice(
        bool hasRole,
        string? content,
        string? reasoning,
        List<ToolCallDelta>? toolCalls,
        List<InferenceEvent> output)
    {
        if (hasRole)
        {
            output.Add(CreateStarted(_scratch));
        }

        if (content is { Length: > 0 })
        {
            output.Add(new InferenceEvent.TextDelta(content));
        }

        if (reasoning is { Length: > 0 })
        {
            output.Add(new InferenceEvent.ReasoningDelta(reasoning));
        }

        if (toolCalls is not { Count: > 0 })
        {
            return;
        }

        _callIds ??= [];
        foreach (var call in toolCalls)
        {
            if (call.Id is { Length: > 0 } id)
            {
                _callIds[call.Index] = id;
            }

            if (!_callIds.TryGetValue(call.Index, out var callId))
            {
                continue;
            }

            if (call.Name is { Length: > 0 } name)
            {
                output.Add(new InferenceEvent.ToolCallStarted(callId, call.Index, name));
            }

            if (call.Arguments is { Length: > 0 } arguments)
            {
                output.Add(new InferenceEvent.ToolCallArgumentsDelta(callId, arguments));
            }
        }
    }

    private static InferenceEvent.Started CreateStarted(ChunkScratch scratch) =>
        new(
            scratch.Id ?? string.Empty,
            new ModelId { Name = scratch.Model ?? string.Empty },
            DateTimeOffset.FromUnixTimeSeconds(scratch.Created));

    private static InferenceUsage BuildUsage(ChunkScratch scratch) =>
        new(
            scratch.PromptTokens,
            scratch.CompletionTokens,
            scratch.CachedTokens,
            scratch.PromptTokensProcessed,
            scratch.PromptMilliseconds,
            scratch.CompletionMilliseconds)
        {
            DraftTokens = scratch.DraftTokens,
            AcceptedDraftTokens = scratch.AcceptedDraftTokens,
        };

    private static bool ProcessSseLine(ReadOnlySpan<byte> line, ref PooledByteBuffer eventBuffer)
    {
        if (line.IsEmpty)
        {
            return eventBuffer.HasData;
        }

        // SSE comment lines start with ':' and must never fail or corrupt an event stream.
        if (line[0] == (byte)':')
        {
            return false;
        }

        if (line.StartsWith("data:"u8))
        {
            var value = line[5..];
            if (!value.IsEmpty && value[0] == (byte)' ')
            {
                value = value[1..];
            }

            eventBuffer.AppendDataLine(value);
            return false;
        }

        if (line.SequenceEqual("data"u8))
        {
            eventBuffer.AppendDataLine([]);
            return false;
        }

        // Ignore other SSE fields (event:, id:, retry:).
        return false;
    }

    private static async ValueTask<(int Read, InferenceError? Failure)> ReadChunkAsync(
        Stream stream,
        Memory<byte> buffer,
        CancellationToken cancellationToken)
    {
        try
        {
            var read = await stream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
            return (read, null);
        }
        catch (Exception failure) when (failure is IOException or HttpRequestException or SocketException
            && !cancellationToken.IsCancellationRequested)
        {
            return (0, DaemonErrorMapper.FromTransportException(failure));
        }
    }

    private struct PooledByteBuffer(int initialCapacity) : IDisposable
    {
        private byte[]? _buffer = initialCapacity > 0 ? ArrayPool<byte>.Shared.Rent(initialCapacity) : null;
        private int _length;

        public readonly int Length => _length;

        public bool HasData { get; private set; }

        public readonly ReadOnlySpan<byte> Span =>
            _buffer is null ? [] : _buffer.AsSpan(0, _length);

        public void Append(ReadOnlySpan<byte> data)
        {
            if (data.IsEmpty)
            {
                return;
            }

            EnsureCapacity(_length + data.Length);
            data.CopyTo(_buffer.AsSpan(_length));
            _length += data.Length;
        }

        public void AppendDataLine(ReadOnlySpan<byte> data)
        {
            if (HasData)
            {
                EnsureCapacity(_length + 1 + data.Length);
                _buffer![_length++] = (byte)'\n';
            }
            else
            {
                HasData = true;
                EnsureCapacity(_length + data.Length);
            }

            if (!data.IsEmpty)
            {
                data.CopyTo(_buffer.AsSpan(_length));
                _length += data.Length;
            }
        }

        public void Clear()
        {
            _length = 0;
            HasData = false;
        }

        public void Dispose()
        {
            if (_buffer is { } rented)
            {
                _buffer = null;
                _length = 0;
                HasData = false;
                ArrayPool<byte>.Shared.Return(rented);
            }
        }

        private void EnsureCapacity(int required)
        {
            if (_buffer is not null && required <= _buffer.Length)
            {
                return;
            }

            var targetSize = Math.Max(
                required,
                _buffer is null ? DefaultScratchBufferSize : _buffer.Length * 2);
            var next = ArrayPool<byte>.Shared.Rent(targetSize);
            if (_buffer is not null)
            {
                _buffer.AsSpan(0, _length).CopyTo(next);
                ArrayPool<byte>.Shared.Return(_buffer);
            }

            _buffer = next;
        }
    }
}

