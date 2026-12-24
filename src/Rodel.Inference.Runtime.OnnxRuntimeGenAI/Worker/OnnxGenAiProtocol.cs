// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The line-delimited JSON protocol an ONNX Runtime GenAI worker speaks over stdio.
/// </summary>
/// <remarks>
/// <para>
/// <b>Stdio, not HTTP.</b> Unlike <c>llama-server</c>, ONNX Runtime GenAI is an in-process library
/// with no server, so this backend supplies its own worker and its own protocol. A small
/// newline-delimited JSON channel is enough for one model and one in-flight request, and it avoids a
/// Kestrel host inside a process whose whole job is to isolate a native library.
/// </para>
/// <para>
/// <b>stdout carries protocol only; stderr is diagnostics.</b> Every frame is one line of JSON on
/// stdout. Anything the worker wants to say to a human — a load banner, a stack trace — goes to
/// stderr, so a stray diagnostic can never be mistaken for a frame.
/// </para>
/// <para>
/// <b>Frames are versioned, correlated, length-bound, and strictly validated.</b> Both sides
/// declare <see cref="OnnxGenAiFrames.ProtocolVersion"/> so an older standalone worker is rejected
/// cleanly before inference, carry per-request <c>request_id</c> correlation on every inference and
/// cancel frame, enforce <see cref="OnnxGenAiFrames.MaxFrameLength"/> while reading and writing
/// before materializing oversized strings, and reject missing required fields or unknown finish
/// reasons rather than silently defaulting them.
/// </para>
/// <para>
/// Serialization is source-generated; nothing here uses the reflection serializer the AOT gate
/// rejects.
/// </para>
/// </remarks>
internal static class OnnxGenAiFrames
{
    /// <summary>The protocol version spoken by both parent and worker.</summary>
    public const int ProtocolVersion = 2;

    /// <summary>The largest frame either side will emit or accept, in characters.</summary>
    /// <remarks>
    /// Generous for a prompt replayed as a conversation, and bounded so a corrupt or hostile stream
    /// cannot ask the reader or writer to buffer without limit.
    /// </remarks>
    public const int MaxFrameLength = 16 * 1024 * 1024;

    // Command frames, parent to worker.
    public const string Infer = "infer";
    public const string Cancel = "cancel";
    public const string Shutdown = "shutdown";

    // Response frames, worker to parent.
    public const string Ready = "ready";
    public const string StartupFailed = "startup_failed";
    public const string TextDelta = "text_delta";
    public const string Usage = "usage";
    public const string Completed = "completed";
    public const string Failed = "failed";
}

/// <summary>One message in the flattened conversation the worker templates.</summary>
/// <param name="Role">The role, lower-cased: <c>system</c>, <c>user</c>, <c>assistant</c> or <c>tool</c>.</param>
/// <param name="Content">The message text. Only text survives to the worker; media is refused earlier.</param>
internal sealed record OnnxGenAiChatMessageDto(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content)
{
    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; init; }
}

/// <summary>The sampling parameters the worker maps onto GenAI search options.</summary>
internal sealed record OnnxGenAiSamplingDto
{
    [JsonPropertyName("temperature")]
    public float? Temperature { get; init; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; init; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; init; }

    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; init; }

    [JsonPropertyName("seed")]
    public ulong? Seed { get; init; }

    [JsonPropertyName("repeat_penalty")]
    public float? RepeatPenalty { get; init; }

    [JsonPropertyName("stop")]
    public IReadOnlyList<string>? Stop { get; init; }
}

/// <summary>A command frame the parent sends to the worker.</summary>
/// <remarks>
/// One envelope with a discriminating <see cref="Type"/> rather than a polymorphic hierarchy, so the
/// source generator has a single closed type to serialize. Only <see cref="OnnxGenAiFrames.Infer"/>
/// carries a payload.
/// </remarks>
internal sealed record OnnxGenAiCommandFrame
{
    [JsonPropertyName("protocol_version")]
    public int? ProtocolVersion { get; init; }

    [JsonPropertyName("type")]
    public required string Type { get; init; }

    [JsonPropertyName("request_id")]
    public string? RequestId { get; init; }

    [JsonPropertyName("messages")]
    public IReadOnlyList<OnnxGenAiChatMessageDto>? Messages { get; init; }

    [JsonPropertyName("sampling")]
    public OnnxGenAiSamplingDto? Sampling { get; init; }
}

/// <summary>The token accounting a worker reports.</summary>
internal sealed record OnnxGenAiUsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; init; }

    [JsonPropertyName("completion_tokens")]
    public int CompletionTokens { get; init; }

    [JsonPropertyName("completion_ms")]
    public double? CompletionMilliseconds { get; init; }
}

/// <summary>An error a worker reports, shaped so the parent can rebuild an <see cref="InferenceError"/>.</summary>
internal sealed record OnnxGenAiErrorDto
{
    [JsonPropertyName("kind")]
    public required string Kind { get; init; }

    [JsonPropertyName("message")]
    public required string Message { get; init; }

    [JsonPropertyName("detail")]
    public string? Detail { get; init; }
}

/// <summary>A response frame the worker sends to the parent.</summary>
internal sealed record OnnxGenAiResponseFrame
{
    [JsonPropertyName("protocol_version")]
    public int? ProtocolVersion { get; init; }

    [JsonPropertyName("type")]
    public required string Type { get; init; }

    [JsonPropertyName("request_id")]
    public string? RequestId { get; init; }

    [JsonPropertyName("device_memory")]
    public IReadOnlyDictionary<string, ulong>? DeviceMemory { get; init; }

    [JsonPropertyName("device_memory_known")]
    public bool? DeviceMemoryKnown { get; init; }

    // The canonical CUDA0 device totals a --probe run reports. Kept as scalars because the probe
    // reports exactly one device; a load run leaves these null and reports its allocation delta in
    // device_memory instead.
    [JsonPropertyName("device_total_bytes")]
    public ulong? DeviceTotalBytes { get; init; }

    [JsonPropertyName("device_free_bytes")]
    public ulong? DeviceFreeBytes { get; init; }

    // The highest ONNX IR version a --probe run measured this runtime will accept, so the parent can
    // reject a model declaring a newer IR before it launches a serve worker.
    [JsonPropertyName("max_ir_version")]
    public int? MaxIrVersion { get; init; }

    [JsonPropertyName("text")]
    public string? Text { get; init; }

    [JsonPropertyName("usage")]
    public OnnxGenAiUsageDto? Usage { get; init; }

    [JsonPropertyName("finish_reason")]
    public string? FinishReason { get; init; }

    [JsonPropertyName("error")]
    public OnnxGenAiErrorDto? Error { get; init; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OnnxGenAiCommandFrame))]
[JsonSerializable(typeof(OnnxGenAiResponseFrame))]
[JsonSerializable(typeof(List<OnnxGenAiChatMessageDto>))]
internal sealed partial class OnnxGenAiProtocolContext : JsonSerializerContext;

/// <summary>Reads and writes protocol frames, enforcing length bounds and strict field schemas.</summary>
internal static class OnnxGenAiProtocol
{
    // The relaxed encoder, so a Chinese or Japanese text delta is not tripled in size one short
    // token at a time and does not arrive as \uXXXX. Built as a source-generated context over
    // explicit options, never the reflection serializer the AOT gate rejects.
    private static readonly OnnxGenAiProtocolContext Relaxed = new(new JsonSerializerOptions
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    });

    private static readonly JsonWriterOptions RelaxedWriterOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>Serializes a command frame to a single JSON line within the protocol frame bound.</summary>
    public static string WriteCommand(OnnxGenAiCommandFrame frame) =>
        WriteCommand(frame, OnnxGenAiFrames.MaxFrameLength);

    /// <summary>Serializes a command frame to a single JSON line enforcing <paramref name="maxChars"/> while writing.</summary>
    public static string WriteCommand(OnnxGenAiCommandFrame frame, int maxChars)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxChars, 0);
        ValidateCommand(frame);
        return WriteBounded(frame, Relaxed.OnnxGenAiCommandFrame, maxChars);
    }

    /// <summary>Serializes a response frame to a single JSON line within the protocol frame bound.</summary>
    public static string WriteResponse(OnnxGenAiResponseFrame frame) =>
        WriteResponse(frame, OnnxGenAiFrames.MaxFrameLength);

    /// <summary>Serializes a response frame to a single JSON line enforcing <paramref name="maxChars"/> while writing.</summary>
    public static string WriteResponse(OnnxGenAiResponseFrame frame, int maxChars)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxChars, 0);
        return WriteBounded(frame, Relaxed.OnnxGenAiResponseFrame, maxChars);
    }

    /// <summary>Serializes the flattened conversation the worker feeds to its chat template.</summary>
    public static string WriteMessages(IReadOnlyList<OnnxGenAiChatMessageDto> messages)
    {
        ArgumentNullException.ThrowIfNull(messages);
        return JsonSerializer.Serialize(
            new List<OnnxGenAiChatMessageDto>(messages),
            Relaxed.ListOnnxGenAiChatMessageDto);
    }

    /// <summary>Describes a protocol version mismatch, or returns null when compatible.</summary>
    public static string? DescribeProtocolMismatch(int? protocolVersion) => protocolVersion switch
    {
        OnnxGenAiFrames.ProtocolVersion => null,
        null =>
            $"The ONNX Runtime GenAI worker speaks an unversioned protocol (expected protocol version "
            + $"{OnnxGenAiFrames.ProtocolVersion}). Update or reinstall the standalone rin-onnx-worker "
            + "binary so it matches this version of Rodel.Inference.",
        var version =>
            $"The ONNX Runtime GenAI worker speaks protocol version {version} (expected protocol version "
            + $"{OnnxGenAiFrames.ProtocolVersion}). Update or reinstall the standalone rin-onnx-worker "
            + "binary so it matches this version of Rodel.Inference.",
    };

    /// <summary>Strictly parses a known <see cref="InferenceFinishReason"/> name (rejecting numbers and unknown strings).</summary>
    public static bool TryParseFinishReason(string? value, out InferenceFinishReason reason)
    {
        switch (value)
        {
            case nameof(InferenceFinishReason.Stop):
                reason = InferenceFinishReason.Stop;
                return true;
            case nameof(InferenceFinishReason.Length):
                reason = InferenceFinishReason.Length;
                return true;
            case nameof(InferenceFinishReason.ToolCalls):
                reason = InferenceFinishReason.ToolCalls;
                return true;
            case nameof(InferenceFinishReason.Cancelled):
                reason = InferenceFinishReason.Cancelled;
                return true;
            default:
                reason = default;
                return false;
        }
    }

    /// <summary>Strictly parses a known <see cref="InferenceErrorKind"/> name (rejecting numbers and unknown strings).</summary>
    public static bool TryParseErrorKind(string? value, out InferenceErrorKind kind)
    {
        switch (value)
        {
            case nameof(InferenceErrorKind.InvalidRequest):
                kind = InferenceErrorKind.InvalidRequest;
                return true;
            case nameof(InferenceErrorKind.ModelNotFound):
                kind = InferenceErrorKind.ModelNotFound;
                return true;
            case nameof(InferenceErrorKind.ModelLoadFailed):
                kind = InferenceErrorKind.ModelLoadFailed;
                return true;
            case nameof(InferenceErrorKind.WorkerCrashed):
                kind = InferenceErrorKind.WorkerCrashed;
                return true;
            case nameof(InferenceErrorKind.Overloaded):
                kind = InferenceErrorKind.Overloaded;
                return true;
            case nameof(InferenceErrorKind.Unauthorized):
                kind = InferenceErrorKind.Unauthorized;
                return true;
            case nameof(InferenceErrorKind.Internal):
                kind = InferenceErrorKind.Internal;
                return true;
            default:
                kind = default;
                return false;
        }
    }

    /// <summary>Parses and strictly validates a command frame from a line.</summary>
    /// <exception cref="OnnxGenAiProtocolException">The line is too long, empty, malformed, or missing required fields.</exception>
    public static OnnxGenAiCommandFrame ReadCommand(string line)
    {
        var frame = Parse(line, OnnxGenAiProtocolContext.Default.OnnxGenAiCommandFrame);
        ValidateCommand(frame);
        return frame;
    }

    /// <summary>
    /// Attempts to parse and validate a command frame while preserving any valid <c>request_id</c>
    /// on failure so the worker can report a correlated <c>InvalidRequest</c> error without forcing
    /// the parent to retire a healthy worker.
    /// </summary>
    public static bool TryReadCommand(
        string line,
        out OnnxGenAiCommandFrame? frame,
        out string? requestId,
        out string? error)
    {
        frame = null;
        requestId = null;
        error = null;

        OnnxGenAiCommandFrame parsed;
        try
        {
            parsed = Parse(line, OnnxGenAiProtocolContext.Default.OnnxGenAiCommandFrame);
        }
        catch (OnnxGenAiProtocolException failure)
        {
            requestId = TryExtractRequestId(line);
            error = failure.Message;
            return false;
        }

        requestId = parsed.RequestId is { Length: > 0 } id ? id : null;
        try
        {
            ValidateCommand(parsed);
        }
        catch (OnnxGenAiProtocolException failure)
        {
            error = failure.Message;
            return false;
        }

        frame = parsed;
        return true;
    }

    private static string? TryExtractRequestId(string line)
    {
        if (string.IsNullOrWhiteSpace(line) || line.Length > OnnxGenAiFrames.MaxFrameLength)
        {
            return null;
        }

        try
        {
            var bytes = Encoding.UTF8.GetBytes(line);
            var reader = new Utf8JsonReader(bytes);
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                return null;
            }

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    return null;
                }

                var isRequestId = reader.ValueTextEquals("request_id"u8);
                if (!reader.Read())
                {
                    return null;
                }

                if (isRequestId)
                {
                    if (reader.TokenType == JsonTokenType.String)
                    {
                        var value = reader.GetString();
                        return value is { Length: > 0 } ? value : null;
                    }

                    return null;
                }

                reader.Skip();
            }
        }
        catch (JsonException)
        {
            // Malformed before request_id could be read: nothing safe to correlate.
        }

        return null;
    }

    /// <summary>Parses and strictly validates a response frame from a line.</summary>
    /// <exception cref="OnnxGenAiProtocolException">The line is too long, empty, malformed, or missing required fields.</exception>
    public static OnnxGenAiResponseFrame ReadResponse(string line)
    {
        var frame = Parse(line, OnnxGenAiProtocolContext.Default.OnnxGenAiResponseFrame);
        ValidateResponse(frame);
        return frame;
    }

    private static void ValidateCommand(OnnxGenAiCommandFrame frame)
    {
        if (frame.Type is not { Length: > 0 })
        {
            throw new OnnxGenAiProtocolException("A command frame has no 'type'.");
        }

        switch (frame.Type)
        {
            case OnnxGenAiFrames.Infer:
                if (frame.RequestId is not { Length: > 0 })
                {
                    throw new OnnxGenAiProtocolException("An 'infer' command frame must include a non-empty 'request_id'.");
                }

                if (frame.Messages is not { Count: > 0 })
                {
                    throw new OnnxGenAiProtocolException("An 'infer' command frame must include at least one message.");
                }

                foreach (var message in frame.Messages)
                {
                    if (message is null
                        || message.Role is not { Length: > 0 }
                        || message.Content is null)
                    {
                        throw new OnnxGenAiProtocolException("An 'infer' command message must include a non-empty 'role' and non-null 'content'.");
                    }
                }

                ValidateSampling(frame.Sampling);
                break;

            case OnnxGenAiFrames.Cancel:
                if (frame.RequestId is not { Length: > 0 })
                {
                    throw new OnnxGenAiProtocolException("A 'cancel' command frame must include a non-empty 'request_id'.");
                }

                break;

            case OnnxGenAiFrames.Shutdown:
                break;

            default:
                throw new OnnxGenAiProtocolException($"Unknown command frame type '{frame.Type}'.");
        }
    }

    private static void ValidateSampling(OnnxGenAiSamplingDto? sampling)
    {
        if (sampling is null)
        {
            return;
        }

        if (sampling.Temperature is { } temperature && !float.IsFinite(temperature))
        {
            throw new OnnxGenAiProtocolException("Sampling 'temperature' must be finite.");
        }

        if (sampling.TopP is { } topP && !float.IsFinite(topP))
        {
            throw new OnnxGenAiProtocolException("Sampling 'top_p' must be finite.");
        }

        if (sampling.RepeatPenalty is { } repeatPenalty && !float.IsFinite(repeatPenalty))
        {
            throw new OnnxGenAiProtocolException("Sampling 'repeat_penalty' must be finite.");
        }

        if (sampling.MaxTokens is <= 0)
        {
            throw new OnnxGenAiProtocolException("Sampling 'max_tokens' must be positive.");
        }
    }

    private static void ValidateResponse(OnnxGenAiResponseFrame frame)
    {
        if (frame.Type is not { Length: > 0 })
        {
            throw new OnnxGenAiProtocolException("A response frame has no 'type'.");
        }

        switch (frame.Type)
        {
            case OnnxGenAiFrames.Ready:
                break;

            case OnnxGenAiFrames.StartupFailed:
                ValidateError(frame.Error, OnnxGenAiFrames.StartupFailed);
                break;

            case OnnxGenAiFrames.TextDelta:
                if (frame.Text is null)
                {
                    throw new OnnxGenAiProtocolException("A 'text_delta' response frame must include a 'text' field.");
                }

                break;

            case OnnxGenAiFrames.Usage:
                if (frame.Usage is null)
                {
                    throw new OnnxGenAiProtocolException("A 'usage' response frame must include a 'usage' object.");
                }

                ValidateUsage(frame.Usage);
                break;

            case OnnxGenAiFrames.Completed:
                if (!TryParseFinishReason(frame.FinishReason, out _))
                {
                    throw new OnnxGenAiProtocolException(
                        $"A 'completed' response frame has an unknown or missing 'finish_reason' ('{frame.FinishReason ?? "(missing)"}').");
                }

                if (frame.Usage is not null)
                {
                    ValidateUsage(frame.Usage);
                }

                break;

            case OnnxGenAiFrames.Failed:
                ValidateError(frame.Error, OnnxGenAiFrames.Failed);
                break;

            default:
                throw new OnnxGenAiProtocolException($"Unknown response frame type '{frame.Type}'.");
        }
    }

    private static void ValidateUsage(OnnxGenAiUsageDto usage)
    {
        if (usage.PromptTokens < 0 || usage.CompletionTokens < 0)
        {
            throw new OnnxGenAiProtocolException("A response 'usage' object must have non-negative token counts.");
        }

        if (usage.CompletionMilliseconds is { } ms && (!double.IsFinite(ms) || ms < 0))
        {
            throw new OnnxGenAiProtocolException("A response 'usage.completion_ms' value must be finite and non-negative.");
        }
    }

    private static void ValidateError(OnnxGenAiErrorDto? error, string frameType)
    {
        if (error is null)
        {
            throw new OnnxGenAiProtocolException($"A '{frameType}' response frame must include an 'error' object.");
        }

        if (!TryParseErrorKind(error.Kind, out _))
        {
            throw new OnnxGenAiProtocolException(
                $"A '{frameType}' response frame has an unknown or missing 'error.kind' ('{error.Kind ?? "(missing)"}').");
        }

        if (error.Message is not { Length: > 0 })
        {
            throw new OnnxGenAiProtocolException($"A '{frameType}' response frame must include a non-empty 'error.message'.");
        }
    }

    private static string WriteBounded<T>(T value, JsonTypeInfo<T> typeInfo, int maxChars)
    {
        using var buffer = new BoundedUtf8BufferWriter(maxChars);
        using (var writer = new Utf8JsonWriter(buffer, RelaxedWriterOptions))
        {
            JsonSerializer.Serialize(writer, value, typeInfo);
            writer.Flush();
        }

        return buffer.GetString();
    }

    private static T Parse<T>(string line, JsonTypeInfo<T> typeInfo)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(line);

        if (line.Length > OnnxGenAiFrames.MaxFrameLength)
        {
            throw new OnnxGenAiProtocolException(
                $"A frame of {line.Length} characters exceeds the {OnnxGenAiFrames.MaxFrameLength} limit.");
        }

        if (string.IsNullOrWhiteSpace(line))
        {
            throw new OnnxGenAiProtocolException("A frame is empty.");
        }

        try
        {
            return JsonSerializer.Deserialize(line, typeInfo)
                ?? throw new OnnxGenAiProtocolException("A frame parsed to null.");
        }
        catch (JsonException failure)
        {
            throw new OnnxGenAiProtocolException($"A frame is not valid JSON: {failure.Message}", failure);
        }
    }

    private sealed class BoundedUtf8BufferWriter(int maxChars) : IBufferWriter<byte>, IDisposable
    {
        private readonly int _maxChars = maxChars;
        private readonly long _maxBytes = (long)maxChars * 3L;
        private byte[] _buffer = ArrayPool<byte>.Shared.Rent(Math.Min(4096, Math.Max(256, maxChars)));
        private int _written;
        private int _charCount;

        public void Advance(int count)
        {
            if (count < 0 || _written + count > _buffer.Length)
            {
                throw new InvalidOperationException("Buffer advance out of range.");
            }

            var slice = _buffer.AsSpan(_written, count);
            for (var i = 0; i < slice.Length; i++)
            {
                var b = slice[i];
                if ((b & 0xC0) == 0x80)
                {
                    continue;
                }

                _charCount += b >= 0xF0 ? 2 : 1;
                if (_charCount > _maxChars)
                {
                    throw new OnnxGenAiProtocolException(
                        $"An outbound frame exceeds the {_maxChars} character limit.");
                }
            }

            _written += count;
        }

        public Memory<byte> GetMemory(int sizeHint = 0)
        {
            EnsureCapacity(sizeHint);
            return _buffer.AsMemory(_written);
        }

        public Span<byte> GetSpan(int sizeHint = 0)
        {
            EnsureCapacity(sizeHint);
            return _buffer.AsSpan(_written);
        }

        public string GetString() => Encoding.UTF8.GetString(_buffer, 0, _written);

        public void Dispose()
        {
            var rented = _buffer;
            _buffer = [];
            if (rented.Length > 0)
            {
                ArrayPool<byte>.Shared.Return(rented);
            }
        }

        private void EnsureCapacity(int sizeHint)
        {
            var required = Math.Max(sizeHint, 256);
            if (_buffer.Length - _written >= required)
            {
                return;
            }

            var neededTotal = (long)_written + required;
            if (neededTotal > _maxBytes + 256 && _charCount >= _maxChars)
            {
                throw new OnnxGenAiProtocolException(
                    $"An outbound frame exceeds the {_maxChars} character limit.");
            }

            var nextSize = (int)Math.Min(
                Math.Max((long)_buffer.Length * 2L, neededTotal),
                Math.Min(int.MaxValue, _maxBytes + 4096));

            if (nextSize < neededTotal)
            {
                throw new OnnxGenAiProtocolException(
                    $"An outbound frame exceeds the {_maxChars} character limit.");
            }

            var next = ArrayPool<byte>.Shared.Rent(nextSize);
            _buffer.AsSpan(0, _written).CopyTo(next);
            ArrayPool<byte>.Shared.Return(_buffer);
            _buffer = next;
        }
    }
}

/// <summary>A malformed or oversized worker protocol frame.</summary>
internal sealed class OnnxGenAiProtocolException : Exception
{
    public OnnxGenAiProtocolException(string message)
        : base(message)
    {
    }

    public OnnxGenAiProtocolException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}
