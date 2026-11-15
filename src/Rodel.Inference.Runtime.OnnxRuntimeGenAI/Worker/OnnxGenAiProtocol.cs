// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
/// <b>Frames are length-bound and validated.</b> A line longer than
/// <see cref="OnnxGenAiFrames.MaxFrameLength"/> or one that does not parse is an explicit failure,
/// not something read past — a worker and a parent that disagree about a frame boundary must fail
/// loudly rather than silently desynchronise.
/// </para>
/// <para>
/// Serialization is source-generated; nothing here uses the reflection serializer the AOT gate
/// rejects.
/// </para>
/// </remarks>
internal static class OnnxGenAiFrames
{
    /// <summary>The largest frame either side will emit or accept, in characters.</summary>
    /// <remarks>
    /// Generous for a prompt replayed as a conversation, and bounded so a corrupt or hostile stream
    /// cannot ask the reader to buffer without limit.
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
    [JsonPropertyName("type")]
    public required string Type { get; init; }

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
    [JsonPropertyName("type")]
    public required string Type { get; init; }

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

/// <summary>Reads and writes protocol frames, enforcing the length bound.</summary>
internal static class OnnxGenAiProtocol
{
    // The relaxed encoder, so a Chinese or Japanese text delta is not tripled in size one short
    // token at a time and does not arrive as \uXXXX. The frames travel between two of this project's
    // own processes, but the same convention the wire surfaces follow applies. Built as a
    // source-generated context over explicit options, never the reflection serializer the AOT gate
    // rejects.
    private static readonly OnnxGenAiProtocolContext Relaxed = new(new JsonSerializerOptions
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    });

    /// <summary>Serializes a command frame to a single JSON line.</summary>
    /// <param name="frame">The frame.</param>
    /// <returns>The JSON, without a trailing newline.</returns>
    public static string WriteCommand(OnnxGenAiCommandFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        return JsonSerializer.Serialize(frame, Relaxed.OnnxGenAiCommandFrame);
    }

    /// <summary>Serializes a response frame to a single JSON line.</summary>
    /// <param name="frame">The frame.</param>
    /// <returns>The JSON, without a trailing newline.</returns>
    public static string WriteResponse(OnnxGenAiResponseFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        return JsonSerializer.Serialize(frame, Relaxed.OnnxGenAiResponseFrame);
    }

    /// <summary>Serializes the flattened conversation the worker feeds to its chat template.</summary>
    /// <param name="messages">The messages.</param>
    /// <returns>A JSON array of <c>{role, content}</c> objects, non-ASCII left readable.</returns>
    public static string WriteMessages(IReadOnlyList<OnnxGenAiChatMessageDto> messages)
    {
        ArgumentNullException.ThrowIfNull(messages);
        return JsonSerializer.Serialize(
            new List<OnnxGenAiChatMessageDto>(messages),
            Relaxed.ListOnnxGenAiChatMessageDto);
    }

    /// <summary>Parses a command frame from a line.</summary>
    /// <param name="line">The JSON line.</param>
    /// <returns>The frame.</returns>
    /// <exception cref="OnnxGenAiProtocolException">The line is too long, empty, or not a valid frame.</exception>
    public static OnnxGenAiCommandFrame ReadCommand(string line)
    {
        var frame = Parse(line, OnnxGenAiProtocolContext.Default.OnnxGenAiCommandFrame);
        return frame.Type is { Length: > 0 }
            ? frame
            : throw new OnnxGenAiProtocolException("A command frame has no 'type'.");
    }

    /// <summary>Parses a response frame from a line.</summary>
    /// <param name="line">The JSON line.</param>
    /// <returns>The frame.</returns>
    /// <exception cref="OnnxGenAiProtocolException">The line is too long, empty, or not a valid frame.</exception>
    public static OnnxGenAiResponseFrame ReadResponse(string line)
    {
        var frame = Parse(line, OnnxGenAiProtocolContext.Default.OnnxGenAiResponseFrame);
        return frame.Type is { Length: > 0 }
            ? frame
            : throw new OnnxGenAiProtocolException("A response frame has no 'type'.");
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
