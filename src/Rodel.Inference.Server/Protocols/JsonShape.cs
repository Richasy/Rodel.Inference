// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Pipelines;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Non-throwing JSON shape inspection and shared wire-encoding utilities for protocol translators.
/// </summary>
internal static class JsonShape
{
    public static JsonWriterOptions RelaxedWriterOptions { get; } = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        Indented = false,
    };

    /// <summary>
    /// Reads an optional string property from a JSON object.
    /// Returns <see langword="false"/> if <paramref name="obj"/> is not an object or if the property
    /// exists with a non-string, non-null JSON value.
    /// </summary>
    public static bool TryReadOptionalString(JsonElement obj, string propertyName, out string? value)
    {
        if (obj.ValueKind is not JsonValueKind.Object)
        {
            value = null;
            return false;
        }

        if (!obj.TryGetProperty(propertyName, out var property) || property.ValueKind is JsonValueKind.Null)
        {
            value = null;
            return true;
        }

        if (property.ValueKind is JsonValueKind.String)
        {
            value = property.GetString();
            return true;
        }

        value = null;
        return false;
    }

    /// <summary>
    /// Reads a required string property from a JSON object.
    /// Returns <see langword="false"/> if missing, null, or not a JSON string.
    /// </summary>
    public static bool TryReadRequiredString(JsonElement obj, string propertyName, out string? value)
    {
        if (obj.ValueKind is JsonValueKind.Object
            && obj.TryGetProperty(propertyName, out var property)
            && property.ValueKind is JsonValueKind.String)
        {
            value = property.GetString();
            return true;
        }

        value = null;
        return false;
    }

    /// <summary>
    /// Canonicalizes any JSON element into compact, single-line JSON using the relaxed encoder so
    /// pretty-printed request payloads never split an SSE <c>data:</c> frame across lines.
    /// </summary>
    public static RawJson ToCompactRawJson(JsonElement element)
    {
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer, RelaxedWriterOptions))
        {
            element.WriteTo(writer);
        }

        return new RawJson(Encoding.UTF8.GetString(buffer.WrittenSpan));
    }

    /// <summary>
    /// Writes a single completed UTF-8 frame into <paramref name="output"/> and flushes it immediately
    /// without allocating an async state machine on the synchronous completion path.
    /// </summary>
    public static ValueTask FlushFrameAsync(
        PipeWriter output,
        ReadOnlySpan<byte> frame,
        CancellationToken cancellationToken)
    {
        output.Write(frame);
        var pending = output.FlushAsync(cancellationToken);
        if (pending.IsCompletedSuccessfully)
        {
            if (pending.Result.IsCanceled)
            {
                cancellationToken.ThrowIfCancellationRequested();
            }

            return ValueTask.CompletedTask;
        }

        return AwaitFlushAsync(pending, cancellationToken);
    }

    private static async ValueTask AwaitFlushAsync(
        ValueTask<FlushResult> pending,
        CancellationToken cancellationToken)
    {
        var result = await pending.ConfigureAwait(false);
        if (result.IsCanceled)
        {
            cancellationToken.ThrowIfCancellationRequested();
        }
    }
}
