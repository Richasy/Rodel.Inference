// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>One part of a message, in the shape <c>llama-server</c> parses.</summary>
/// <remarks>
/// A flat record rather than a hierarchy because it is written by hand and never read back: the
/// worker's replies carry no media.
/// </remarks>
internal sealed record ChatPartDto
{
    /// <summary>The discriminator: <c>text</c>, <c>image_url</c> or <c>input_audio</c>.</summary>
    public required string Type { get; init; }

    /// <summary>Text, for a <c>text</c> part.</summary>
    public string? Text { get; init; }

    /// <summary>A <c>data:</c> URI, for an <c>image_url</c> part.</summary>
    public string? Url { get; init; }

    /// <summary>Base64 bytes, for an <c>input_audio</c> part.</summary>
    public string? Data { get; init; }

    /// <summary>The container upstream advertises, for an <c>input_audio</c> part.</summary>
    public string? Format { get; init; }
}

/// <summary>
/// A message's content, which is a string when it is only text and an array when it is not.
/// </summary>
/// <remarks>
/// <para>
/// <b>Both shapes, on purpose.</b> <c>llama-server</c> accepts either, and emitting an array
/// unconditionally would change the bytes of every request this project already sends for the
/// benefit of the few that carry media. The string form is what a text-only conversation has always
/// produced and stays byte-for-byte identical.
/// </para>
/// <para>
/// Order is preserved rather than grouped. Where an image sits relative to the text around it is
/// part of what the user asked, and the canonical request already carries that order.
/// </para>
/// </remarks>
[JsonConverter(typeof(ChatContentConverter))]
internal sealed record ChatContentDto
{
    /// <summary>The whole content as text, when no part was media.</summary>
    public string? Text { get; init; }

    /// <summary>The parts in order, when at least one was media.</summary>
    public IReadOnlyList<ChatPartDto>? Parts { get; init; }

    /// <summary>Content that is only text.</summary>
    /// <param name="text">The text.</param>
    /// <returns>Content rendered as a bare JSON string.</returns>
    public static ChatContentDto FromText(string text) => new() { Text = text };

    /// <summary>Content that carries media.</summary>
    /// <param name="parts">The parts, in the order the caller sent them.</param>
    /// <returns>Content rendered as a JSON array.</returns>
    public static ChatContentDto FromParts(IReadOnlyList<ChatPartDto> parts) => new() { Parts = parts };
}

/// <summary>
/// Writes a message's content as either a string or an array of parts.
/// </summary>
/// <remarks>
/// Hand-written because the shape is a union that the source generator cannot express, and because
/// the exact bytes are worth pinning: a text-only message must serialize exactly as it did before
/// media existed.
/// </remarks>
internal sealed class ChatContentConverter : JsonConverter<ChatContentDto>
{
    /// <inheritdoc />
    /// <remarks>Requests only. Nothing the worker sends back is ever read into this type.</remarks>
    public override ChatContentDto Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        => throw new NotSupportedException("A worker never sends message content back.");

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, ChatContentDto value, JsonSerializerOptions options)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        if (value.Parts is not { Count: > 0 } parts)
        {
            writer.WriteStringValue(value.Text ?? string.Empty);
            return;
        }

        writer.WriteStartArray();

        foreach (var part in parts)
        {
            writer.WriteStartObject();
            writer.WriteString("type", part.Type);

            switch (part.Type)
            {
                case "text":
                    writer.WriteString("text", part.Text ?? string.Empty);
                    break;

                case "image_url":
                    // The nested object is the Chat Completions shape, not the flat string the
                    // Responses API uses. Upstream reads image_url.url.
                    writer.WriteStartObject("image_url");
                    writer.WriteString("url", part.Url ?? string.Empty);
                    writer.WriteEndObject();
                    break;

                case "input_audio":
                    writer.WriteStartObject("input_audio");
                    writer.WriteString("data", part.Data ?? string.Empty);

                    // Upstream sniffs the container from the bytes and ignores this, but the field
                    // is required by the shape it is copying and costs nothing to fill honestly.
                    writer.WriteString("format", part.Format ?? "wav");
                    writer.WriteEndObject();
                    break;

                default:
                    throw new JsonException($"Unknown content part type '{part.Type}'.");
            }

            writer.WriteEndObject();
        }

        writer.WriteEndArray();
    }
}
