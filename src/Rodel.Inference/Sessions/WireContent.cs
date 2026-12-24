// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference;

/// <summary>One part of a message on the wire.</summary>
internal sealed record WirePart
{
    /// <summary>The discriminator: <c>text</c>, <c>image_url</c> or <c>input_audio</c>.</summary>
    public required string Type { get; init; }

    /// <summary>Text, for a <c>text</c> part.</summary>
    public string? Text { get; init; }

    /// <summary>A <c>data:</c> URI, for an <c>image_url</c> part.</summary>
    public string? Url { get; init; }

    /// <summary>Base64 bytes, for an <c>input_audio</c> part.</summary>
    public string? Data { get; init; }

    /// <summary>The container name, for an <c>input_audio</c> part.</summary>
    public string? Format { get; init; }
}

/// <summary>
/// A message's content: a string when it is only text, an array when it carries media.
/// </summary>
/// <remarks>
/// The daemon accepts both, and a text-only conversation keeps producing exactly the bytes it
/// always has. Written by hand rather than through the source generator because the shape is a
/// union, and read is never needed — a response carries no media back.
/// </remarks>
[JsonConverter(typeof(WireContentConverter))]
internal sealed record WireContent
{
    /// <summary>The whole content as text, when no part was media.</summary>
    public string? Text { get; init; }

    /// <summary>The parts in order, when at least one was media.</summary>
    public IReadOnlyList<WirePart>? Parts { get; init; }

    /// <summary>Content that is only text.</summary>
    /// <param name="text">The text.</param>
    /// <returns>Content rendered as a bare JSON string.</returns>
    public static WireContent FromText(string text) => new() { Text = text };

    /// <summary>Content that carries media.</summary>
    /// <param name="parts">The parts, in order.</param>
    /// <returns>Content rendered as a JSON array.</returns>
    public static WireContent FromParts(IReadOnlyList<WirePart> parts) => new() { Parts = parts };
}

/// <summary>Writes a message's content as either a string or an array of parts.</summary>
internal sealed class WireContentConverter : JsonConverter<WireContent>
{
    /// <inheritdoc />
    public override WireContent Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        => throw new NotSupportedException("A response never carries message content back.");

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, WireContent value, JsonSerializerOptions options)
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
                    writer.WriteStartObject("image_url");
                    writer.WriteString("url", part.Url ?? string.Empty);
                    writer.WriteEndObject();
                    break;

                case "input_audio":
                    writer.WriteStartObject("input_audio");
                    writer.WriteString("data", part.Data ?? string.Empty);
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
