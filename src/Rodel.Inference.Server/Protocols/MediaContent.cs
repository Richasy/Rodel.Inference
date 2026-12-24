// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference.Server;

/// <summary>
/// Reads the media a client attached, and refuses what a local server must not accept.
/// </summary>
/// <remarks>
/// <para>
/// <b>One reader for three surfaces.</b> Chat Completions, Responses and Anthropic Messages spell
/// an image three different ways — a nested <c>image_url</c> object, a flat <c>image_url</c> string
/// and a <c>source</c> block — but all three arrive here as a media type and some bytes, and all
/// three have to apply the same rules. Three copies of those rules would be three chances to
/// disagree about what is allowed.
/// </para>
/// <para>
/// <b>Remote URLs are refused, not fetched.</b> <c>llama-server</c> accepts an <c>http(s)://</c>
/// URL in <c>image_url.url</c> and downloads it with <c>common_remote_get_content</c>, with no flag
/// to turn that off — so forwarding a caller's URL would hand this machine's network position to
/// whoever wrote it. That is server-side request forgery, and it is not hypothetical: vLLM shipped
/// it (<see href="https://github.com/vllm-project/vllm/security/advisories/GHSA-3f6c-7fw2-ppm4">GHSA-3f6c-7fw2-ppm4</see>,
/// fixed by adding an allow-list), llama-cpp-python shipped it unpatched, and LMDeploy carries
/// CVE-2026-63764 for it. A local inference server has no reason to make outbound connections on
/// behalf of a request, so this refuses with the remedy rather than reaching for the network.
/// <c>file://</c> is refused for the same reason and a worse one: it reads this machine's disk.
/// </para>
/// <para>
/// <b>The refusal names what was wrong.</b> An image that silently vanished is the defect this
/// whole feature exists to remove; replacing it with an error nobody can act on would be a smaller
/// version of the same thing.
/// </para>
/// </remarks>
public static class MediaContent
{
    /// <summary>The image media types both OpenAI and Anthropic accept.</summary>
    /// <remarks>
    /// Identical lists on both sides, so there is nothing to reconcile. Anything else is refused
    /// rather than passed down: the projector decodes what it was trained on, and an unrecognised
    /// container reaches it as a decode failure inside the worker.
    /// </remarks>
    private static readonly string[] ImageTypes =
        ["image/jpeg", "image/png", "image/gif", "image/webp"];

    /// <summary>The audio media types the Chat Completions shape can carry.</summary>
    private static readonly string[] AudioTypes =
        ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3"];

    /// <summary>
    /// Reads an image supplied as a URL, which must be a data URI.
    /// </summary>
    /// <param name="url">The value of <c>image_url.url</c>, or the Responses flat string.</param>
    /// <param name="part">The image, when it was accepted.</param>
    /// <param name="rejection">Why it was refused, when it was.</param>
    /// <returns>True when the image was accepted.</returns>
    public static bool TryReadImageUrl(
        string? url,
        [NotNullWhen(true)] out ContentPart.Image? part,
        [NotNullWhen(false)] out string? rejection)
    {
        part = null;

        if (url is not { Length: > 0 })
        {
            rejection = "an image part needs a 'url' holding a base64 data URI.";
            return false;
        }

        if (url.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
            || url.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            rejection = "remote image URLs are not fetched by this server. Download the image and "
                + "send it as a base64 data URI, for example 'data:image/png;base64,...'.";
            return false;
        }

        if (url.StartsWith("file://", StringComparison.OrdinalIgnoreCase))
        {
            rejection = "'file://' image URLs are not read by this server. Send the image as a "
                + "base64 data URI, for example 'data:image/png;base64,...'.";
            return false;
        }

        if (!TryReadDataUri(url, ImageTypes, "image", out var mediaType, out var bytes, out rejection))
        {
            return false;
        }

        part = new ContentPart.Image(bytes, mediaType);
        rejection = null;
        return true;
    }

    /// <summary>
    /// Reads an image supplied as separate media type and base64 payload.
    /// </summary>
    /// <param name="mediaType">The declared media type.</param>
    /// <param name="data">The base64 payload.</param>
    /// <param name="part">The image, when it was accepted.</param>
    /// <param name="rejection">Why it was refused, when it was.</param>
    /// <returns>True when the image was accepted.</returns>
    /// <remarks>Anthropic's shape, which carries the two halves in separate fields.</remarks>
    public static bool TryReadImageData(
        string? mediaType,
        string? data,
        [NotNullWhen(true)] out ContentPart.Image? part,
        [NotNullWhen(false)] out string? rejection)
    {
        part = null;

        if (!TryAcceptType(mediaType.AsSpan(), ImageTypes, "image", out var accepted, out rejection))
        {
            return false;
        }

        if (!TryDecode(data.AsSpan(), out var bytes, out rejection))
        {
            return false;
        }

        part = new ContentPart.Image(bytes, accepted);
        rejection = null;
        return true;
    }

    /// <summary>
    /// Reads audio supplied as a base64 payload and a container name.
    /// </summary>
    /// <param name="format">The <c>format</c> field, naming the container.</param>
    /// <param name="data">The base64 payload, or a data URI.</param>
    /// <param name="part">The audio, when it was accepted.</param>
    /// <param name="rejection">Why it was refused, when it was.</param>
    /// <returns>True when the audio was accepted.</returns>
    /// <remarks>
    /// The Chat Completions shape carries a container token rather than a media type, so it is
    /// mapped rather than validated against the media-type list. A data URI is accepted too,
    /// because clients that build one for images reuse the same helper for audio.
    /// </remarks>
    public static bool TryReadInputAudio(
        string? format,
        string? data,
        [NotNullWhen(true)] out ContentPart.Audio? part,
        [NotNullWhen(false)] out string? rejection)
    {
        part = null;

        if (data is { Length: > 0 } && data.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            if (!TryReadDataUri(data, AudioTypes, "audio", out var uriType, out var uriBytes, out rejection))
            {
                return false;
            }

            part = new ContentPart.Audio(uriBytes, uriType);
            rejection = null;
            return true;
        }

        var mediaType = format?.ToLowerInvariant() switch
        {
            "wav" or null or "" => "audio/wav",
            "mp3" or "mpeg" => "audio/mpeg",
            _ => null,
        };

        if (mediaType is null)
        {
            rejection = $"'{format}' is not an audio format this server accepts. Accepted: wav, mp3.";
            return false;
        }

        if (!TryDecode(data.AsSpan(), out var bytes, out rejection))
        {
            return false;
        }

        part = new ContentPart.Audio(bytes, mediaType);
        rejection = null;
        return true;
    }

    private static bool TryReadDataUri(
        string url,
        string[] accepted,
        string kind,
        out string mediaType,
        out ReadOnlyMemory<byte> bytes,
        [NotNullWhen(false)] out string? rejection)
    {
        mediaType = string.Empty;
        bytes = default;

        if (!url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            rejection = $"an {kind} must be a base64 data URI, for example "
                + $"'data:{accepted[0]};base64,...'.";
            return false;
        }

        // Split on the first comma. Everything before it is the media type and the encoding, and
        // the base64 alphabet contains no comma, so a later one belongs to the payload of a
        // malformed URI rather than to the header.
        var comma = url.IndexOf(',', StringComparison.Ordinal);
        if (comma < 0)
        {
            rejection = $"an {kind} data URI needs a ',' separating its media type from its data.";
            return false;
        }

        var header = url.AsSpan(5, comma - 5);
        if (!header.EndsWith(";base64".AsSpan(), StringComparison.OrdinalIgnoreCase))
        {
            rejection = $"an {kind} data URI must be base64 encoded, as "
                + $"'data:{accepted[0]};base64,...'.";
            return false;
        }

        if (!TryAcceptType(header[..^7], accepted, kind, out mediaType, out rejection))
        {
            return false;
        }

        return TryDecode(url.AsSpan(comma + 1), out bytes, out rejection);
    }

    private static bool TryAcceptType(
        ReadOnlySpan<char> declared,
        string[] accepted,
        string kind,
        out string mediaType,
        [NotNullWhen(false)] out string? rejection)
    {
        // Parameters after the media type are legal in a data URI and carry nothing this needs.
        var semicolon = declared.IndexOf(';');
        var value = (semicolon >= 0 ? declared[..semicolon] : declared).Trim();

        foreach (var type in accepted)
        {
            if (value.Equals(type.AsSpan(), StringComparison.OrdinalIgnoreCase))
            {
                mediaType = type;
                rejection = null;
                return true;
            }
        }

        mediaType = string.Empty;
        rejection = value.Length == 0
            ? $"an {kind} part needs a media type, for example '{accepted[0]}'."
            : $"'{value.ToString().ToLowerInvariant()}' is not an {kind} type this server accepts. Accepted: "
                + $"{string.Join(", ", accepted)}.";
        return false;
    }

    private static bool TryDecode(
        ReadOnlySpan<char> data,
        out ReadOnlyMemory<byte> bytes,
        [NotNullWhen(false)] out string? rejection)
    {
        bytes = default;

        // Whitespace is legal in base64 as transmitted and illegal to the strict decoder, and a
        // client that line-wrapped its payload is not sending anything wrong.
        var cleaned = data.Trim();
        if (cleaned.Length == 0)
        {
            rejection = "the attached media carried no data.";
            return false;
        }

        var maxBytes = (int)(((long)cleaned.Length + 3) / 4 * 3);
        var buffer = new byte[maxBytes];
        if (!Convert.TryFromBase64Chars(cleaned, buffer, out var written))
        {
            rejection = "the attached media is not valid base64.";
            return false;
        }

        bytes = buffer.AsMemory(0, written);
        rejection = null;
        return true;
    }
}
