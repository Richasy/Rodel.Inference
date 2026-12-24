// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference;

/// <summary>
/// Encodes speech synthesis requests and reads WAV responses and timing headers from the daemon.
/// </summary>
internal static class SpeechWireCodec
{
    public static WireSpeechRequest ToWire(string model, SpeechSynthesisRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var options = request.Options;
        return new WireSpeechRequest
        {
            Model = model,
            Input = request.Text,
            Voice = request.Voice,
            Language = request.Language,
            Instructions = request.Instructions,
            Seed = options?.Seed,
            Temperature = options?.Temperature,
            TopP = options?.TopP,
            TopK = options?.TopK,
            MaxTokens = options?.MaxTokens,
            RepetitionPenalty = options?.RepetitionPenalty,
            VoiceReference = request.VoiceReference is { } reference
                ? new WireSpeechVoiceReference
                {
                    Data = Convert.ToBase64String(reference.Audio.Span),
                    MediaType = reference.MediaType,
                    Transcript = reference.Transcript,
                }
                : null,
        };
    }

    public static async ValueTask<SpeechSynthesisResult> ReadResponseAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(response);

        var mediaType = response.Content.Headers.ContentType?.MediaType;
        if (!string.Equals(mediaType, "audio/wav", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"The daemon returned content type '{mediaType ?? "(missing)"}' instead of audio/wav.");
        }

        var audio = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        return new SpeechSynthesisResult(
            audio,
            "audio/wav",
            ReadDuration(response, "X-Rodel-Audio-Duration-Ms"),
            ReadDuration(response, "X-Rodel-Generation-Duration-Ms"));
    }

    private static TimeSpan? ReadDuration(HttpResponseMessage response, string name)
    {
        if (!response.Headers.TryGetValues(name, out var values)
            || !double.TryParse(values.FirstOrDefault(), NumberStyles.Float, CultureInfo.InvariantCulture, out var value)
            || !double.IsFinite(value)
            || value < 0
            || value > TimeSpan.MaxValue.TotalMilliseconds)
        {
            return null;
        }

        return TimeSpan.FromMilliseconds(value);
    }
}
