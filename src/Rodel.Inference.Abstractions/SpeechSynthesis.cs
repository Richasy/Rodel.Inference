// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>Audio that defines the voice a speech model should reproduce.</summary>
/// <param name="Audio">Encoded audio bytes.</param>
/// <param name="MediaType">IANA media type, for example <c>audio/wav</c>.</param>
/// <param name="Transcript">Transcript of the reference audio, when known.</param>
public sealed record SpeechVoiceReference(
    ReadOnlyMemory<byte> Audio,
    string MediaType,
    string? Transcript = null);

/// <summary>Per-request controls for speech generation.</summary>
public sealed record SpeechSynthesisOptions
{
    /// <summary>Seed for reproducible sampling.</summary>
    public ulong? Seed { get; init; }

    /// <summary>Softmax temperature.</summary>
    public float? Temperature { get; init; }

    /// <summary>Nucleus sampling threshold.</summary>
    public float? TopP { get; init; }

    /// <summary>Top-k sampling cutoff.</summary>
    public int? TopK { get; init; }

    /// <summary>Maximum speech tokens to generate.</summary>
    public int? MaxTokens { get; init; }

    /// <summary>Penalty applied to already-generated speech tokens.</summary>
    public float? RepetitionPenalty { get; init; }
}

/// <summary>One text-to-speech request, independent of the wire protocol it arrived on.</summary>
/// <param name="Text">Text to synthesize.</param>
public sealed record SpeechSynthesisRequest(string Text)
{
    /// <summary>Language hint understood by the model, for example <c>en</c> or <c>zh</c>.</summary>
    public string? Language { get; init; }

    /// <summary>Packaged voice or speaker identifier.</summary>
    public string? Voice { get; init; }

    /// <summary>Natural-language direction for voice design or delivery style.</summary>
    public string? Instructions { get; init; }

    /// <summary>Reference audio for a voice-cloning model.</summary>
    public SpeechVoiceReference? VoiceReference { get; init; }

    /// <summary>Sampling controls.</summary>
    public SpeechSynthesisOptions? Options { get; init; }
}

/// <summary>A complete synthesized audio result.</summary>
/// <param name="Audio">Encoded audio bytes.</param>
/// <param name="MediaType">IANA media type of <paramref name="Audio"/>.</param>
/// <param name="AudioDuration">Duration of the generated audio, when reported.</param>
/// <param name="GenerationDuration">Wall time spent generating it, when reported.</param>
public sealed record SpeechSynthesisResult(
    ReadOnlyMemory<byte> Audio,
    string MediaType,
    TimeSpan? AudioDuration = null,
    TimeSpan? GenerationDuration = null)
{
    /// <summary>Wall time divided by generated audio duration, when both were reported.</summary>
    public double? RealTimeFactor =>
        AudioDuration is { Ticks: > 0 } audio && GenerationDuration is { } generation
            ? generation.TotalMilliseconds / audio.TotalMilliseconds
            : null;
}
