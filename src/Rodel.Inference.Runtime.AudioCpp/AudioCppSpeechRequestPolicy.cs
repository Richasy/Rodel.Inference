// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Runtime.AudioCpp;

internal static class AudioCppSpeechRequestPolicy
{
    private static readonly string[] IndexTtsLanguages = ["zh", "en", "ja", "es", "ar"];

    public static string? ValidateCommon(SpeechSynthesisOptions? options)
    {
        if (options is null)
        {
            return null;
        }

        if (options.Seed is > uint.MaxValue)
        {
            return $"seed must be between 0 and {uint.MaxValue}.";
        }

        if (options.Temperature is { } temperature
            && (!float.IsFinite(temperature) || temperature <= 0))
        {
            return "temperature must be finite and positive.";
        }

        if (options.TopP is { } topP && (!float.IsFinite(topP) || topP is < 0 or > 1))
        {
            return "top_p must be finite and between 0 and 1.";
        }

        if (options.TopK is < 0)
        {
            return "top_k must be non-negative.";
        }

        if (options.MaxTokens is <= 0)
        {
            return "max_tokens must be positive.";
        }

        return options.RepetitionPenalty is { } repetitionPenalty
            && (!float.IsFinite(repetitionPenalty) || repetitionPenalty <= 0)
                ? "repetition_penalty must be finite and positive."
                : null;
    }

    public static string? ValidateForModel(SpeechSynthesisRequest request, ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(artifacts);
        if (ValidateCommon(request.Options) is { } rejection)
        {
            return rejection;
        }

        var descriptor = AudioCppModelInspector.Read(artifacts);
        return ValidateForDescriptor(request, descriptor);
    }

    internal static string? ValidateForDescriptor(
        SpeechSynthesisRequest request,
        AudioCppModelDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(descriptor);

        if (descriptor.MaxTokens > 0
            && request.Options?.MaxTokens is { } requested
            && requested > descriptor.MaxTokens)
        {
            return $"max_tokens cannot exceed this model's limit of {descriptor.MaxTokens}.";
        }

        if (request.VoiceReference is { } reference)
        {
            if (!IsWaveMediaType(reference.MediaType))
            {
                return $"Speech voice references require audio/wav, not '{reference.MediaType}'.";
            }

            if (!AudioCppWaveValidator.TryValidate(reference.Audio.Span, out var waveError))
            {
                return $"Speech voice reference data is not a valid WAV file: {waveError}";
            }
        }

        if (descriptor.Family is "cosyvoice3")
        {
            if (HasText(request.Voice))
            {
                return "CosyVoice3 does not use a packaged voice id; pass a voice reference WAV.";
            }

            if (HasText(request.Language))
            {
                return "CosyVoice3 infers language from text and does not accept --language.";
            }

            if (request.VoiceReference is null)
            {
                return "CosyVoice3 requires a voice reference WAV.";
            }

            if (HasText(request.Instructions) && HasText(request.VoiceReference.Transcript))
            {
                return "CosyVoice3 cannot combine instructions with a reference transcript in the same request.";
            }

            if (request.Options is { Temperature: not null }
                or { TopP: not null }
                or { RepetitionPenalty: not null })
            {
                return "CosyVoice3 supports seed, top_k, and max_tokens (not temperature, top_p, or repetition_penalty).";
            }

            if (request.Options?.TopK is <= 0)
            {
                return "CosyVoice3 top_k must be positive.";
            }

            if (request.Options?.MaxTokens is < 2)
            {
                return "CosyVoice3 max_tokens must be at least 2 (upstream min_tokens scales with text length).";
            }

            return null;
        }

        if (descriptor.Family is "voxcpm2")
        {
            if (HasText(request.Voice))
            {
                return "VoxCPM2 does not use a packaged voice id; use instructions for voice design or a voice reference for cloning.";
            }

            if (HasText(request.Language))
            {
                return "VoxCPM2 detects language automatically and does not accept --language.";
            }

            if (request.Options is { Temperature: not null }
                or { TopP: not null }
                or { TopK: not null }
                or { RepetitionPenalty: not null })
            {
                return "VoxCPM2 supports seed and max_tokens (not temperature, top_p, top_k, or repetition_penalty).";
            }

            if (request.Options?.MaxTokens is < 2)
            {
                return "VoxCPM2 max_tokens must be at least 2 (upstream min_tokens defaults to 2).";
            }

            return null;
        }

        if (descriptor.Family is "index_tts2")
        {
            if (!string.IsNullOrWhiteSpace(request.Voice))
            {
                return "IndexTTS 2.5 does not use a packaged voice id.";
            }

            if (request.VoiceReference is null)
            {
                return "IndexTTS 2.5 requires a voice reference.";
            }

            if (!string.IsNullOrWhiteSpace(request.VoiceReference.Transcript))
            {
                return "IndexTTS 2.5 does not consume a reference transcript.";
            }

            if (request.Language is not { Length: > 0 } language
                || !IndexTtsLanguages.Contains(language, StringComparer.OrdinalIgnoreCase))
            {
                return "IndexTTS 2.5 requires --language zh, en, ja, es, or ar.";
            }

            if (request.Text.EnumerateRunes().Any(Rune.IsNumber))
            {
                return "IndexTTS 2.5 text contains numeric notation that audio.cpp cannot "
                    + "normalize reliably; spell it out before synthesis.";
            }

            if (request.Options?.TopP is <= 0)
            {
                return "IndexTTS 2.5 top_p must be greater than 0.";
            }

            if (request.Options?.TopK is <= 0)
            {
                return "IndexTTS 2.5 top_k must be positive.";
            }
        }

        return descriptor.Variant switch
        {
            "base" when request.VoiceReference is null =>
                "Qwen3-TTS Base requires a voice reference.",
            "custom_voice" when string.IsNullOrWhiteSpace(request.Voice) =>
                "Qwen3-TTS CustomVoice requires a voice id.",
            "voice_design" when string.IsNullOrWhiteSpace(request.Instructions) =>
                "Qwen3-TTS VoiceDesign requires instructions.",
            _ => null,
        };
    }

    internal static bool HasText(string? value) => !string.IsNullOrWhiteSpace(value);

    internal static bool IsWaveMediaType(string mediaType) =>
        string.Equals(mediaType, "audio/wav", StringComparison.OrdinalIgnoreCase)
        || string.Equals(mediaType, "audio/x-wav", StringComparison.OrdinalIgnoreCase);
}
