// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using System.Runtime.CompilerServices;

namespace Rodel.Inference;

// Microsoft.Extensions.AI marks its TTS surface as evaluation. This adapter deliberately opts in;
// the canonical Rodel contracts below it remain independent of that evolving facade.
#pragma warning disable MEAI001

/// <summary>A text-to-speech client backed by one local model.</summary>
internal sealed class InferenceTextToSpeechClient : ITextToSpeechClient
{
    private readonly IInferenceSession _session;
    private readonly string _model;
    private readonly TextToSpeechClientMetadata _metadata;

    internal InferenceTextToSpeechClient(IInferenceSession session, string model)
    {
        _session = session;
        _model = model;
        _metadata = new TextToSpeechClientMetadata("rodel.inference", session.Endpoint, model);
    }

    /// <inheritdoc />
    public async Task<TextToSpeechResponse> GetAudioAsync(
        string text,
        TextToSpeechOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var model = options?.ModelId is { Length: > 0 } named ? named : _model;
        var result = await _session
            .SynthesizeAsync(model, ToRequest(text, options), cancellationToken)
            .ConfigureAwait(false);

        var response = new TextToSpeechResponse(
            [new DataContent(result.Audio, result.MediaType)])
        {
            ModelId = model,
        };

        var additional = new AdditionalPropertiesDictionary();
        if (result.AudioDuration is { } audioDuration)
        {
            additional["audio_duration_ms"] = audioDuration.TotalMilliseconds;
        }

        if (result.GenerationDuration is { } generationDuration)
        {
            additional["generation_duration_ms"] = generationDuration.TotalMilliseconds;
        }

        if (result.RealTimeFactor is { } rtf)
        {
            additional["real_time_factor"] = rtf;
        }

        response.AdditionalProperties = additional;
        return response;
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<TextToSpeechResponseUpdate> GetStreamingAudioAsync(
        string text,
        TextToSpeechOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        // Qwen3-TTS is offline-only in the pinned audio.cpp release. Returning the standard update
        // sequence after the complete WAV exists preserves the interface without claiming that
        // audio arrived incrementally.
        var response = await GetAudioAsync(text, options, cancellationToken).ConfigureAwait(false);
        foreach (var update in response.ToTextToSpeechResponseUpdates())
        {
            yield return update;
        }
    }

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        if (serviceType == typeof(TextToSpeechClientMetadata))
        {
            return _metadata;
        }

        return serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // The engine owns the shared session and its worker processes.
    }

    private static SpeechSynthesisRequest ToRequest(string text, TextToSpeechOptions? options)
    {
        if (options?.AudioFormat is { Length: > 0 } format
            && format is not ("wav" or "audio/wav"))
        {
            throw new NotSupportedException($"Only WAV output is supported, not '{format}'.");
        }

        if (options?.Speed is { } speed && speed != 1F)
        {
            throw new NotSupportedException("The selected backend does not support changing speech speed.");
        }

        if (options?.Pitch is { } pitch && pitch != 0F)
        {
            throw new NotSupportedException("The selected backend does not support changing speech pitch.");
        }

        if (options?.Volume is { } volume && volume != 1F)
        {
            throw new NotSupportedException("The selected backend does not support changing speech volume.");
        }

        var additional = options?.AdditionalProperties;
        var reference = ReadReference<DataContent>(additional, "voice_reference");

        return new SpeechSynthesisRequest(text)
        {
            Voice = options?.VoiceId,
            Language = options?.Language,
            Instructions = ReadReference<string>(additional, "instructions"),
            VoiceReference = reference is null
                ? null
                : new SpeechVoiceReference(
                    reference.Data,
                    reference.MediaType,
                    ReadReference<string>(additional, "reference_text")),
            Options = new SpeechSynthesisOptions
            {
                Seed = ReadValue<ulong>(additional, "seed"),
                Temperature = ReadValue<float>(additional, "temperature"),
                TopP = ReadValue<float>(additional, "top_p"),
                TopK = ReadValue<int>(additional, "top_k"),
                MaxTokens = ReadValue<int>(additional, "max_tokens"),
                RepetitionPenalty = ReadValue<float>(additional, "repetition_penalty"),
            },
        };
    }

    private static T? ReadReference<T>(AdditionalPropertiesDictionary? properties, string key)
        where T : class
    {
        if (properties is null || !properties.TryGetValue(key, out var value))
        {
            return default;
        }

        return value is T typed
            ? typed
            : throw new ArgumentException($"Text-to-speech option '{key}' must be {typeof(T).Name}.");
    }

    private static T? ReadValue<T>(AdditionalPropertiesDictionary? properties, string key)
        where T : struct
    {
        if (properties is null || !properties.TryGetValue(key, out var value))
        {
            return null;
        }

        return value is T typed
            ? typed
            : throw new ArgumentException($"Text-to-speech option '{key}' must be {typeof(T).Name}.");
    }
}

#pragma warning restore MEAI001
