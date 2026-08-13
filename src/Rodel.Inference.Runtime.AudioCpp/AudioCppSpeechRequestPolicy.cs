using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal static class AudioCppSpeechRequestPolicy
{
    private const long MaximumGenerationConfigBytes = 1024 * 1024;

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

    public static string? ValidateForModel(SpeechSynthesisOptions? options, ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        if (ValidateCommon(options) is { } rejection)
        {
            return rejection;
        }

        if (options?.MaxTokens is not { } requested)
        {
            return null;
        }

        var limit = ReadMaxTokens(artifacts);
        return requested > limit
            ? $"max_tokens cannot exceed this model's limit of {limit}."
            : null;
    }

    private static int ReadMaxTokens(ModelArtifacts artifacts)
    {
        if (artifacts.Format is not ModelArtifactFormat.AudioCppDirectory || !artifacts.IsDirectory)
        {
            throw new InvalidDataException("Speech token limits require an audio.cpp model directory.");
        }

        var path = Path.Combine(artifacts.ModelPath, "generation_config.json");
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (file.Length > MaximumGenerationConfigBytes)
        {
            throw new InvalidDataException(
                $"Speech generation config '{path}' is larger than {MaximumGenerationConfigBytes} bytes.");
        }

        try
        {
            using var document = JsonDocument.Parse(file);
            if (!document.RootElement.TryGetProperty("max_new_tokens", out var value)
                || !value.TryGetInt32(out var limit)
                || limit <= 0)
            {
                throw new InvalidDataException(
                    $"Speech generation config '{path}' has no positive integer max_new_tokens.");
            }

            return limit;
        }
        catch (JsonException failure)
        {
            throw new InvalidDataException($"Invalid speech generation config '{path}': {failure.Message}", failure);
        }
    }
}
