using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal sealed record AudioCppModelDescriptor(
    string Family,
    string Task,
    string Variant,
    ModelInfo Info);

internal static class AudioCppModelInspector
{
    internal static AudioCppModelDescriptor Read(ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(artifacts);

        if (artifacts.Format is not ModelArtifactFormat.AudioCppDirectory
            || !artifacts.IsDirectory
            || !Directory.Exists(artifacts.ModelPath))
        {
            throw new InvalidOperationException(
                "The audio.cpp backend requires an audio.cpp model directory.");
        }

        var family = artifacts.RuntimeFamily
            ?? throw new InvalidOperationException("The audio.cpp model has no runtime family.");
        if (!string.Equals(family, "qwen3_tts", StringComparison.Ordinal))
        {
            throw new NotSupportedException($"The audio.cpp backend does not yet map family '{family}'.");
        }

        var configPath = Path.Combine(artifacts.ModelPath, "config.json");
        if (!File.Exists(configPath))
        {
            throw new InvalidOperationException($"audio.cpp model directory has no config.json: '{artifacts.ModelPath}'.");
        }

        string variant;
        try
        {
            using var config = JsonDocument.Parse(File.ReadAllBytes(configPath));
            var root = config.RootElement;
            if (!root.TryGetProperty("model_type", out var modelType)
                || !string.Equals(modelType.GetString(), "qwen3_tts", StringComparison.Ordinal))
            {
                throw new InvalidOperationException("config.json does not declare model_type 'qwen3_tts'.");
            }

            variant = root.TryGetProperty("tts_model_type", out var modelVariant)
                ? modelVariant.GetString() ?? string.Empty
                : string.Empty;
        }
        catch (JsonException failure)
        {
            throw new InvalidOperationException($"Invalid audio.cpp config.json: {failure.Message}", failure);
        }

        var task = variant switch
        {
            "base" or "custom_voice" => "tts",
            "voice_design" => "vdes",
            _ => throw new NotSupportedException($"Qwen3-TTS variant '{variant}' is not supported."),
        };

        var size = MeasureDirectory(artifacts.ModelPath);
        var info = new ModelInfo(
            Architecture: $"qwen3_tts/{variant}",
            Quantization: null,
            ParameterCount: null,
            TrainedContextLength: 0,
            Capabilities: ModelCapabilities.SpeechSynthesis,
            FileSizeBytes: size,
            BlockCount: 0,
            EmbeddingLength: 0,
            KvElementsPerToken: 0,
            SwaKvElementsPerToken: 0,
            SlidingWindow: 0,
            KeyLength: 0,
            ValueLength: 0,
            HeadCountKv: 0,
            AttentionLayerCount: 0,
            SlidingLayerCount: 0,
            RecurrentStateBytes: 0);

        return new AudioCppModelDescriptor(family, task, variant, info);
    }

    private static ulong MeasureDirectory(string directory)
    {
        ulong total = 0;
        foreach (var path in Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories))
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            total = checked(total + (ulong)file.Length);
        }

        return total;
    }
}
