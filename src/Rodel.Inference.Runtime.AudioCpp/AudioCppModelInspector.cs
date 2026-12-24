// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal sealed record AudioCppModelDescriptor(
    string Family,
    string Task,
    string Variant,
    string LoadPath,
    int MaxTokens,
    ModelInfo Info);

internal sealed record AudioCppIndexPackage(
    string Variant,
    string ModelFile,
    long ModelSizeBytes,
    int MaxTokens);

internal static class AudioCppModelInspector
{
    private const long MaximumConfigBytes = 1024 * 1024;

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

        return family switch
        {
            "qwen3_tts" => ReadQwen(artifacts),
            "index_tts2" => ReadIndexTts(artifacts),
            "cosyvoice3" => ReadStandaloneGguf(artifacts, "cosyvoice3", "0.5b", maxTokens: 4096),
            "voxcpm2" => ReadStandaloneGguf(artifacts, "voxcpm2", "2b", maxTokens: 8192),
            _ => throw new NotSupportedException(
                $"The audio.cpp backend does not yet map family '{family}'."),
        };
    }

    private static AudioCppModelDescriptor ReadStandaloneGguf(
        ModelArtifacts artifacts,
        string expectedFamily,
        string variant,
        int maxTokens)
    {
        var ggufs = Directory
            .EnumerateFiles(artifacts.ModelPath, "*.gguf", SearchOption.AllDirectories)
            .OrderBy(path => path, StringComparer.Ordinal)
            .ToList();
        if (ggufs.Count != 1)
        {
            throw new InvalidDataException(
                $"The audio.cpp '{expectedFamily}' directory must contain exactly one GGUF file (found {ggufs.Count}).");
        }

        var loadPath = ResolveInside(artifacts.ModelPath, Path.GetRelativePath(artifacts.ModelPath, ggufs[0]));
        if (!AudioCppGgufHeader.TryReadFile(loadPath, out var header) || header is null)
        {
            throw new InvalidDataException(
                $"'{Path.GetFileName(loadPath)}' does not carry a valid audio.cpp GGUF header.");
        }

        if (!string.Equals(header.Family, expectedFamily, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"'{Path.GetFileName(loadPath)}' declares audio.cpp family '{header.Family}', expected '{expectedFamily}'.");
        }

        return Descriptor(
            expectedFamily,
            "tts",
            variant,
            loadPath,
            maxTokens,
            MeasureDirectory(artifacts.ModelPath));
    }

    private static AudioCppModelDescriptor ReadQwen(ModelArtifacts artifacts)
    {
        var configPath = Path.Combine(artifacts.ModelPath, "config.json");
        if (!File.Exists(configPath))
        {
            throw new InvalidOperationException($"audio.cpp model directory has no config.json: '{artifacts.ModelPath}'.");
        }

        string variant;
        try
        {
            using var file = OpenBounded(configPath);
            using var config = JsonDocument.Parse(file);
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

        return Descriptor(
            "qwen3_tts",
            task,
            variant,
            artifacts.ModelPath,
            ReadQwenMaxTokens(artifacts.ModelPath),
            MeasureDirectory(artifacts.ModelPath));
    }

    private static AudioCppModelDescriptor ReadIndexTts(ModelArtifacts artifacts)
    {
        var package = ReadIndexPackage(artifacts.ModelPath);

        var loadPath = ResolveInside(artifacts.ModelPath, package.ModelFile);
        if (!File.Exists(loadPath))
        {
            throw new FileNotFoundException(
                $"The IndexTTS package is missing '{package.ModelFile}'.",
                loadPath);
        }

        if (new FileInfo(loadPath).Length != package.ModelSizeBytes)
        {
            throw new InvalidDataException(
                $"The IndexTTS package model size does not match {AudioCppPackageFileName}.");
        }

        foreach (var required in new[] { "LICENSE", "NOTICE", AudioCppPackageFileName })
        {
            var path = Path.Combine(artifacts.ModelPath, required);
            if (!File.Exists(path))
            {
                throw new InvalidDataException(
                    $"The IndexTTS package is missing required provenance file '{required}'.");
            }
        }

        return Descriptor(
            "index_tts2",
            "tts",
            package.Variant,
            loadPath,
            package.MaxTokens,
            MeasureDirectory(artifacts.ModelPath));
    }

    private static AudioCppIndexPackage ReadIndexPackage(string directory)
    {
        var path = Path.Combine(directory, AudioCppPackageFileName);
        try
        {
            using var file = OpenBounded(path);
            using var document = JsonDocument.Parse(file);
            var root = document.RootElement;
            if (root.ValueKind is not JsonValueKind.Object
                || !root.TryGetProperty("schemaVersion", out var schema)
                || !schema.TryGetInt32(out var schemaVersion)
                || schemaVersion != 1
                || RequiredString(root, "family") is not "index_tts2"
                || RequiredString(root, "variant") is not "2.5"
                || RequiredString(root, "precision") is not "orig")
            {
                throw new InvalidDataException(
                    $"{AudioCppPackageFileName} does not declare a supported IndexTTS package.");
            }

            var modelFile = RequiredString(root, "modelFile").Replace('\\', '/');
            var resolved = ResolveInside(directory, modelFile);
            if (!root.TryGetProperty("modelSizeBytes", out var size)
                || !size.TryGetInt64(out var modelSize)
                || modelSize <= 0
                || !root.TryGetProperty("maxTokens", out var tokens)
                || !tokens.TryGetInt32(out var maxTokens)
                || maxTokens <= 0)
            {
                throw new InvalidDataException(
                    $"{AudioCppPackageFileName} has invalid modelSizeBytes or maxTokens.");
            }

            _ = resolved;
            return new AudioCppIndexPackage("2.5", modelFile, modelSize, maxTokens);
        }
        catch (Exception failure) when (failure is JsonException or InvalidOperationException)
        {
            throw new InvalidDataException(
                $"Invalid {AudioCppPackageFileName}: {failure.Message}",
                failure);
        }
    }

    private static string RequiredString(JsonElement element, string property)
    {
        if (!element.TryGetProperty(property, out var value)
            || value.ValueKind is not JsonValueKind.String
            || value.GetString() is not { Length: > 0 } text)
        {
            throw new InvalidDataException(
                $"{AudioCppPackageFileName} {property} must be a non-empty string.");
        }

        return text;
    }

    private static AudioCppModelDescriptor Descriptor(
        string family,
        string task,
        string variant,
        string loadPath,
        int maxTokens,
        ulong size)
    {
        var info = new ModelInfo(
            Architecture: $"{family}/{variant}",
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

        return new AudioCppModelDescriptor(family, task, variant, loadPath, maxTokens, info);
    }

    private static int ReadQwenMaxTokens(string directory)
    {
        var path = Path.Combine(directory, "generation_config.json");
        try
        {
            using var file = OpenBounded(path);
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
            throw new InvalidDataException(
                $"Invalid speech generation config '{path}': {failure.Message}",
                failure);
        }
    }

    private static FileStream OpenBounded(string path)
    {
        var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (file.Length <= MaximumConfigBytes)
        {
            return file;
        }

        file.Dispose();
        throw new InvalidDataException(
            $"Speech model config '{path}' is larger than {MaximumConfigBytes} bytes.");
    }

    private static string ResolveInside(string directory, string relative)
    {
        var root = Path.GetFullPath(directory);
        var path = Path.GetFullPath(Path.Combine(root, relative));
        var prefix = root.EndsWith(Path.DirectorySeparatorChar)
            ? root
            : root + Path.DirectorySeparatorChar;
        if (!path.StartsWith(
            prefix,
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"The audio.cpp model path '{relative}' escapes its package directory.");
        }

        return path;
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

    private const string AudioCppPackageFileName = "rin-audio-model.json";
}
