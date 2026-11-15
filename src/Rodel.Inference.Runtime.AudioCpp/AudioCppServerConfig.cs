// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.AudioCpp;

internal sealed class AudioCppServerConfig
{
    public string Host { get; set; } = "127.0.0.1";

    public int Port { get; set; }

    public string Backend { get; set; } = "cpu";

    public int Device { get; set; }

    public int Threads { get; set; } = 1;

    public bool LazyLoad { get; set; }

    public bool LogRequestBody { get; set; }

    public int BusyTimeoutMs { get; set; } = 300_000;

    public List<AudioCppServerModelConfig> Models { get; set; } = [];
}

internal sealed class AudioCppServerModelConfig
{
    public string Id { get; set; } = "model";

    public string Family { get; set; } = string.Empty;

    public string Path { get; set; } = string.Empty;

    public string Task { get; set; } = "tts";

    public string Mode { get; set; } = "offline";
}

internal sealed class AudioCppHealthDto
{
    public string? Status { get; set; }

    public string? Backend { get; set; }

    public int Models { get; set; }
}

internal sealed class AudioCppModelsDto
{
    public List<AudioCppModelDto>? Data { get; set; }
}

internal sealed class AudioCppModelDto
{
    public string? Id { get; set; }
}

internal sealed class AudioCppSpeechRequestDto
{
    public string Model { get; set; } = "model";

    public string Input { get; set; } = string.Empty;

    public string? Language { get; set; }

    public string? Voice { get; set; }

    public string? VoiceRef { get; set; }

    public string? ReferenceText { get; set; }

    public string? Instructions { get; set; }

    public string ResponseFormat { get; set; } = "wav";

    public string? Seed { get; set; }

    public float? Temperature { get; set; }

    public float? TopP { get; set; }

    public int? TopK { get; set; }

    public int? MaxTokens { get; set; }

    public float? RepetitionPenalty { get; set; }

    public Dictionary<string, string>? Options { get; set; }
}

internal sealed class AudioCppErrorEnvelopeDto
{
    public AudioCppErrorDto? Error { get; set; }
}

internal sealed class AudioCppErrorDto
{
    public string? Message { get; set; }

    public string? Type { get; set; }
}

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(AudioCppServerConfig))]
[JsonSerializable(typeof(AudioCppHealthDto))]
[JsonSerializable(typeof(AudioCppModelsDto))]
[JsonSerializable(typeof(AudioCppSpeechRequestDto))]
[JsonSerializable(typeof(AudioCppErrorEnvelopeDto))]
internal sealed partial class AudioCppJsonContext : JsonSerializerContext;
