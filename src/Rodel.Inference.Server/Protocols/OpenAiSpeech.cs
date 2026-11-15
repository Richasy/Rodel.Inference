// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Http;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Server;

internal sealed class OpenAiSpeechRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("input")]
    public string? Input { get; set; }

    [JsonPropertyName("voice")]
    public string? Voice { get; set; }

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("instructions")]
    public string? Instructions { get; set; }

    [JsonPropertyName("response_format")]
    public string? ResponseFormat { get; set; }

    [JsonPropertyName("speed")]
    public float? Speed { get; set; }

    [JsonPropertyName("seed")]
    public ulong? Seed { get; set; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; set; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; set; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; set; }

    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; set; }

    [JsonPropertyName("repetition_penalty")]
    public float? RepetitionPenalty { get; set; }

    [JsonPropertyName("voice_reference")]
    public OpenAiSpeechVoiceReferenceDto? VoiceReference { get; set; }
}

internal sealed class OpenAiSpeechVoiceReferenceDto
{
    [JsonPropertyName("data")]
    public string? Data { get; set; }

    [JsonPropertyName("media_type")]
    public string? MediaType { get; set; }

    [JsonPropertyName("transcript")]
    public string? Transcript { get; set; }
}

[JsonSerializable(typeof(OpenAiSpeechRequestDto))]
internal sealed partial class OpenAiSpeechJsonContext : JsonSerializerContext;

internal static partial class ControlPlane
{
    private static async Task SpeechAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        OpenAiSpeechRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, OpenAiSpeechJsonContext.Default.OpenAiSpeechRequestDto, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body?.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (Request, Rejection) = ReadSpeechRequest(body);
        if (Request is not { } request)
        {
            await WriteErrorAsync(
                    http,
                    InferenceErrorKind.InvalidRequest,
                    Rejection ?? "Invalid speech request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;
        if (await ResolveTargetAsync(
                http,
                context,
                modelName,
                WorkerPurpose.Synthesize,
                WriteErrorAsync,
                cancellationToken).ConfigureAwait(false) is not { } target)
        {
            return;
        }

        var model = target.Model;
        if (model.Artifacts.Format is not ModelArtifactFormat.AudioCppDirectory)
        {
            await WriteErrorAsync(
                    http,
                    InferenceErrorKind.InvalidRequest,
                    $"'{modelName}' does not declare speech synthesis support.")
                .ConfigureAwait(false);
            return;
        }

        string? optionRejection;
        try
        {
            optionRejection = AudioCppSpeechRequestPolicy.ValidateForModel(request, model.Artifacts);
        }
        catch (Exception failure) when (failure is InvalidDataException
            or IOException
            or UnauthorizedAccessException)
        {
            await WriteErrorAsync(http, InferenceErrorKind.ModelLoadFailed, failure.Message).ConfigureAwait(false);
            return;
        }

        if (optionRejection is not null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, optionRejection).ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(
                    model.Id,
                    model.Artifacts,
                    target.GetLoadOptions(WorkerPurpose.Synthesize),
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            SpeechSynthesisResult result;
            try
            {
                result = await lease.Worker.SynthesizeAsync(request, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is ArgumentException or NotSupportedException)
            {
                await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
                return;
            }
            catch (Exception failure) when (failure is IOException or HttpRequestException)
            {
                await WriteErrorAsync(http, InferenceErrorKind.WorkerCrashed, failure.Message).ConfigureAwait(false);
                return;
            }
            catch (InvalidOperationException failure)
            {
                await WriteErrorAsync(http, InferenceErrorKind.Internal, failure.Message).ConfigureAwait(false);
                return;
            }

            http.Response.StatusCode = StatusCodes.Status200OK;
            http.Response.ContentType = result.MediaType;
            http.Response.ContentLength = result.Audio.Length;
            AddDurationHeader(http, "X-Rodel-Audio-Duration-Ms", result.AudioDuration);
            AddDurationHeader(http, "X-Rodel-Generation-Duration-Ms", result.GenerationDuration);
            if (result.RealTimeFactor is { } rtf)
            {
                http.Response.Headers["X-Rodel-RTF"] = rtf.ToString("R", CultureInfo.InvariantCulture);
            }

            await http.Response.Body.WriteAsync(result.Audio, cancellationToken).ConfigureAwait(false);
        }
    }

    internal static (SpeechSynthesisRequest? Request, string? Rejection) ReadSpeechRequest(
        OpenAiSpeechRequestDto body)
    {
        if (string.IsNullOrWhiteSpace(body.Input))
        {
            return (null, "'input' is required.");
        }

        if (body.ResponseFormat is { Length: > 0 } format
            && !string.Equals(format, "wav", StringComparison.OrdinalIgnoreCase))
        {
            return (null, "Only response_format 'wav' is supported.");
        }

        if (body.Speed is { } speed && speed != 1F)
        {
            return (null, "The selected backend does not support changing speech speed.");
        }

        SpeechVoiceReference? reference = null;
        if (body.VoiceReference is { } wireReference)
        {
            if (wireReference.Data is not { Length: > 0 } data
                || wireReference.MediaType is not { Length: > 0 } mediaType)
            {
                return (null, "'voice_reference.data' and 'voice_reference.media_type' are required together.");
            }

            try
            {
                reference = new SpeechVoiceReference(
                    Convert.FromBase64String(data),
                    mediaType,
                    wireReference.Transcript);
            }
            catch (FormatException)
            {
                return (null, "'voice_reference.data' is not valid base64.");
            }
        }

        var options = new SpeechSynthesisOptions
        {
            Seed = body.Seed,
            Temperature = body.Temperature,
            TopP = body.TopP,
            TopK = body.TopK,
            MaxTokens = body.MaxTokens,
            RepetitionPenalty = body.RepetitionPenalty,
        };
        if (AudioCppSpeechRequestPolicy.ValidateCommon(options) is { } optionRejection)
        {
            return (null, optionRejection);
        }

        return (
            new SpeechSynthesisRequest(body.Input)
            {
                Voice = body.Voice,
                Language = body.Language,
                Instructions = body.Instructions,
                VoiceReference = reference,
                Options = options,
            },
            null);
    }

    private static void AddDurationHeader(HttpContext http, string name, TimeSpan? value)
    {
        if (value is { } duration)
        {
            http.Response.Headers[name] = duration.TotalMilliseconds.ToString("R", CultureInfo.InvariantCulture);
        }
    }
}
