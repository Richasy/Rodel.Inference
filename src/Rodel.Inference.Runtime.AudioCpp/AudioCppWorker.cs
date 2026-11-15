// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal sealed class AudioCppWorker : IInferenceWorker
{
    private readonly AudioCppModelDescriptor _descriptor;
    private readonly string _workerModelId;
    private readonly Process _process;
    private readonly ProcessJob? _job;
    private readonly HttpClient _http;
    private readonly string _workingDirectory;
    private readonly AudioCppLogTail _stdout;
    private readonly AudioCppLogTail _stderr;
    private readonly Task _stdoutDrain;
    private readonly Task _stderrDrain;
    private readonly ILogger _logger;
    private readonly AudioCppRequestGate _requests = new();
    private readonly Lock _state = new();
    private int _activeRequests;
    private int _terminated;
    private bool _disposed;
    private DateTimeOffset? _idleSince = DateTimeOffset.UtcNow;

    internal AudioCppWorker(
        ModelId model,
        ModelLoadOptions loadOptions,
        AudioCppModelDescriptor descriptor,
        string workerModelId,
        Process process,
        ProcessJob? job,
        HttpClient http,
        string workingDirectory,
        AudioCppLogTail stdout,
        AudioCppLogTail stderr,
        Task stdoutDrain,
        Task stderrDrain,
        ILogger logger)
    {
        Model = model;
        LoadOptions = loadOptions;
        _descriptor = descriptor;
        _workerModelId = workerModelId;
        _process = process;
        _job = job;
        _http = http;
        _workingDirectory = workingDirectory;
        _stdout = stdout;
        _stderr = stderr;
        _stdoutDrain = stdoutDrain;
        _stderrDrain = stderrDrain;
        _logger = logger;
    }

    /// <inheritdoc />
    public ModelId Model { get; }

    /// <inheritdoc />
    public ModelLoadOptions LoadOptions { get; }

    /// <inheritdoc />
    public bool IsHealthy => !_disposed
        && Volatile.Read(ref _terminated) == 0
        && !_process.HasExited;

    /// <inheritdoc />
    public IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException("audio.cpp speech workers do not serve chat generation.");

    /// <inheritdoc />
    public ValueTask<EmbeddingResult> EmbedAsync(
        EmbeddingRequest request,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromException<EmbeddingResult>(
            new NotSupportedException("audio.cpp speech workers do not serve embeddings."));

    /// <inheritdoc />
    public ValueTask<RerankResult> RerankAsync(
        RerankRequest request,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromException<RerankResult>(
            new NotSupportedException("audio.cpp speech workers do not serve reranking."));

    /// <inheritdoc />
    public async ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (LoadOptions.Purpose is not WorkerPurpose.Synthesize)
        {
            throw new InvalidOperationException(
                $"Worker for '{Model.Name}' was not loaded for speech synthesis.");
        }

        ArgumentException.ThrowIfNullOrWhiteSpace(request.Text);
        if (AudioCppSpeechRequestPolicy.ValidateCommon(request.Options) is { } commonRejection)
        {
            throw new ArgumentException(commonRejection, nameof(request));
        }

        if (AudioCppSpeechRequestPolicy.ValidateForDescriptor(request, _descriptor) is { } rejection)
        {
            throw new ArgumentException(rejection, nameof(request));
        }

        using var requestLease = await _requests.EnterAsync(cancellationToken).ConfigureAwait(false);
        if (!IsHealthy)
        {
            throw new IOException("The audio.cpp worker is no longer healthy.");
        }

        Interlocked.Increment(ref _activeRequests);
        lock (_state)
        {
            _idleSince = null;
        }

        string? referencePath = null;
        try
        {
            referencePath = await WriteReferenceAsync(request.VoiceReference, cancellationToken).ConfigureAwait(false);
            var dto = ToDto(request, referencePath, _descriptor);
            dto.Model = _workerModelId;

            using var content = CreateSpeechContent(dto);
            using var message = new HttpRequestMessage(HttpMethod.Post, "v1/audio/speech")
            {
                Content = content,
            };

            HttpResponseMessage response;
            try
            {
                response = await _http
                    .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                await TerminateAsync(cancelled: true).ConfigureAwait(false);
                throw;
            }
            catch (HttpRequestException failure)
            {
                throw WorkerConnectionFailure(failure);
            }

            using (response)
            {
                if (!response.IsSuccessStatusCode)
                {
                    throw await ReadErrorAsync(response, cancellationToken).ConfigureAwait(false);
                }

                var mediaType = response.Content.Headers.ContentType?.MediaType;
                if (!string.Equals(mediaType, "audio/wav", StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException(
                        $"audio.cpp returned content type '{mediaType ?? "(missing)"}' instead of audio/wav.");
                }

                byte[] audio;
                try
                {
                    audio = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    await TerminateAsync(cancelled: true).ConfigureAwait(false);
                    throw;
                }

                ValidateWave(audio);

                return new SpeechSynthesisResult(
                    audio,
                    "audio/wav",
                    ReadDuration(response, "X-AudioCPP-Audio-Duration-Ms"),
                    ReadDuration(response, "X-AudioCPP-Wall-Ms"));
            }
        }
        finally
        {
            if (referencePath is not null)
            {
                try
                {
                    File.Delete(referencePath);
                }
                catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
                {
                }
            }

            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                lock (_state)
                {
                    _idleSince = DateTimeOffset.UtcNow;
                }
            }
        }
    }

    /// <inheritdoc />
    public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        ulong workingSet = 0;
        if (!_process.HasExited)
        {
            try
            {
                _process.Refresh();
                workingSet = checked((ulong)_process.WorkingSet64);
            }
            catch (InvalidOperationException)
            {
            }
        }

        DateTimeOffset? idle;
        lock (_state)
        {
            idle = _idleSince;
        }

        return ValueTask.FromResult(new WorkerMetrics(
            workingSet,
            new Dictionary<string, ulong>(),
            Volatile.Read(ref _activeRequests),
            idle,
            DeviceMemoryKnown: false));
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        await TerminateAsync(cancelled: false).ConfigureAwait(false);
        await _stdoutDrain.ConfigureAwait(false);
        await _stderrDrain.ConfigureAwait(false);
        _requests.Dispose();
        _http.Dispose();
        _job?.Dispose();
        _process.Dispose();
        AudioCppProcessLauncher.TryDelete(_workingDirectory);
    }

    internal static StringContent CreateSpeechContent(AudioCppSpeechRequestDto request) =>
        new(
            JsonSerializer.Serialize(request, AudioCppJsonContext.Default.AudioCppSpeechRequestDto),
            Encoding.UTF8,
            "application/json");

    private async ValueTask<string?> WriteReferenceAsync(
        SpeechVoiceReference? reference,
        CancellationToken cancellationToken)
    {
        if (reference is null)
        {
            return null;
        }

        if (!AudioCppSpeechRequestPolicy.IsWaveMediaType(reference.MediaType))
        {
            throw new NotSupportedException(
                $"audio.cpp voice references currently require audio/wav, not '{reference.MediaType}'.");
        }

        var path = Path.Combine(_workingDirectory, "voice-" + Guid.NewGuid().ToString("N") + ".wav");
        await File.WriteAllBytesAsync(path, reference.Audio.ToArray(), cancellationToken).ConfigureAwait(false);
        return path;
    }

    internal static AudioCppSpeechRequestDto ToDto(
        SpeechSynthesisRequest request,
        string? referencePath,
        AudioCppModelDescriptor descriptor)
    {
        var options = request.Options;
        Dictionary<string, string>? workerOptions = null;
        if (descriptor.Family is "index_tts2")
        {
            workerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["language"] = request.Language!.ToLowerInvariant(),
            };

            if (request.Instructions is { Length: > 0 } emotion)
            {
                workerOptions["use_emotion_text"] = "true";
                workerOptions["emotion_text"] = emotion;
            }
        }

        return new AudioCppSpeechRequestDto
        {
            Input = request.Text,
            Language = request.Language,
            Voice = request.Voice,
            VoiceRef = referencePath,
            ReferenceText = descriptor.Family is "qwen3_tts"
                ? request.VoiceReference?.Transcript
                : null,
            Instructions = descriptor.Family is "qwen3_tts" ? request.Instructions : null,
            Seed = options?.Seed?.ToString(CultureInfo.InvariantCulture),
            Temperature = options?.Temperature,
            TopP = options?.TopP,
            TopK = options?.TopK,
            MaxTokens = options?.MaxTokens,
            RepetitionPenalty = options?.RepetitionPenalty,
            Options = workerOptions,
        };
    }

    private static async ValueTask<Exception> ReadErrorAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken)
    {
        try
        {
            var envelope = await response.Content
                .ReadFromJsonAsync(AudioCppJsonContext.Default.AudioCppErrorEnvelopeDto, cancellationToken)
                .ConfigureAwait(false);
            if (envelope?.Error?.Message is { Length: > 0 } message)
            {
                return response.StatusCode is HttpStatusCode.BadRequest
                    ? new ArgumentException(message)
                    : new InvalidOperationException(
                        $"audio.cpp returned {(int)response.StatusCode}: {message}");
            }
        }
        catch (JsonException)
        {
        }

        var fallback = $"audio.cpp returned {(int)response.StatusCode} {response.ReasonPhrase}.";
        return response.StatusCode is HttpStatusCode.BadRequest
            ? new ArgumentException(fallback)
            : new InvalidOperationException(fallback);
    }

    private IOException WorkerConnectionFailure(HttpRequestException failure)
    {
        var tail = _stderr.Snapshot();
        if (string.IsNullOrWhiteSpace(tail))
        {
            tail = _stdout.Snapshot();
        }

        return new IOException(
            string.IsNullOrWhiteSpace(tail)
                ? $"Connection to audio.cpp worker failed: {failure.Message}"
                : $"Connection to audio.cpp worker failed: {failure.Message} audio.cpp: {tail}",
            failure);
    }

    private async Task TerminateAsync(bool cancelled)
    {
        if (Interlocked.Exchange(ref _terminated, 1) != 0)
        {
            return;
        }

        if (cancelled)
        {
            AudioCppRuntimeLog.WorkerCancelled(_logger, _process.Id);
        }

        try
        {
            if (!_process.HasExited)
            {
                _process.Kill(entireProcessTree: true);
                await _process.WaitForExitAsync().ConfigureAwait(false);
            }
        }
        catch (InvalidOperationException)
        {
        }
    }

    private static void ValidateWave(byte[] audio)
    {
        if (audio.Length < 12
            || !audio.AsSpan(0, 4).SequenceEqual("RIFF"u8)
            || !audio.AsSpan(8, 4).SequenceEqual("WAVE"u8))
        {
            throw new InvalidDataException("audio.cpp returned malformed WAV audio.");
        }
    }

    private static TimeSpan? ReadDuration(HttpResponseMessage response, string name)
    {
        if (!response.Headers.TryGetValues(name, out var values)
            || !double.TryParse(values.FirstOrDefault(), NumberStyles.Float, CultureInfo.InvariantCulture, out var value)
            || !double.IsFinite(value)
            || value < 0)
        {
            return null;
        }

        return TimeSpan.FromMilliseconds(value);
    }
}

internal sealed class AudioCppRequestGate : IDisposable
{
    private readonly SemaphoreSlim _gate = new(1, 1);

    internal async ValueTask<IDisposable> EnterAsync(CancellationToken cancellationToken)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        return new Releaser(_gate);
    }

    public void Dispose() => _gate.Dispose();

    private sealed class Releaser(SemaphoreSlim gate) : IDisposable
    {
        private SemaphoreSlim? _gate = gate;

        public void Dispose() => Interlocked.Exchange(ref _gate, null)?.Release();
    }
}
