// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.Buffers;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal interface IAudioCppWorkerProcess : IAsyncDisposable
{
    int Id { get; }

    bool HasExited { get; }

    ulong ResidentBytes { get; }

    string? DiagnosticSnapshot();

    Task TerminateAndWaitAsync();
}

internal sealed class SupervisedAudioCppWorkerProcess(SupervisedChildProcess process) : IAudioCppWorkerProcess
{
    private readonly SupervisedChildProcess _process = process;

    public int Id => _process.Id;

    public bool HasExited => _process.HasExited;

    public ulong ResidentBytes => _process.ResidentBytes;

    public string? DiagnosticSnapshot()
    {
        var tail = _process.StderrTail?.Snapshot();
        return string.IsNullOrWhiteSpace(tail) ? _process.StdoutTail?.Snapshot() : tail;
    }

    public Task TerminateAndWaitAsync() => _process.TerminateAndWaitAsync();

    public ValueTask DisposeAsync() => _process.DisposeAsync();
}

internal sealed class AudioCppWorker : IInferenceWorker
{
    internal const int DefaultMaxResponseBytes = 128 * 1024 * 1024;
    private const double MaxDurationMilliseconds = 900_000_000_000_000.0;

    private readonly AudioCppModelDescriptor _descriptor;
    private readonly string _workerModelId;
    private readonly IAudioCppWorkerProcess _process;
    private readonly HttpClient _http;
    private readonly string _workingDirectory;
    private readonly ILogger _logger;
    private readonly int _maxResponseBytes;
    private readonly TimeProvider _time;
    private readonly WorkerRequestGate _requests = new();
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly Lock _state = new();
    private Task? _terminateTask;
    private Task? _disposeTask;
    private int _activeRequests;
    private int _terminated;
    private int _disposed;
    private DateTimeOffset? _idleSince;

    internal AudioCppWorker(
        ModelId model,
        ModelLoadOptions loadOptions,
        AudioCppModelDescriptor descriptor,
        string workerModelId,
        IAudioCppWorkerProcess process,
        HttpClient http,
        string workingDirectory,
        ILogger logger,
        int maxResponseBytes,
        TimeProvider timeProvider)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxResponseBytes, 0);

        Model = model;
        LoadOptions = loadOptions;
        _descriptor = descriptor;
        _workerModelId = workerModelId;
        _process = process;
        _http = http;
        _workingDirectory = workingDirectory;
        _logger = logger;
        _maxResponseBytes = maxResponseBytes;
        _time = timeProvider;
        _idleSince = _time.GetUtcNow();
    }

    /// <inheritdoc />
    public ModelId Model { get; }

    /// <inheritdoc />
    public ModelLoadOptions LoadOptions { get; }

    /// <inheritdoc />
    public bool IsHealthy => Volatile.Read(ref _disposed) == 0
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
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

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
        using var callCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _shutdownCts.Token);
        try
        {
            referencePath = await WriteReferenceAsync(request.VoiceReference, callCts.Token).ConfigureAwait(false);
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
                    .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, callCts.Token)
                    .ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                await TerminateAsync(cancelled: cancellationToken.IsCancellationRequested).ConfigureAwait(false);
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
                    throw await ReadErrorAsync(response, callCts.Token).ConfigureAwait(false);
                }

                var mediaType = response.Content.Headers.ContentType?.MediaType;
                if (!string.Equals(mediaType, "audio/wav", StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException(
                        $"audio.cpp returned content type '{mediaType ?? "(missing)"}' instead of audio/wav.");
                }

                ReadOnlyMemory<byte> audio;
                try
                {
                    audio = await ReadBoundedResponseAsync(response.Content, _maxResponseBytes, callCts.Token)
                        .ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    await TerminateAsync(cancelled: cancellationToken.IsCancellationRequested).ConfigureAwait(false);
                    throw;
                }

                ValidateWave(audio.Span);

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
                TryDeleteReferenceFile(referencePath);
            }

            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                lock (_state)
                {
                    _idleSince = _time.GetUtcNow();
                }
            }
        }
    }

    /// <inheritdoc />
    public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var workingSet = _process.HasExited ? 0UL : _process.ResidentBytes;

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
    public ValueTask DisposeAsync()
    {
        Task disposeTask;
        lock (_state)
        {
            Volatile.Write(ref _disposed, 1);
            _disposeTask ??= DisposeCoreAsync();
            disposeTask = _disposeTask;
        }

        return new ValueTask(disposeTask);
    }

    private async Task DisposeCoreAsync()
    {
        // Reject new callers and cancel queued waiters first, abort any in-flight HTTP call and
        // terminate the worker process, and await active lease cleanup BEFORE disposing HTTP,
        // process handles, and the temp working directory.
        var drainTask = _requests.ShutdownAndDrainAsync();
        await _shutdownCts.CancelAsync().ConfigureAwait(false);
        await TerminateAsync(cancelled: false).ConfigureAwait(false);
        await drainTask.ConfigureAwait(false);
        _shutdownCts.Dispose();
        _http.Dispose();
        await _process.DisposeAsync().ConfigureAwait(false);
        AudioCppProcessLauncher.TryDelete(_workingDirectory, _logger);
    }

    internal static StringContent CreateSpeechContent(AudioCppSpeechRequestDto request) =>
        new(
            JsonSerializer.Serialize(request, AudioCppJsonContext.Default.AudioCppSpeechRequestDto),
            Encoding.UTF8,
            "application/json");

    internal async ValueTask<string?> WriteReferenceAsync(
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

        if (!AudioCppWaveValidator.TryValidate(reference.Audio.Span, out var waveError))
        {
            throw new ArgumentException($"Speech voice reference data is not a valid WAV file: {waveError}");
        }

        var path = Path.Combine(_workingDirectory, "voice-" + Guid.NewGuid().ToString("N") + ".wav");
        try
        {
            await using (var stream = new FileStream(
                path,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None,
                bufferSize: 65536,
                useAsync: true))
            {
                await stream.WriteAsync(reference.Audio, cancellationToken).ConfigureAwait(false);
                await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
            }

            return path;
        }
        catch
        {
            // Stream is already closed here; clean up any partial reference file before propagating.
            TryDeleteReferenceFile(path);
            throw;
        }
    }

    private void TryDeleteReferenceFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // Log structured failure type/HResult without path or audio data.
            AudioCppRuntimeLog.ReferenceCleanupFailed(_logger, failure.GetType().Name, failure.HResult);
        }
    }

    internal static AudioCppSpeechRequestDto ToDto(
        SpeechSynthesisRequest request,
        string? referencePath,
        AudioCppModelDescriptor descriptor)
    {
        var options = request.Options;
        Dictionary<string, string>? workerOptions = null;

        switch (descriptor.Family)
        {
            case "cosyvoice3":
                workerOptions = new Dictionary<string, string>(StringComparer.Ordinal);
                string? cosyRefText = null;
                if (AudioCppSpeechRequestPolicy.HasText(request.Instructions))
                {
                    workerOptions["template_name"] = "instruct";
                    workerOptions["instruct"] = request.Instructions!.Trim();
                }
                else if (AudioCppSpeechRequestPolicy.HasText(request.VoiceReference?.Transcript))
                {
                    workerOptions["template_name"] = "zero_shot";
                    cosyRefText = request.VoiceReference!.Transcript!.Trim();
                }
                else
                {
                    workerOptions["template_name"] = "cross_lingual";
                }

                return new AudioCppSpeechRequestDto
                {
                    Input = request.Text,
                    VoiceRef = referencePath,
                    ReferenceText = cosyRefText,
                    Seed = options?.Seed?.ToString(CultureInfo.InvariantCulture),
                    TopK = options?.TopK,
                    MaxTokens = options?.MaxTokens,
                    Options = workerOptions,
                };

            case "voxcpm2":
                var voxInput = AudioCppSpeechRequestPolicy.HasText(request.Instructions)
                    ? $"({request.Instructions!.Trim()}){request.Text}"
                    : request.Text;
                var voxRefText = AudioCppSpeechRequestPolicy.HasText(request.VoiceReference?.Transcript)
                    ? request.VoiceReference!.Transcript!.Trim()
                    : null;
                if (referencePath is not null && voxRefText is not null)
                {
                    workerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
                    {
                        ["ultimate_clone"] = "true",
                    };
                }

                return new AudioCppSpeechRequestDto
                {
                    Input = voxInput,
                    VoiceRef = referencePath,
                    ReferenceText = voxRefText,
                    Seed = options?.Seed?.ToString(CultureInfo.InvariantCulture),
                    MaxTokens = options?.MaxTokens,
                    Options = workerOptions,
                };

            case "index_tts2":
                workerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
                {
                    ["language"] = request.Language!.ToLowerInvariant(),
                };

                if (request.Instructions is { Length: > 0 } emotion)
                {
                    workerOptions["use_emotion_text"] = "true";
                    workerOptions["emotion_text"] = emotion;
                }

                break;

            case "qwen3_tts" when descriptor.Variant is "base"
                && referencePath is not null
                && string.IsNullOrWhiteSpace(request.VoiceReference?.Transcript):
                workerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
                {
                    ["x_vector_only_mode"] = "true",
                };
                break;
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

    private static async ValueTask<ReadOnlyMemory<byte>> ReadBoundedResponseAsync(
        HttpContent content,
        int maxBytes,
        CancellationToken cancellationToken)
    {
        if (content.Headers.ContentLength is { } declared && declared > maxBytes)
        {
            throw new InvalidDataException(
                $"audio.cpp response length {declared} bytes exceeds the {maxBytes}-byte limit.");
        }

        await using var stream = await content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        var initialCapacity = content.Headers.ContentLength is > 0 and <= int.MaxValue
            ? (int)Math.Min(content.Headers.ContentLength.Value, Math.Min(maxBytes, 1024 * 1024))
            : 0;
        using var output = new MemoryStream(initialCapacity);
        var buffer = ArrayPool<byte>.Shared.Rent(Math.Min(65536, Math.Max(4096, maxBytes)));
        try
        {
            long totalRead = 0;
            while (true)
            {
                var read = await stream.ReadAsync(buffer.AsMemory(), cancellationToken).ConfigureAwait(false);
                if (read == 0)
                {
                    break;
                }

                totalRead += read;
                if (totalRead > maxBytes)
                {
                    throw new InvalidDataException(
                        $"audio.cpp response exceeded the {maxBytes}-byte limit.");
                }

                output.Write(buffer, 0, read);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        return output.ToArray();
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
        var tail = _process.DiagnosticSnapshot();

        return new IOException(
            string.IsNullOrWhiteSpace(tail)
                ? $"Connection to audio.cpp worker failed: {failure.Message}"
                : $"Connection to audio.cpp worker failed: {failure.Message} audio.cpp: {tail}",
            failure);
    }

    private Task TerminateAsync(bool cancelled)
    {
        Task terminateTask;
        var shouldLogCancel = false;

        lock (_state)
        {
            if (Interlocked.Exchange(ref _terminated, 1) == 0 && cancelled)
            {
                shouldLogCancel = true;
            }

            _terminateTask ??= _process.TerminateAndWaitAsync();
            terminateTask = _terminateTask;
        }

        if (shouldLogCancel)
        {
            AudioCppRuntimeLog.WorkerCancelled(_logger, _process.Id);
        }

        return terminateTask;
    }

    internal static void ValidateWave(ReadOnlySpan<byte> audio)
    {
        if (!AudioCppWaveValidator.TryValidate(audio, out var error))
        {
            throw new InvalidDataException($"audio.cpp returned malformed WAV audio: {error}");
        }
    }

    internal static TimeSpan? ReadDuration(HttpResponseMessage response, string name)
    {
        if (!response.Headers.TryGetValues(name, out var values))
        {
            return null;
        }

        using var enumerator = values.GetEnumerator();
        if (!enumerator.MoveNext())
        {
            return null;
        }

        var raw = enumerator.Current;
        if (enumerator.MoveNext())
        {
            return null;
        }

        if (!double.TryParse(
                raw,
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out var value)
            || !double.IsFinite(value)
            || value < 0
            || value > MaxDurationMilliseconds)
        {
            return null;
        }

        return TimeSpan.FromMilliseconds(value);
    }
}
