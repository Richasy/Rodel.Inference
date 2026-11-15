// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The parent side of the ONNX Runtime GenAI worker: sends commands and reads frames over stdio.
/// </summary>
/// <remarks>
/// Abstracted so the whole control path can be tested with a scripted double rather than a real
/// process — a worker that streams tokens, one that ends mid-answer, one that ignores a cancel — none
/// of which needs CUDA or a model.
/// </remarks>
internal interface IOnnxGenAiWorkerChannel : IAsyncDisposable
{
    /// <summary>Whether the worker process is still running.</summary>
    bool HasExited { get; }

    /// <summary>Host memory the worker occupies, or zero when it cannot be read.</summary>
    ulong ResidentBytes { get; }

    /// <summary>Sends one command frame, terminated by a newline.</summary>
    ValueTask SendAsync(string line, CancellationToken cancellationToken);

    /// <summary>Reads one response frame, or null at end of stream.</summary>
    ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken);

    /// <summary>Terminates the worker process tree.</summary>
    void KillTree();
}

/// <summary>
/// A worker holding one ONNX Runtime GenAI model, ready to serve sequential inference requests.
/// </summary>
/// <remarks>
/// <para>
/// <b>Single-flight.</b> A semaphore serialises <see cref="InferAsync"/>, so the worker is never
/// asked to run two generations at once — the explicit first slice, matching the worker's own
/// one-request-at-a-time design.
/// </para>
/// <para>
/// <b>Cancellation is graceful, then forceful.</b> A cancelled request sends the worker a
/// <c>cancel</c>, which sets <c>terminate_session</c> on the active generator; if the worker does
/// not stop within a bounded grace, its process tree is killed and it is marked unhealthy.
/// </para>
/// <para>
/// <b>An early end of stream is a crash, not a completion.</b> A worker that closes its output
/// before a terminal frame has died mid-answer, which is reported as
/// <see cref="InferenceErrorKind.WorkerCrashed"/> rather than as a model that finished — the worst
/// shape a failure can take is one indistinguishable from success.
/// </para>
/// </remarks>
public sealed class OnnxGenAiWorker : IInferenceWorker
{
    private readonly IOnnxGenAiWorkerChannel _channel;
    private readonly IReadOnlyDictionary<string, ulong> _deviceMemory;
    private readonly bool _deviceMemoryKnown;
    private readonly TimeProvider _time;
    private readonly TimeSpan _cancelGrace;
    private readonly SemaphoreSlim _single = new(1, 1);
    private int _activeRequests;
    private DateTimeOffset? _idleSince;
    private bool _unhealthy;
    private bool _disposed;

    internal OnnxGenAiWorker(
        ModelId model,
        ModelLoadOptions loadOptions,
        IOnnxGenAiWorkerChannel channel,
        IReadOnlyDictionary<string, ulong> deviceMemory,
        bool deviceMemoryKnown,
        TimeProvider? timeProvider = null,
        TimeSpan? cancelGrace = null)
    {
        Model = model;
        LoadOptions = loadOptions;
        _channel = channel;
        _deviceMemory = deviceMemory;
        _deviceMemoryKnown = deviceMemoryKnown;
        _time = timeProvider ?? TimeProvider.System;
        _cancelGrace = cancelGrace ?? TimeSpan.FromSeconds(10);
        _idleSince = _time.GetUtcNow();
    }

    /// <inheritdoc />
    public ModelId Model { get; }

    /// <inheritdoc />
    public ModelLoadOptions LoadOptions { get; }

    /// <inheritdoc />
    public bool IsHealthy => !_disposed && !_unhealthy && !_channel.HasExited;

    /// <inheritdoc />
    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        await _single.WaitAsync(cancellationToken).ConfigureAwait(false);
        Interlocked.Increment(ref _activeRequests);
        _idleSince = null;

        try
        {
            var responseId = "onnx-" + Guid.NewGuid().ToString("N");
            yield return new InferenceEvent.Started(responseId, Model, _time.GetUtcNow());

            if (OnnxGenAiModelInspector.DescribeUnsupported(request) is { } unsupported)
            {
                yield return new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.InvalidRequest, unsupported));
                yield break;
            }

            if (!IsHealthy)
            {
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    $"The ONNX Runtime GenAI worker for '{Model}' is not running."));
                yield break;
            }

            var command = OnnxGenAiProtocol.WriteCommand(BuildCommand(request));
            var sent = await TrySendAsync(command, cancellationToken).ConfigureAwait(false);
            if (!sent)
            {
                _unhealthy = true;
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    $"The ONNX Runtime GenAI worker for '{Model}' could not accept the request."));
                yield break;
            }

            await foreach (var evt in DrainAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return evt;
            }
        }
        finally
        {
            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                _idleSince = _time.GetUtcNow();
            }

            _single.Release();
        }
    }

    private async IAsyncEnumerable<InferenceEvent> DrainAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var cancelRequested = false;
        InferenceUsage? lastUsage = null;

        using var grace = new CancellationTokenSource();

        await using var registration = cancellationToken.Register(() =>
        {
            cancelRequested = true;

            // Ask the worker to stop, then, if it will not, kill it after a bounded grace. Both are
            // fire-and-forget: the read loop below sees the worker stop or its stream end either way.
            _ = CancelAsync(grace.Token);
        }).ConfigureAwait(false);

        while (true)
        {
            string? line;
            try
            {
                line = await _channel.ReadFrameAsync(CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
            {
                line = null;
            }

            if (line is null)
            {
                grace.Cancel();

                if (cancelRequested)
                {
                    yield return new InferenceEvent.Completed(InferenceFinishReason.Cancelled, lastUsage);
                }
                else
                {
                    // An end of stream with no terminal frame is a crash, never a normal completion.
                    _unhealthy = true;
                    yield return new InferenceEvent.Failed(new InferenceError(
                        InferenceErrorKind.WorkerCrashed,
                        $"The ONNX Runtime GenAI worker for '{Model}' ended before completing the request."));
                }

                yield break;
            }

            OnnxGenAiResponseFrame? frame = null;
            string? parseError = null;
            try
            {
                frame = OnnxGenAiProtocol.ReadResponse(line);
            }
            catch (OnnxGenAiProtocolException failure)
            {
                parseError = failure.Message;
            }

            if (parseError is not null)
            {
                grace.Cancel();
                _unhealthy = true;
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.Internal,
                    "The ONNX Runtime GenAI worker sent a malformed frame.",
                    parseError));
                yield break;
            }

            switch (frame!.Type)
            {
                case OnnxGenAiFrames.TextDelta:
                    yield return new InferenceEvent.TextDelta(frame.Text ?? string.Empty);
                    break;

                case OnnxGenAiFrames.Usage when frame.Usage is not null:
                    lastUsage = MapUsage(frame.Usage);
                    yield return new InferenceEvent.UsageReported(lastUsage.Value);
                    break;

                case OnnxGenAiFrames.Completed:
                    grace.Cancel();
                    var usage = frame.Usage is not null ? MapUsage(frame.Usage) : lastUsage;
                    yield return new InferenceEvent.Completed(
                        ParseReason(frame.FinishReason, cancelRequested),
                        usage);
                    yield break;

                case OnnxGenAiFrames.Failed:
                    grace.Cancel();
                    yield return new InferenceEvent.Failed(MapError(frame.Error));
                    yield break;

                default:
                    // Unknown or out-of-place frame (a stray ready): ignore rather than desynchronise.
                    break;
            }
        }
    }

    private async Task CancelAsync(CancellationToken graceToken)
    {
        await TrySendAsync(OnnxGenAiProtocol.WriteCommand(new OnnxGenAiCommandFrame { Type = OnnxGenAiFrames.Cancel }), CancellationToken.None)
            .ConfigureAwait(false);

        try
        {
            await Task.Delay(_cancelGrace, graceToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // The request finished within the grace; nothing to kill.
            return;
        }

        if (!_channel.HasExited)
        {
            // The worker ignored the cancel. Kill the tree and mark it unhealthy so it is not reused.
            _unhealthy = true;
            _channel.KillTree();
        }
    }

    private async ValueTask<bool> TrySendAsync(string command, CancellationToken cancellationToken)
    {
        try
        {
            await _channel.SendAsync(command, cancellationToken).ConfigureAwait(false);
            return true;
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
            return false;
        }
    }

    /// <inheritdoc />
    public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        var resident = _channel.HasExited ? 0 : _channel.ResidentBytes;

        return ValueTask.FromResult(new WorkerMetrics(
            resident,
            _deviceMemory,
            Volatile.Read(ref _activeRequests),
            _idleSince,
            _deviceMemoryKnown));
    }

    /// <inheritdoc />
    public ValueTask<EmbeddingResult> EmbedAsync(EmbeddingRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        throw new NotSupportedException(
            "The ONNX Runtime GenAI backend does not serve embeddings. The generation library has no "
            + "embedding API; use the llama.cpp backend for an embedding model.");
    }

    /// <inheritdoc />
    public ValueTask<RerankResult> RerankAsync(RerankRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        throw new NotSupportedException(
            "The ONNX Runtime GenAI backend does not serve reranking. Use the llama.cpp backend for a "
            + "reranker.");
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _single.Dispose();
        await _channel.DisposeAsync().ConfigureAwait(false);
    }

    private static OnnxGenAiCommandFrame BuildCommand(InferenceRequest request)
    {
        var messages = new List<OnnxGenAiChatMessageDto>(request.Messages.Count);
        foreach (var message in request.Messages)
        {
            messages.Add(new OnnxGenAiChatMessageDto(RoleName(message.Role), TextOf(message))
            {
                ReasoningContent = message.ReasoningContent,
            });
        }

        OnnxGenAiSamplingDto? sampling = null;
        if (request.Sampling is { } options)
        {
            sampling = new OnnxGenAiSamplingDto
            {
                Temperature = options.Temperature,
                TopP = options.TopP,
                TopK = options.TopK,
                MaxTokens = options.MaxTokens,
                Seed = options.Seed,
                RepeatPenalty = options.RepeatPenalty,
                Stop = options.StopSequences.Count > 0 ? [.. options.StopSequences] : null,
            };
        }

        return new OnnxGenAiCommandFrame { Type = OnnxGenAiFrames.Infer, Messages = messages, Sampling = sampling };
    }

    private static string TextOf(ChatMessage message)
    {
        // Media is refused before a command is built, so only the text parts remain to concatenate.
        var builder = new System.Text.StringBuilder();
        foreach (var part in message.Content)
        {
            if (part is ContentPart.Text text)
            {
                builder.Append(text.Value);
            }
        }

        return builder.ToString();
    }

    private static string RoleName(ChatRole role) => role switch
    {
        ChatRole.System => "system",
        ChatRole.Assistant => "assistant",
        ChatRole.Tool => "tool",
        _ => "user",
    };

    private static InferenceUsage MapUsage(OnnxGenAiUsageDto usage) => new(
        PromptTokens: usage.PromptTokens,
        CompletionTokens: usage.CompletionTokens,
        CompletionMilliseconds: usage.CompletionMilliseconds);

    private static InferenceFinishReason ParseReason(string? reason, bool cancelRequested)
    {
        if (Enum.TryParse<InferenceFinishReason>(reason, out var parsed))
        {
            return parsed;
        }

        return cancelRequested ? InferenceFinishReason.Cancelled : InferenceFinishReason.Stop;
    }

    private static InferenceError MapError(OnnxGenAiErrorDto? error)
    {
        if (error is null)
        {
            return new InferenceError(InferenceErrorKind.Internal, "The ONNX Runtime GenAI worker failed.");
        }

        var kind = Enum.TryParse<InferenceErrorKind>(error.Kind, out var parsed) ? parsed : InferenceErrorKind.Internal;
        return new InferenceError(kind, error.Message, error.Detail);
    }
}

/// <summary>An <see cref="IOnnxGenAiWorkerChannel"/> over a real worker process.</summary>
internal sealed class OnnxGenAiProcessChannel(Process process, ProcessJob? job, OnnxGenAiStderrTail stderr) : IOnnxGenAiWorkerChannel
{
    private readonly Process _process = process;
    private readonly ProcessJob? _job = job;
    private readonly OnnxGenAiStderrTail _stderr = stderr;

    public bool HasExited
    {
        get
        {
            try
            {
                return _process.HasExited;
            }
            catch (InvalidOperationException)
            {
                return true;
            }
        }
    }

    public ulong ResidentBytes
    {
        get
        {
            try
            {
                _process.Refresh();
                return _process.HasExited ? 0 : (ulong)_process.WorkingSet64;
            }
            catch (InvalidOperationException)
            {
                return 0;
            }
        }
    }

    public async ValueTask SendAsync(string line, CancellationToken cancellationToken)
    {
        await _process.StandardInput.WriteLineAsync(line.AsMemory(), cancellationToken).ConfigureAwait(false);
        await _process.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken) =>
        await _process.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false);

    public void KillTree()
    {
        try
        {
            if (!_process.HasExited)
            {
                _process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or NotSupportedException
            or System.ComponentModel.Win32Exception)
        {
        }
    }

    public async ValueTask DisposeAsync()
    {
        // Kill first, which closes the worker's stderr and lets the drain end, then observe the drain
        // so it is never an unobserved task, and only then dispose the process and job handles.
        KillTree();
        await _stderr.DisposeAsync().ConfigureAwait(false);
        _process.Dispose();
        _job?.Dispose();
    }
}
