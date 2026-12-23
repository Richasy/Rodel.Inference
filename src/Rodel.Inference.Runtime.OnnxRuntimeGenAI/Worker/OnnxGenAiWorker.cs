// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Explicit lifecycle states of an <see cref="OnnxGenAiWorker"/>.</summary>
internal enum OnnxGenAiWorkerState
{
    Idle,
    Sending,
    Generating,
    TerminalConsumed,
    Cancelling,
    Drained,
    Retiring,
    Exited,
}

/// <summary>
/// A worker holding one ONNX Runtime GenAI model, ready to serve sequential inference requests.
/// </summary>
/// <remarks>
/// <para>
/// <b>Single-flight with strict transaction ownership.</b> A shutdown-aware
/// <see cref="WorkerRequestGate"/> serializes <see cref="InferAsync"/>. Every inference follows the
/// explicit state machine (<c>Idle -> Sending -> Generating -> TerminalConsumed -> Idle</c>;
/// <c>Cancelling -> Drained -> Idle</c>; <c>Retiring -> Exited</c>). On early enumerator disposal —
/// with or without token cancellation — the worker cancels and drains the in-flight request to its
/// correlated terminal frame within the bounded grace window, or retires the child process
/// immediately, BEFORE releasing the request gate so the next request can never observe frames from
/// a previous request.
/// </para>
/// <para>
/// <b>Cancellation is owned and write-independent.</b> Each inference owns a dedicated cancellation
/// operation whose grace deadline starts immediately when cancellation is requested, independent of
/// whether stdin writes block, and is awaited before the request gate is released.
/// </para>
/// </remarks>
public sealed class OnnxGenAiWorker : IInferenceWorker
{
    private readonly IOnnxGenAiWorkerChannel _channel;
    private readonly IReadOnlyDictionary<string, ulong> _deviceMemory;
    private readonly bool _deviceMemoryKnown;
    private readonly TimeProvider _time;
    private readonly TimeSpan _cancelGrace;
    private readonly WorkerRequestGate _gate = new();
    private readonly Lock _stateLock = new();
    private OnnxGenAiWorkerState _state = OnnxGenAiWorkerState.Idle;
    private Task? _retireTask;
    private Task? _disposeTask;
    private int _activeRequests;
    private DateTimeOffset? _idleSince;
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

    internal event Action<OnnxGenAiWorkerState>? StateChanged;

    /// <inheritdoc />
    public ModelId Model { get; }

    /// <inheritdoc />
    public ModelLoadOptions LoadOptions { get; }

    /// <inheritdoc />
    public bool IsHealthy
    {
        get
        {
            lock (_stateLock)
            {
                if (_disposed || _state is OnnxGenAiWorkerState.Retiring or OnnxGenAiWorkerState.Exited)
                {
                    return false;
                }
            }

            return !_channel.HasExited;
        }
    }

    internal OnnxGenAiWorkerState State
    {
        get
        {
            lock (_stateLock)
            {
                return _state;
            }
        }
    }

    internal int QueuedRequestCount => _gate.WaitingCount;

    /// <inheritdoc />
    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        using var lease = await _gate.EnterAsync(cancellationToken).ConfigureAwait(false);
        Interlocked.Increment(ref _activeRequests);
        lock (_stateLock)
        {
            _idleSince = null;
        }

        var responseId = "onnx-" + Guid.NewGuid().ToString("N");
        var enteredGenerating = false;
        var terminalConsumed = false;
        CancellationOperation? cancelOp = null;

        try
        {
            yield return new InferenceEvent.Started(responseId, Model, _time.GetUtcNow());

            if (OnnxGenAiModelInspector.DescribeUnsupported(request) is { } unsupported)
            {
                yield return new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.InvalidRequest, unsupported));
                yield break;
            }

            if (!IsHealthy || State != OnnxGenAiWorkerState.Idle)
            {
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    $"The ONNX Runtime GenAI worker for '{Model}' is not running."));
                yield break;
            }

            if (cancellationToken.IsCancellationRequested)
            {
                yield return new InferenceEvent.Completed(InferenceFinishReason.Cancelled, null);
                yield break;
            }

            string? command = null;
            string? serializeError = null;
            try
            {
                command = OnnxGenAiProtocol.WriteCommand(BuildCommand(request, responseId));
            }
            catch (OnnxGenAiProtocolException failure)
            {
                serializeError = failure.Message;
            }

            if (serializeError is not null || command is null)
            {
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.InvalidRequest,
                    "The inference request exceeds the ONNX Runtime GenAI worker protocol limit.",
                    serializeError));
                yield break;
            }

            TransitionTo(OnnxGenAiWorkerState.Sending);

            var sent = await TrySendAsync(command, cancellationToken).ConfigureAwait(false);
            if (!sent)
            {
                // Partial stdin writes leave the wire untrusted: retire before releasing the gate.
                await RetireAsync().ConfigureAwait(false);
                if (cancellationToken.IsCancellationRequested)
                {
                    yield return new InferenceEvent.Completed(InferenceFinishReason.Cancelled, null);
                }
                else
                {
                    yield return new InferenceEvent.Failed(new InferenceError(
                        InferenceErrorKind.WorkerCrashed,
                        $"The ONNX Runtime GenAI worker for '{Model}' could not accept the request."));
                }

                yield break;
            }

            if (!TryTransitionFrom(OnnxGenAiWorkerState.Sending, OnnxGenAiWorkerState.Generating))
            {
                await RetireAsync().ConfigureAwait(false);
                yield return new InferenceEvent.Failed(new InferenceError(
                    InferenceErrorKind.WorkerCrashed,
                    $"The ONNX Runtime GenAI worker for '{Model}' is no longer running."));
                yield break;
            }

            enteredGenerating = true;
            cancelOp = new CancellationOperation(this, responseId);

            await using var registration = cancellationToken.Register(
                static state => ((CancellationOperation)state!).Trigger(),
                cancelOp).ConfigureAwait(false);

            if (cancellationToken.IsCancellationRequested)
            {
                cancelOp.Trigger();
            }

            InferenceUsage? lastUsage = null;

            while (true)
            {
                string? line;
                string? readProtocolError = null;
                try
                {
                    line = await _channel.ReadFrameAsync(CancellationToken.None).ConfigureAwait(false);
                }
                catch (OnnxGenAiProtocolException failure)
                {
                    line = null;
                    readProtocolError = failure.Message;
                }
                catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
                {
                    line = null;
                }

                if (readProtocolError is not null)
                {
                    terminalConsumed = true;
                    await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                    await RetireAsync().ConfigureAwait(false);
                    yield return new InferenceEvent.Failed(new InferenceError(
                        InferenceErrorKind.Internal,
                        "The ONNX Runtime GenAI worker sent a malformed frame.",
                        readProtocolError));
                    yield break;
                }

                if (line is null)
                {
                    terminalConsumed = true;
                    var wasCancelled = cancelOp.IsTriggered;
                    await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                    await RetireAsync().ConfigureAwait(false);

                    if (wasCancelled)
                    {
                        yield return new InferenceEvent.Completed(InferenceFinishReason.Cancelled, lastUsage);
                    }
                    else
                    {
                        yield return new InferenceEvent.Failed(new InferenceError(
                            InferenceErrorKind.WorkerCrashed,
                            $"The ONNX Runtime GenAI worker for '{Model}' ended before completing the request."));
                    }

                    yield break;
                }

                if (!TryParseInferenceFrame(line, responseId, out var frame, out var parseError))
                {
                    terminalConsumed = true;
                    await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                    await RetireAsync().ConfigureAwait(false);
                    yield return new InferenceEvent.Failed(new InferenceError(
                        InferenceErrorKind.Internal,
                        "The ONNX Runtime GenAI worker sent a malformed frame.",
                        parseError));
                    yield break;
                }

                switch (frame!.Type)
                {
                    case OnnxGenAiFrames.TextDelta:
                        yield return new InferenceEvent.TextDelta(frame.Text!);
                        break;

                    case OnnxGenAiFrames.Usage:
                        lastUsage = MapUsage(frame.Usage!);
                        yield return new InferenceEvent.UsageReported(lastUsage.Value);
                        break;

                    case OnnxGenAiFrames.Completed:
                        terminalConsumed = true;
                        var cancelledBeforeComplete = cancelOp.IsTriggered;
                        await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                        CompleteToIdle(wasCancelled: cancelledBeforeComplete);
                        var usage = frame.Usage is not null ? MapUsage(frame.Usage) : lastUsage;
                        if (!OnnxGenAiProtocol.TryParseFinishReason(frame.FinishReason, out var reason))
                        {
                            await RetireAsync().ConfigureAwait(false);
                            yield return new InferenceEvent.Failed(new InferenceError(
                                InferenceErrorKind.Internal,
                                "The ONNX Runtime GenAI worker sent a malformed frame.",
                                $"Unknown finish_reason '{frame.FinishReason}'."));
                            yield break;
                        }

                        yield return new InferenceEvent.Completed(reason, usage);
                        yield break;

                    case OnnxGenAiFrames.Failed:
                        terminalConsumed = true;
                        var cancelledBeforeFailure = cancelOp.IsTriggered;
                        await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                        CompleteToIdle(wasCancelled: cancelledBeforeFailure);
                        yield return new InferenceEvent.Failed(MapError(frame.Error!));
                        yield break;
                }
            }
        }
        finally
        {
            if (enteredGenerating && !terminalConsumed && cancelOp is not null)
            {
                // Early enumerator disposal (with or without token cancellation): cancel and drain
                // to this request's terminal frame within the bounded grace window, or retire the
                // worker BEFORE releasing WorkerRequestGate so Request B never sees Request A's frames.
                await DrainOrRetireOnEarlyExitAsync(responseId, cancelOp).ConfigureAwait(false);
            }

            if (cancelOp is not null)
            {
                await cancelOp.DisposeAsync().ConfigureAwait(false);
            }

            if (Interlocked.Decrement(ref _activeRequests) == 0)
            {
                lock (_stateLock)
                {
                    _idleSince = _time.GetUtcNow();
                }
            }
        }
    }

    private async Task DrainOrRetireOnEarlyExitAsync(string requestId, CancellationOperation cancelOp)
    {
        if (State is OnnxGenAiWorkerState.Retiring or OnnxGenAiWorkerState.Exited)
        {
            await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
            await RetireAsync().ConfigureAwait(false);
            return;
        }

        cancelOp.Trigger();

        while (true)
        {
            string? line;
            try
            {
                line = await _channel.ReadFrameAsync(CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is OnnxGenAiProtocolException
                or IOException
                or ObjectDisposedException
                or InvalidOperationException)
            {
                await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                await RetireAsync().ConfigureAwait(false);
                return;
            }

            if (line is null)
            {
                await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                await RetireAsync().ConfigureAwait(false);
                return;
            }

            if (!TryParseInferenceFrame(line, requestId, out var frame, out _))
            {
                await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                await RetireAsync().ConfigureAwait(false);
                return;
            }

            if (frame!.Type is OnnxGenAiFrames.Completed or OnnxGenAiFrames.Failed)
            {
                await cancelOp.CompleteAndAwaitAsync().ConfigureAwait(false);
                CompleteToIdle(wasCancelled: true);
                return;
            }
        }
    }

    private static bool TryParseInferenceFrame(
        string line,
        string expectedRequestId,
        out OnnxGenAiResponseFrame? frame,
        out string? error)
    {
        try
        {
            frame = OnnxGenAiProtocol.ReadResponse(line);
        }
        catch (OnnxGenAiProtocolException failure)
        {
            frame = null;
            error = failure.Message;
            return false;
        }

        if (OnnxGenAiProtocol.DescribeProtocolMismatch(frame.ProtocolVersion) is { } versionMismatch)
        {
            frame = null;
            error = versionMismatch;
            return false;
        }

        if (frame.Type is not (OnnxGenAiFrames.TextDelta
            or OnnxGenAiFrames.Usage
            or OnnxGenAiFrames.Completed
            or OnnxGenAiFrames.Failed))
        {
            error = $"Unexpected '{frame.Type}' frame during active inference.";
            frame = null;
            return false;
        }

        if (!string.Equals(frame.RequestId, expectedRequestId, StringComparison.Ordinal))
        {
            error = $"Response frame carried request_id '{frame.RequestId ?? "(missing)"}' instead of '{expectedRequestId}'.";
            frame = null;
            return false;
        }

        error = null;
        return true;
    }

    private void TransitionTo(OnnxGenAiWorkerState next)
    {
        Action<OnnxGenAiWorkerState>? handler;
        lock (_stateLock)
        {
            if (_state is OnnxGenAiWorkerState.Retiring or OnnxGenAiWorkerState.Exited)
            {
                return;
            }

            _state = next;
            handler = StateChanged;
        }

        handler?.Invoke(next);
    }

    private bool TryTransitionFrom(OnnxGenAiWorkerState expected, OnnxGenAiWorkerState next)
    {
        Action<OnnxGenAiWorkerState>? handler;
        lock (_stateLock)
        {
            if (_state != expected)
            {
                return false;
            }

            _state = next;
            handler = StateChanged;
        }

        handler?.Invoke(next);
        return true;
    }

    private void TransitionGeneratingToCancelling()
    {
        Action<OnnxGenAiWorkerState>? handler = null;
        lock (_stateLock)
        {
            if (_state == OnnxGenAiWorkerState.Generating)
            {
                _state = OnnxGenAiWorkerState.Cancelling;
                handler = StateChanged;
            }
        }

        handler?.Invoke(OnnxGenAiWorkerState.Cancelling);
    }

    private void CompleteToIdle(bool wasCancelled)
    {
        Action<OnnxGenAiWorkerState>? handler = null;
        OnnxGenAiWorkerState intermediate;
        lock (_stateLock)
        {
            if (_state is OnnxGenAiWorkerState.Retiring or OnnxGenAiWorkerState.Exited)
            {
                return;
            }

            intermediate = wasCancelled || _state == OnnxGenAiWorkerState.Cancelling
                ? OnnxGenAiWorkerState.Drained
                : OnnxGenAiWorkerState.TerminalConsumed;
            _state = intermediate;
            handler = StateChanged;
        }

        handler?.Invoke(intermediate);

        lock (_stateLock)
        {
            if (_state is OnnxGenAiWorkerState.Retiring or OnnxGenAiWorkerState.Exited)
            {
                return;
            }

            _state = OnnxGenAiWorkerState.Idle;
            handler = StateChanged;
        }

        handler?.Invoke(OnnxGenAiWorkerState.Idle);
    }

    private Task RetireAsync()
    {
        Task retireTask;
        Action<OnnxGenAiWorkerState>? retiringHandler = null;

        lock (_stateLock)
        {
            if (_retireTask is null)
            {
                if (_state != OnnxGenAiWorkerState.Exited)
                {
                    _state = OnnxGenAiWorkerState.Retiring;
                    retiringHandler = StateChanged;
                }

                _retireTask = RetireCoreAsync();
            }

            retireTask = _retireTask;
        }

        retiringHandler?.Invoke(OnnxGenAiWorkerState.Retiring);
        return retireTask;
    }

    private async Task RetireCoreAsync()
    {
        await _channel.TerminateAndWaitAsync().ConfigureAwait(false);

        Action<OnnxGenAiWorkerState>? handler = null;
        lock (_stateLock)
        {
            if (_state != OnnxGenAiWorkerState.Exited)
            {
                _state = OnnxGenAiWorkerState.Exited;
                handler = StateChanged;
            }
        }

        handler?.Invoke(OnnxGenAiWorkerState.Exited);
    }

    private async ValueTask<bool> TrySendAsync(string command, CancellationToken cancellationToken)
    {
        try
        {
            await _channel.SendAsync(command, cancellationToken).ConfigureAwait(false);
            return true;
        }
        catch (Exception failure) when (failure is OperationCanceledException
            or IOException
            or ObjectDisposedException
            or InvalidOperationException)
        {
            return false;
        }
    }

    /// <inheritdoc />
    public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        var resident = _channel.HasExited ? 0 : _channel.ResidentBytes;
        DateTimeOffset? idle;
        lock (_stateLock)
        {
            idle = _idleSince;
        }

        return ValueTask.FromResult(new WorkerMetrics(
            resident,
            _deviceMemory,
            Volatile.Read(ref _activeRequests),
            idle,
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
    public ValueTask DisposeAsync()
    {
        Task disposeTask;
        lock (_stateLock)
        {
            _disposed = true;
            _disposeTask ??= DisposeCoreAsync();
            disposeTask = _disposeTask;
        }

        return new ValueTask(disposeTask);
    }

    private async Task DisposeCoreAsync()
    {
        // Reject new entrants and immediately cancel queued waiters before killing the child so
        // queued callers unwind cleanly without hitting ObjectDisposedException or hanging.
        var drainTask = _gate.ShutdownAndDrainAsync();

        await RetireAsync().ConfigureAwait(false);
        await drainTask.ConfigureAwait(false);
        await _channel.DisposeAsync().ConfigureAwait(false);
    }

    private static OnnxGenAiCommandFrame BuildCommand(InferenceRequest request, string requestId)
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

        return new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Infer,
            RequestId = requestId,
            Messages = messages,
            Sampling = sampling,
        };
    }

    private static string TextOf(ChatMessage message)
    {
        // Media is refused before a command is built, so only the text parts remain to concatenate.
        var builder = new StringBuilder();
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

    private static InferenceError MapError(OnnxGenAiErrorDto error)
    {
        var kind = OnnxGenAiProtocol.TryParseErrorKind(error.Kind, out var parsed)
            ? parsed
            : InferenceErrorKind.Internal;
        return new InferenceError(kind, error.Message, error.Detail);
    }

    private sealed class CancellationOperation(OnnxGenAiWorker worker, string requestId) : IAsyncDisposable
    {
        private readonly OnnxGenAiWorker _worker = worker;
        private readonly string _requestId = requestId;
        private readonly CancellationTokenSource _graceStopCts = new();
        private readonly CancellationTokenSource _sendStopCts = new();
        private readonly Lock _lock = new();
        private Task? _runTask;
        private bool _triggered;
        private bool _completed;

        internal bool IsTriggered
        {
            get
            {
                lock (_lock)
                {
                    return _triggered;
                }
            }
        }

        internal void Trigger()
        {
            lock (_lock)
            {
                if (_triggered || _completed)
                {
                    return;
                }

                _triggered = true;
                _worker.TransitionGeneratingToCancelling();
                _runTask = Task.Run(RunAsync);
            }
        }

        internal async ValueTask CompleteAndAwaitAsync()
        {
            Task? task;
            lock (_lock)
            {
                _completed = true;
                task = _runTask;
            }

            _graceStopCts.Cancel();
            _sendStopCts.Cancel();

            if (task is not null)
            {
                await task.ConfigureAwait(false);
            }
        }

        private async Task RunAsync()
        {
            // Start the grace deadline independently of stdin write completion so a wedged child
            // whose stdin buffer is full is still terminated when grace expires.
            var graceTask = WaitGraceAsync();
            var sendTask = SendCancelAsync();

            await graceTask.ConfigureAwait(false);
            await sendTask.ConfigureAwait(false);
        }

        private async Task WaitGraceAsync()
        {
            try
            {
                await Task.Delay(_worker._cancelGrace, _worker._time, _graceStopCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            _sendStopCts.Cancel();
            await _worker.RetireAsync().ConfigureAwait(false);
        }

        private async Task SendCancelAsync()
        {
            var cancelCommand = OnnxGenAiProtocol.WriteCommand(new OnnxGenAiCommandFrame
            {
                ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                Type = OnnxGenAiFrames.Cancel,
                RequestId = _requestId,
            });

            var sent = await _worker.TrySendAsync(cancelCommand, _sendStopCts.Token).ConfigureAwait(false);
            if (!sent && !_graceStopCts.IsCancellationRequested)
            {
                _graceStopCts.Cancel();
                await _worker.RetireAsync().ConfigureAwait(false);
            }
        }

        public async ValueTask DisposeAsync()
        {
            await CompleteAndAwaitAsync().ConfigureAwait(false);
            _graceStopCts.Dispose();
            _sendStopCts.Dispose();
        }
    }
}
