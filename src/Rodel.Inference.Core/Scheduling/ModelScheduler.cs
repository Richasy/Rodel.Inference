// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Decides which models are held in memory, and hands callers a claim on one.
/// </summary>
/// <remarks>
/// <para>
/// Request-driven rather than a background loop. ollama runs a goroutine selecting on four channels
/// because that is how Go expresses "wait for a condition"; the same structure in C# would be a
/// loop reimplementing <see cref="SemaphoreSlim"/> and <see cref="TaskCompletionSource"/>, and it
/// would need a host to own its lifetime — a dependency this assembly does not have and should not
/// acquire in order to keep one model resident. Loads are serialized by one gate, because two loads
/// admitted against the same free memory both believe they fit.
/// </para>
/// <para>
/// The decision itself lives in <see cref="SchedulerPolicy"/> and is pure. This type only carries
/// it out: probe, decide, evict, launch, and hold.
/// </para>
/// <para>
/// Evicting means terminating the worker's process tree and waiting for it to exit. That is
/// stronger than asking a model to unload in place: a llama.cpp worker that unloads its weights
/// keeps its device context alive and holds roughly 600 MB per idle process
/// (<see href="https://github.com/ggml-org/llama.cpp/issues/19379">#19379</see>,
/// <see href="https://github.com/ggml-org/llama.cpp/issues/25570">#25570</see>). It also removes
/// the need to poll for memory to come back, which is the source of ollama's
/// "gpu VRAM usage didn't recover within timeout"
/// (<see href="https://github.com/ollama/ollama/issues/4427">#4427</see>).
/// </para>
/// </remarks>
public sealed class ModelScheduler : IAsyncDisposable
{
    private readonly Dictionary<ModelArtifactFormat, IInferenceRuntime> _runtimes;
    private readonly IInferenceRuntime? _default;
    private readonly TimeProvider _time;
    private readonly SemaphoreSlim _admission = new(1, 1);
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly Lock _sync = new();
    private readonly ResidentRegistry _registry = new();
    private readonly FailureTracker _failures = new();
    private readonly WorkerRetirement _retirement;
    private readonly WorkerExpiry _expiry;

    private TaskCompletionSource _idle = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private TaskCompletionSource? _acquisitionsDrained;
    private Task? _shutdownTask;
    private SchedulerLifecycleState _state = SchedulerLifecycleState.Running;
    private int _inFlightAcquisitions;

    /// <summary>Initializes a new instance of the <see cref="ModelScheduler"/> class.</summary>
    /// <param name="runtime">The backend that probes, prices and launches, for every format.</param>
    /// <remarks>
    /// The single-runtime form routes every model to one backend, whatever its format. It is what
    /// the tests and a single-backend deployment use, and it keeps the earlier behaviour exactly.
    /// </remarks>
    public ModelScheduler(IInferenceRuntime runtime)
        : this(runtime, TimeProvider.System)
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelScheduler"/> class.</summary>
    /// <param name="runtime">The backend that probes, prices and launches, for every format.</param>
    /// <param name="timeProvider">Clock and timers, so keep-alive expiry is testable.</param>
    public ModelScheduler(IInferenceRuntime runtime, TimeProvider timeProvider)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(timeProvider);
        _default = runtime;
        _runtimes = [];
        _time = timeProvider;
        _retirement = new WorkerRetirement(_sync, SignalIdle);
        _expiry = new WorkerExpiry(_sync, _time, _registry, _retirement, () => _state == SchedulerLifecycleState.Running, _shutdownCts.Token);
    }

    /// <summary>Initializes a new instance of the <see cref="ModelScheduler"/> class.</summary>
    /// <param name="runtimes">The backend runtime for each on-disk format.</param>
    /// <remarks>
    /// <para>
    /// One scheduler, several backends. The runtime that probes, prices, launches and supervises a
    /// model is chosen from its <see cref="ModelArtifacts.Format"/>, and one resident table spans all
    /// of them so keep-alive, explicit unload and cross-backend eviction stay coherent — a llama.cpp
    /// CUDA worker and an ONNX CUDA worker contend for the same device, and a load of one can evict
    /// the other when the plan proves it frees enough.
    /// </para>
    /// <para>
    /// A worker's reuse and failure keys carry its runtime id, so two backends can never reuse or be
    /// confused for each other's worker even were two models to share an identity.
    /// </para>
    /// </remarks>
    public ModelScheduler(IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes)
        : this(runtimes, TimeProvider.System)
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelScheduler"/> class.</summary>
    /// <param name="runtimes">The backend runtime for each on-disk format.</param>
    /// <param name="timeProvider">Clock and timers, so keep-alive expiry is testable.</param>
    public ModelScheduler(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        TimeProvider timeProvider)
    {
        ArgumentNullException.ThrowIfNull(runtimes);
        ArgumentNullException.ThrowIfNull(timeProvider);
        if (runtimes.Count == 0)
        {
            throw new ArgumentException("At least one runtime must be registered.", nameof(runtimes));
        }

        _runtimes = new Dictionary<ModelArtifactFormat, IInferenceRuntime>(runtimes);
        _default = null;
        _time = timeProvider;
        _retirement = new WorkerRetirement(_sync, SignalIdle);
        _expiry = new WorkerExpiry(_sync, _time, _registry, _retirement, () => _state == SchedulerLifecycleState.Running, _shutdownCts.Token);
    }

    private enum SchedulerLifecycleState
    {
        Running,
        Stopping,
        Stopped,
    }

    /// <summary>What is resident right now, in eviction order.</summary>
    public IReadOnlyList<ResidentModel> Residents
    {
        get
        {
            lock (_sync)
            {
                return _registry.SnapshotResidents();
            }
        }
    }

    /// <summary>
    /// Produces a worker for a model, loading and unloading as required.
    /// </summary>
    /// <param name="model">Identity of the model to serve.</param>
    /// <param name="artifacts">The files the model consists of.</param>
    /// <param name="options">How the model should be loaded.</param>
    /// <param name="cancellationToken">Cancels waiting, loading and the launch.</param>
    /// <returns>A lease the caller disposes when it is finished with the worker.</returns>
    public async Task<ModelLease> AcquireAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentException.ThrowIfNullOrWhiteSpace(artifacts.ModelPath);
        ArgumentNullException.ThrowIfNull(options);

        if (artifacts.Draft is not null && options.Speculation?.DraftModel?.Digest is null
            || options.Speculation?.DraftModel is not null && artifacts.Draft is null)
        {
            throw new ArgumentException("Resolve the draft identity and artifacts together with DraftModelResolver before scheduling.", nameof(options));
        }

        CancellationToken shutdownToken;
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_state != SchedulerLifecycleState.Running, this);
            _inFlightAcquisitions++;
            shutdownToken = _shutdownCts.Token;
        }

        try
        {
            // Check caller cancellation before the fast reuse path so a pre-cancelled request never
            // takes a lease on an already-resident worker.
            cancellationToken.ThrowIfCancellationRequested();

            var frozenOptions = WorkerConfiguration.Freeze(options);
            var runtime = Runtime(artifacts.Format);
            var requestedKey = WorkerKey.Create(runtime.Id, model, frozenOptions);

            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, shutdownToken);
            var linkedToken = linkedCts.Token;

            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ThrowIfStopping();

                // A request for something already loaded never queues behind a load. Making it wait
                // would put the latency of the largest model on every caller of the smallest.
                if (TryLease(requestedKey, frozenOptions.KeepAlive) is { } reused)
                {
                    return reused;
                }

                // Refuse models in crash backoff before queueing, probing hardware, or evicting
                // healthy residents.
                ThrowIfBackingOff(requestedKey, model);

                Task? waitForIdle = null;
                await _admission.WaitAsync(linkedToken).ConfigureAwait(false);
                try
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    ThrowIfStopping();

                    if (TryLease(requestedKey, frozenOptions.KeepAlive) is { } loaded)
                    {
                        return loaded;
                    }

                    ThrowIfBackingOff(requestedKey, model);

                    // Taken before pruning/probing/deciding so a lease released concurrently still wakes us.
                    var idled = CaptureIdleSignal();

                    await _retirement
                        .PruneIdleUnhealthyAsync(_registry, IsRunningLocked, shutdownToken)
                        .ConfigureAwait(false);

                    var hardware = await runtime
                        .ProbeModelHardwareAsync(artifacts, linkedToken)
                        .ConfigureAwait(false);
                    var info = await runtime
                        .InspectModelAsync(artifacts, linkedToken)
                        .ConfigureAwait(false);

                    AdmissionPlan plan;
                    Dictionary<ResidentModel, ResidentEntryId>? snapshotIds = null;
                    if (hardware is null)
                    {
                        // Nothing to budget against. Launching is still the honest attempt: the worker
                        // is the authority on what it can place, and refusing here would refuse every
                        // load on a machine whose backend has not been installed yet.
                        plan = new AdmissionPlan(
                            AdmissionOutcome.Load,
                            Reusable: null,
                            [],
                            FitsAfterPlan: false,
                            $"'{model.Name}' is being loaded without a memory plan: no backend reported any devices.");
                    }
                    else
                    {
                        List<ResidentModel> residents;
                        lock (_sync)
                        {
                            (residents, snapshotIds) = _registry.TakePolicySnapshot();
                        }

                        plan = SchedulerPolicy.Decide(
                            runtime,
                            new SchedulerSnapshot(hardware, residents),
                            model,
                            info,
                            frozenOptions);
                    }

                    if (plan.Outcome == AdmissionOutcome.Wait)
                    {
                        waitForIdle = idled;
                    }
                    else if (plan.Outcome == AdmissionOutcome.Reuse)
                    {
                        if (TryLease(requestedKey, frozenOptions.KeepAlive) is { } matched)
                        {
                            return matched;
                        }

                        continue;
                    }
                    else
                    {
                        if (plan.Evictions.Count > 0
                            && !await _retirement.EvictVictimsAsync(
                                _registry,
                                plan.Evictions,
                                snapshotIds!,
                                IsRunningLocked,
                                this,
                                shutdownToken,
                                linkedToken).ConfigureAwait(false))
                        {
                            // A victim took a request between the decision and the eviction. Recompute.
                            continue;
                        }

                        return await WorkerLauncher.LaunchAndPublishAsync(
                                runtime,
                                requestedKey,
                                model,
                                artifacts,
                                frozenOptions,
                                info,
                                hardware,
                                plan,
                                (failure, remedy) => RecordFailure(requestedKey, model, failure, remedy),
                                (worker, launchedKey, launchedOptions, metrics, updatedPlan) =>
                                    TryPublishAndLease(worker, requestedKey, launchedKey, launchedOptions, metrics, updatedPlan),
                                this,
                                linkedToken)
                            .ConfigureAwait(false);
                    }
                }
                finally
                {
                    _admission.Release();
                }

                if (waitForIdle is not null)
                {
                    // Release the admission gate before awaiting _idle so an unrelated model that
                    // already fits can load without blocking behind this waiter.
                    await waitForIdle.WaitAsync(linkedToken).ConfigureAwait(false);
                }
            }
        }
        finally
        {
            ExitAcquisition();
        }
    }

    /// <summary>
    /// Unloads a resident model, freeing what it holds.
    /// </summary>
    /// <param name="model">Identity of the model to unload.</param>
    /// <param name="cancellationToken">Cancels waiting for a busy worker to finish.</param>
    /// <returns>How many workers were unloaded.</returns>
    /// <remarks>
    /// <para>
    /// Keep-alive already returns memory on its own schedule; this is for the moment somebody wants
    /// it back <em>now</em> — before a game, before a build, before another model. Without it the
    /// only way to free a resident model is to stop the daemon, which is ollama
    /// <see href="https://github.com/ollama/ollama/issues/4077">#4077</see>, whose answer to this day
    /// is a <c>keep_alive: 0</c> request with an empty prompt.
    /// </para>
    /// <para>
    /// A worker serving a request is <em>waited for</em>, never interrupted — the same rule the
    /// eviction path follows (ADR 0004). Unloading is a request to give the memory back, not a
    /// request to abandon somebody's answer half-written.
    /// </para>
    /// <para>
    /// Both purposes of one model are unloaded, because a caller naming a model means the model. A
    /// chat resident and an embedding resident are two workers only because the backend forces them
    /// to be, and that is not a distinction to make somebody spell out to reclaim their own memory.
    /// </para>
    /// </remarks>
    public async ValueTask<int> UnloadAsync(ModelId model, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);

        List<ITimer> timersToDispose;
        List<RetiringEntry> retiring;
        CancellationToken shutdownToken;

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_state != SchedulerLifecycleState.Running, this);
            cancellationToken.ThrowIfCancellationRequested();
            shutdownToken = _shutdownCts.Token;

            var removed = _registry.RemoveMatching(model);
            if (removed.Count == 0)
            {
                return 0;
            }

            (retiring, timersToDispose) = _retirement.RegisterAllLocked(removed);
        }

        // Teardown is now owned by WorkerRetirement: cancelling cancellationToken cancels only
        // this caller's wait, never abandoning the teardown of removed workers.
        _retirement.StartAll(retiring, timersToDispose, shutdownToken);

        foreach (var item in retiring)
        {
            await item.Completion.WaitAsync(cancellationToken).ConfigureAwait(false);
        }

        return retiring.Count;
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync()
    {
        TaskCompletionSource? owner = null;
        Task sharedTask;

        lock (_sync)
        {
            if (_shutdownTask is not null)
            {
                return new ValueTask(_shutdownTask);
            }

            _state = SchedulerLifecycleState.Stopping;
            owner = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _shutdownTask = owner.Task;
            sharedTask = owner.Task;
        }

        _ = ExecuteShutdownAsync(owner);
        return new ValueTask(sharedTask);
    }

    private IInferenceRuntime Runtime(ModelArtifactFormat format)
    {
        if (_runtimes.TryGetValue(format, out var runtime))
        {
            return runtime;
        }

        if (_default is not null)
        {
            return _default;
        }

        throw new ModelLoadException(new InferenceError(
            InferenceErrorKind.ModelLoadFailed,
            $"No backend runtime is registered for {format} models."));
    }

    private async Task ExecuteShutdownAsync(TaskCompletionSource completion)
    {
        try
        {
            await ShutdownCoreAsync().ConfigureAwait(false);
            completion.TrySetResult();
        }
        catch (Exception ex)
        {
            completion.TrySetException(ex);
        }
    }

    private async Task ShutdownCoreAsync()
    {
        await _shutdownCts.CancelAsync().ConfigureAwait(false);
        SignalIdle();

        Task? drainAcquisitions;
        lock (_sync)
        {
            drainAcquisitions = _inFlightAcquisitions > 0
                ? (_acquisitionsDrained ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously)).Task
                : null;
        }

        if (drainAcquisitions is not null)
        {
            await drainAcquisitions.ConfigureAwait(false);
        }

        List<ITimer> timersToDispose;
        List<RetiringEntry> newlyRetiring;
        lock (_sync)
        {
            (newlyRetiring, timersToDispose) = _retirement.RegisterAllLocked(_registry.RemoveAll());
        }

        _retirement.StartAll(newlyRetiring, timersToDispose, _shutdownCts.Token);

        try
        {
            await _retirement.DrainAllAsync().ConfigureAwait(false);
        }
        finally
        {
            lock (_sync)
            {
                _state = SchedulerLifecycleState.Stopped;
            }

            _admission.Dispose();
            _shutdownCts.Dispose();
        }
    }

    private void ThrowIfStopping()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_state != SchedulerLifecycleState.Running, this);
        }
    }

    private void ExitAcquisition()
    {
        TaskCompletionSource? drained = null;
        lock (_sync)
        {
            _inFlightAcquisitions--;
            if (_inFlightAcquisitions == 0 && _state != SchedulerLifecycleState.Running)
            {
                drained = _acquisitionsDrained;
            }
        }

        drained?.TrySetResult();
    }

    private Task CaptureIdleSignal()
    {
        lock (_sync)
        {
            return _idle.Task;
        }
    }

    private void SignalIdle()
    {
        TaskCompletionSource woken;
        lock (_sync)
        {
            woken = _idle;
            _idle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        woken.TrySetResult();
    }

    private ModelLease? TryLease(WorkerKey key, TimeSpan requestedKeepAlive)
    {
        ITimer? timerToDispose = null;
        ModelLease? lease = null;

        lock (_sync)
        {
            if (_state != SchedulerLifecycleState.Running)
            {
                return null;
            }

            var entry = _registry.FindHealthyReusable(key);
            if (entry is null)
            {
                return null;
            }

            // Adopt the newer caller's keep-alive without changing the entry's immutable id.
            entry.KeepAlive = requestedKeepAlive;
            timerToDispose = entry.TakeLease();
            lease = new ModelLease(
                entry.Worker,
                new AdmissionPlan(
                    AdmissionOutcome.Reuse,
                    entry.ToResident(),
                    [],
                    FitsAfterPlan: true,
                    $"'{key.Model.Name}' is already loaded with these options."),
                () => Release(entry));
        }

        timerToDispose?.Dispose();
        return lease;
    }

    private ModelLease? TryPublishAndLease(
        IInferenceWorker worker,
        WorkerKey requestedKey,
        WorkerKey launchedKey,
        ModelLoadOptions launchedOptions,
        WorkerMetrics metrics,
        AdmissionPlan plan)
    {
        lock (_sync)
        {
            if (_state != SchedulerLifecycleState.Running)
            {
                return null;
            }

            _failures.Clear(requestedKey);
            if (!launchedKey.Equals(requestedKey))
            {
                _failures.Clear(launchedKey);
            }

            var entry = _registry.Add(
                worker,
                launchedKey,
                launchedOptions,
                metrics.DeviceMemoryBytes,
                metrics.DeviceMemoryKnown,
                _time.GetUtcNow());

            entry.KeepAlive = launchedOptions.KeepAlive;
            _ = entry.TakeLease();
            return new ModelLease(entry.Worker, plan, () => Release(entry));
        }
    }

    private void Release(ResidentEntry entry)
    {
        TaskCompletionSource woken;
        TaskCompletionSource? drained = null;
        var shouldArmExpiry = false;
        var expiryGeneration = 0L;
        DateTimeOffset expiresAt = default;
        var now = _time.GetUtcNow();

        lock (_sync)
        {
            entry.Leases--;
            entry.LastUsed = now;

            if (entry.Leases <= 0)
            {
                drained = entry.DetachDrained();
                if (_state == SchedulerLifecycleState.Running
                    && _registry.Contains(entry.Id)
                    && entry.KeepAlive >= TimeSpan.Zero)
                {
                    shouldArmExpiry = true;
                    expiryGeneration = entry.NextExpiryGeneration();
                    expiresAt = WorkerExpiry.ComputeExpiryTime(now, entry.KeepAlive);
                    entry.ExpiresAt = expiresAt;
                }
            }

            woken = _idle;
            _idle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        // Complete lease-drain and idle notifications unconditionally before timer scheduling so
        // a failing TimeProvider can never corrupt accounting or stall waiters.
        drained?.TrySetResult();
        woken.TrySetResult();

        if (shouldArmExpiry)
        {
            _expiry.Arm(entry, expiryGeneration, expiresAt);
        }
    }

    private bool IsRunningLocked() => _state == SchedulerLifecycleState.Running;

    private void ThrowIfBackingOff(WorkerKey key, ModelId model)
    {
        lock (_sync)
        {
            _failures.ThrowIfBackingOff(key, model, _time.GetUtcNow());
        }
    }

    private ModelLoadException RecordFailure(
        WorkerKey key,
        ModelId model,
        Exception failure,
        FitRemedy? remedy)
    {
        lock (_sync)
        {
            return _failures.RecordFailure(key, model, failure, remedy, _time.GetUtcNow());
        }
    }
}
