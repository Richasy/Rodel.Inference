using System.Globalization;

namespace Rodel.Inference.Core;

/// <summary>
/// Raised when a model could not be produced for a request, or failed while serving one.
/// </summary>
/// <remarks>
/// One type rather than two. A caller cannot act differently on "the worker never started" and "the
/// worker stopped part-way", and both carry the same <see cref="Error"/>, which says precisely what
/// happened. A second exception distinguished by nothing anyone branches on is a second thing to
/// document and catch.
/// </remarks>
public sealed class ModelLoadException : InvalidOperationException
{
    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="error">The classified failure.</param>
    public ModelLoadException(InferenceError error)
        : this(error, null)
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="error">The classified failure.</param>
    /// <param name="innerException">The failure that caused it, when there was one.</param>
    /// <remarks>
    /// Two overloads rather than one with a defaulted argument. An optional parameter on a type
    /// that also carries wider overloads is <c>RS0027</c>: the default is baked into every caller's
    /// compiled code, so adding a parameter later silently gives already-compiled callers a
    /// different overload from recompiled ones. The BCL's exception constructors avoid optional
    /// parameters for the same reason.
    /// </remarks>
    public ModelLoadException(InferenceError error, Exception? innerException)
        : base(error?.Message, innerException)
        => Error = error ?? throw new ArgumentNullException(nameof(error));

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    public ModelLoadException()
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, "The model could not be loaded."))
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="message">The failure description.</param>
    public ModelLoadException(string message)
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, message))
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="message">The failure description.</param>
    /// <param name="innerException">The failure that caused it.</param>
    public ModelLoadException(string message, Exception innerException)
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, message), innerException)
    {
    }

    /// <summary>The classified failure, so a protocol adapter can map it to a status code.</summary>
    public InferenceError Error { get; }
}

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
    private readonly Lock _sync = new();
    private readonly List<WorkerEntry> _entries = [];
    private readonly Dictionary<string, FailureRecord> _failures = new(StringComparer.Ordinal);
    private TaskCompletionSource _idle = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool _disposed;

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
        _runtimes = new Dictionary<ModelArtifactFormat, IInferenceRuntime>();
        _time = timeProvider;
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
    }

    /// <summary>
    /// The backend runtime that serves a given on-disk format.
    /// </summary>
    /// <param name="format">The artifacts' format.</param>
    /// <returns>The runtime for that format.</returns>
    /// <exception cref="ModelLoadException">No runtime is registered for the format.</exception>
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

    /// <summary>What is resident right now, in eviction order.</summary>
    public IReadOnlyList<ResidentModel> Residents
    {
        get
        {
            lock (_sync)
            {
                return Snapshot();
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
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (artifacts.Draft is not null && options.Speculation?.DraftModel?.Digest is null
            || options.Speculation?.DraftModel is not null && artifacts.Draft is null)
            throw new ArgumentException("Resolve the draft identity and artifacts together with DraftModelResolver before scheduling.", nameof(options));

        var runtime = Runtime(artifacts.Format);

        // A request for something already loaded never queues behind a load. Making it wait would
        // put the latency of the largest model on every caller of the smallest.
        if (TryLease(model, options, runtime.Id) is { } reused)
        {
            return reused;
        }

        await _admission.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();

                if (TryLease(model, options, runtime.Id) is { } loaded)
                {
                    return loaded;
                }

                // Taken before the decision, so a lease released while deciding still wakes us.
                Task idled;
                lock (_sync)
                {
                    idled = _idle.Task;
                }

                // A worker whose process has exited holds no memory and can serve nothing. Leaving
                // it in the table would both offer it for reuse and credit an eviction with memory
                // the machine already has back.
                await PruneAsync().ConfigureAwait(false);

                var hardware = await runtime
                    .ProbeModelHardwareAsync(artifacts, cancellationToken)
                    .ConfigureAwait(false);
                var info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);

                AdmissionPlan plan;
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
                        residents = Snapshot();
                    }

                    plan = SchedulerPolicy.Decide(
                        runtime,
                        new SchedulerSnapshot(hardware, residents),
                        model,
                        info,
                        options);
                }

                if (plan.Outcome == AdmissionOutcome.Wait)
                {
                    await idled.WaitAsync(cancellationToken).ConfigureAwait(false);
                    continue;
                }

                if (!await EvictAllAsync(plan.Evictions).ConfigureAwait(false))
                {
                    // A victim took a request between the decision and the eviction. The plan is
                    // stale rather than wrong; decide again against what is true now.
                    continue;
                }

                return await LoadAsync(runtime, model, artifacts, options, info, hardware, plan, cancellationToken)
                    .ConfigureAwait(false);
            }
        }
        finally
        {
            _admission.Release();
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
        ObjectDisposedException.ThrowIf(_disposed, this);

        List<WorkerEntry> unloading;
        lock (_sync)
        {
            unloading = [.. _entries.Where(entry => entry.Model.Equals(model))];
            foreach (var entry in unloading)
            {
                _entries.Remove(entry);
                entry.CancelExpiry();
            }
        }

        // Removed from the table before the wait, so nothing new leases them while we drain. A
        // request already in flight keeps its own reference through its lease and finishes normally.
        foreach (var entry in unloading)
        {
            while (true)
            {
                Task idled;
                lock (_sync)
                {
                    if (entry.Leases <= 0)
                    {
                        break;
                    }

                    // Taken inside the lock, so a lease released while we look still wakes us.
                    idled = _idle.Task;
                }

                await idled.WaitAsync(cancellationToken).ConfigureAwait(false);
            }

            await entry.UnloadAsync().ConfigureAwait(false);
        }

        return unloading.Count;
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        List<WorkerEntry> entries;
        lock (_sync)
        {
            entries = [.. _entries];
            _entries.Clear();
        }

        foreach (var entry in entries)
        {
            await entry.UnloadAsync().ConfigureAwait(false);
        }

        _admission.Dispose();
    }

    private ModelLease? TryLease(ModelId model, ModelLoadOptions options, string runtimeId)
    {
        lock (_sync)
        {
            foreach (var entry in _entries)
            {
                if (entry.RuntimeId != runtimeId
                    || entry.Model != model
                    || !SchedulerPolicy.CanReuse(entry.LoadOptions, options, out _))
                {
                    continue;
                }

                if (!entry.Worker.IsHealthy)
                {
                    continue;
                }

                // The request may have asked to hold the model for longer or shorter than the load
                // that produced it. That is a scheduler-side property and needs no restart, so it
                // is simply adopted.
                entry.KeepAlive = options.KeepAlive;
                return Take(entry, new AdmissionPlan(
                    AdmissionOutcome.Reuse,
                    entry.ToResident(),
                    [],
                    FitsAfterPlan: true,
                    $"'{model.Name}' is already loaded with these options."));
            }
        }

        return null;
    }

    private ModelLease Take(WorkerEntry entry, AdmissionPlan plan)
    {
        entry.Leases++;
        entry.CancelExpiry();
        return new ModelLease(entry.Worker, plan, () => Release(entry));
    }

    private void Release(WorkerEntry entry)
    {
        TaskCompletionSource woken;
        lock (_sync)
        {
            entry.Leases--;
            entry.LastUsed = _time.GetUtcNow();
            if (entry.Leases <= 0)
            {
                ArmExpiry(entry);
            }

            woken = _idle;
            _idle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        woken.TrySetResult();
    }

    /// <summary>
    /// Starts the countdown after which an idle worker is unloaded.
    /// </summary>
    /// <remarks>
    /// A negative keep-alive pins the model: it stays until something needs its memory. Zero
    /// unloads it the moment it goes idle. Both are what users of ollama's <c>keep_alive</c> already
    /// expect, and a timer of zero expresses "immediately" without a second mechanism to test.
    /// </remarks>
    private void ArmExpiry(WorkerEntry entry)
    {
        entry.CancelExpiry();
        if (entry.KeepAlive < TimeSpan.Zero)
        {
            return;
        }

        var due = entry.KeepAlive > TimeSpan.Zero ? entry.KeepAlive : TimeSpan.Zero;
        entry.Expiry = _time.CreateTimer(
            static state => _ = ((ModelScheduler)((object[])state!)[0]).ExpireAsync((WorkerEntry)((object[])state!)[1]),
            new object[] { this, entry },
            due,
            Timeout.InfiniteTimeSpan);
    }

    private async Task ExpireAsync(WorkerEntry entry)
    {
        lock (_sync)
        {
            // A request arrived while the timer was running. Residency wins over the clock.
            if (entry.Leases > 0 || !_entries.Remove(entry))
            {
                return;
            }
        }

        await entry.UnloadAsync().ConfigureAwait(false);
    }

    private async Task<bool> EvictAllAsync(IReadOnlyList<ResidentModel> victims)
    {
        foreach (var victim in victims)
        {
            WorkerEntry? entry;
            lock (_sync)
            {
                entry = _entries.FirstOrDefault(candidate =>
                    candidate.Model == victim.Model
                    && candidate.RuntimeId == victim.Backend
                    && candidate.LoadOptions == victim.LoadOptions);

                if (entry is null)
                {
                    // Already gone, by expiry or by another eviction. Nothing to undo.
                    continue;
                }

                if (entry.Leases > 0)
                {
                    return false;
                }

                _entries.Remove(entry);
            }

            // Awaited: the process must be gone before its memory is counted as available, and
            // process exit is what actually returns a device context.
            await entry.UnloadAsync().ConfigureAwait(false);
        }

        return true;
    }

    private async Task PruneAsync()
    {
        List<WorkerEntry> dead;
        lock (_sync)
        {
            dead = [.. _entries.Where(entry => entry.Leases <= 0 && !entry.Worker.IsHealthy)];
            foreach (var entry in dead)
            {
                _entries.Remove(entry);
            }
        }

        foreach (var entry in dead)
        {
            await entry.UnloadAsync().ConfigureAwait(false);
        }
    }
    private async Task<ModelLease> LoadAsync(
        IInferenceRuntime runtime,
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        ModelInfo info,
        HardwareProfile? hardware,
        AdmissionPlan plan,
        CancellationToken cancellationToken)
    {
        var key = FailureKey(runtime.Id, model, options);
        ThrowIfBackingOff(key, model);

        IInferenceWorker worker;
        var launched = options;
        try
        {
            worker = await runtime.StartWorkerAsync(model, artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ArgumentException invalid)
        {
            throw new ModelLoadException(new InferenceError(InferenceErrorKind.InvalidRequest, invalid.Message), invalid);
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            var remedy = hardware is not null && CanDegrade(options)
                ? ModelFitPlanner.NextStepDown(runtime, info, options, hardware)
                : null;

            if (remedy is null)
            {
                throw RecordAndDescribe(key, model, failure, remedy: null);
            }

            try
            {
                worker = await runtime
                    .StartWorkerAsync(model, artifacts, remedy.Options, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (Exception retried) when (retried is not OperationCanceledException)
            {
                throw RecordAndDescribe(key, model, retried, remedy);
            }

            launched = remedy.Options;
            plan = plan with
            {
                Explanation = plan.Explanation
                    + $" '{model.Name}' did not start as asked, so it was retried with {remedy.Summary}"
                    + $" ({remedy.Cost}).",
            };
        }

        lock (_sync)
        {
            _failures.Remove(key);
        }

        var metrics = await worker.CollectMetricsAsync(cancellationToken).ConfigureAwait(false);
        var entry = new WorkerEntry(
            worker,
            runtime.Id,
            model,
            launched,
            metrics.DeviceMemoryBytes,
            metrics.DeviceMemoryKnown,
            _time.GetUtcNow())
        {
            KeepAlive = launched.KeepAlive,
        };

        lock (_sync)
        {
            _entries.Add(entry);
            return Take(entry, plan);
        }
    }

    /// <summary>
    /// Whether a failed launch is worth retrying with one setting reduced.
    /// </summary>
    /// <remarks>
    /// Only when the caller pinned something. `llama-server` fits unset parameters itself, and it
    /// refuses to touch one the user set — it aborts fitting outright on an explicit
    /// <c>n_gpu_layers</c> or <c>tensor_split</c>, and only reduces context when <c>--ctx-size</c>
    /// was left off (`fit.cpp`). So where nothing was pinned upstream has already fitted this load
    /// with a view of the model we do not have, and stepping down from here would be a worse guess
    /// dressed as a better one. Where something was pinned, upstream did nothing at all, and this
    /// is the only fitting there is.
    /// </remarks>
    private static bool CanDegrade(ModelLoadOptions options)
        => options.ContextLength is not null || options.GpuLayers is not null;

    private static string FailureKey(string runtimeId, ModelId model, ModelLoadOptions options)
        => string.Create(
            CultureInfo.InvariantCulture,
            $"{runtimeId}|{model}|{options.Purpose}|{options.ContextLength}|{options.ParallelSequences}|{options.GpuLayers}|{options.BatchSize}|{options.KvCacheType}|{options.Speculation}|{options.MoeExpertCache}|{string.Join(',', options.DeviceIds)}");

    private void ThrowIfBackingOff(string key, ModelId model)
    {
        lock (_sync)
        {
            if (!_failures.TryGetValue(key, out var record))
            {
                return;
            }

            var remaining = record.RetryAfter - _time.GetUtcNow();
            if (remaining <= TimeSpan.Zero)
            {
                return;
            }

            throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.ModelLoadFailed,
                $"'{model.Name}' failed to start {record.Failures} time(s) in a row; "
                    + $"not retrying for another {remaining.TotalSeconds:F0}s.",
                record.Detail));
        }
    }

    private ModelLoadException RecordAndDescribe(
        string key,
        ModelId model,
        Exception failure,
        FitRemedy? remedy)
    {
        int failures;
        lock (_sync)
        {
            failures = _failures.TryGetValue(key, out var previous) ? previous.Failures + 1 : 1;
            _failures[key] = new FailureRecord(
                failures,
                _time.GetUtcNow() + CrashBackoff.Delay(failures),
                failure.Message);
        }

        var message = remedy is null
            ? $"'{model.Name}' failed to start."
            : $"'{model.Name}' failed to start, and failed again with {remedy.Summary}.";

        return new ModelLoadException(
            new InferenceError(InferenceErrorKind.ModelLoadFailed, message, failure.Message),
            failure);
    }

    private List<ResidentModel> Snapshot()
    {
        var residents = new List<ResidentModel>(_entries.Count);
        foreach (var entry in _entries)
        {
            // A worker whose process has exited is not resident. It holds no memory, so crediting
            // an eviction with its footprint would invent capacity, and offering it for reuse would
            // report "already loaded" about something that is gone.
            if (entry.Worker.IsHealthy)
            {
                residents.Add(entry.ToResident());
            }
        }

        return residents;
    }

    private sealed record FailureRecord(int Failures, DateTimeOffset RetryAfter, string Detail);

    private sealed class WorkerEntry(
        IInferenceWorker worker,
        string runtimeId,
        ModelId model,
        ModelLoadOptions loadOptions,
        IReadOnlyDictionary<string, ulong> deviceMemoryBytes,
        bool deviceMemoryKnown,
        DateTimeOffset loadedAt)
    {
        public IInferenceWorker Worker { get; } = worker;

        public string RuntimeId { get; } = runtimeId;

        public ModelId Model { get; } = model;

        public ModelLoadOptions LoadOptions { get; } = loadOptions;

        public IReadOnlyDictionary<string, ulong> DeviceMemoryBytes { get; } = deviceMemoryBytes;

        public bool DeviceMemoryKnown { get; } = deviceMemoryKnown;

        public int Leases { get; set; }

        public DateTimeOffset LastUsed { get; set; } = loadedAt;

        public TimeSpan KeepAlive { get; set; } = loadOptions.KeepAlive;

        public ITimer? Expiry { get; set; }

        public ResidentModel ToResident()
            => new(Model, LoadOptions with { KeepAlive = KeepAlive }, DeviceMemoryBytes, Leases, LastUsed, DeviceMemoryKnown)
            {
                Backend = RuntimeId,
            };

        public void CancelExpiry()
        {
            Expiry?.Dispose();
            Expiry = null;
        }

        public async ValueTask UnloadAsync()
        {
            CancelExpiry();
            await Worker.DisposeAsync().ConfigureAwait(false);
        }
    }
}
