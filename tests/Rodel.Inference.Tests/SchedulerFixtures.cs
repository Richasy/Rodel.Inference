// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// A runtime whose whole memory model is "a model of N bytes fits on a device with N bytes free".
/// </summary>
/// <remarks>
/// Deliberately not the real estimator. Scheduling defects are decision defects — the wrong victim,
/// an interrupted request, a reload that should have been a reuse — and asserting them against real
/// KV-cache arithmetic would mean every scheduling test also depended on the estimator's
/// coefficients. Here a model's size is stated and the fit follows from it, so a failing test names
/// the scheduler.
/// </remarks>
internal sealed class ScriptedRuntime : IInferenceRuntime
{
    private readonly Dictionary<string, ModelInfo> _models = new(StringComparer.Ordinal);
    private readonly List<FakeWorker> _launched = [];
    private readonly Queue<Exception> _launchFailures = new();
    private int _probeCalls;

    public string Id { get; init; } = "scripted";

    public HardwareProfile? Hardware { get; set; } = SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib);

    /// <summary>Whether a launched worker reports its device footprint as measured.</summary>
    public bool DeviceMemoryKnown { get; set; } = true;

    /// <summary>How many times hardware probing was invoked.</summary>
    public int ProbeCalls => Volatile.Read(ref _probeCalls);

    /// <summary>Every worker this runtime has been asked to start, in order.</summary>
    public IReadOnlyList<FakeWorker> Launched => _launched;

    /// <summary>Load options each launch was attempted with, failures included.</summary>
    public List<ModelLoadOptions> Attempts { get; } = [];

    /// <summary>Device bytes a launched worker reports occupying. Defaults to the model's size.</summary>
    public Func<ModelInfo, ModelLoadOptions, IReadOnlyDictionary<string, ulong>>? Measure { get; set; }

    /// <summary>Optional hook invoked during <see cref="EstimateMemory"/> for deterministic test synchronization.</summary>
    public Action<ModelInfo, ModelLoadOptions, HardwareProfile>? OnEstimate { get; set; }

    /// <summary>Optional async hook invoked before a worker is constructed in <see cref="StartWorkerAsync"/>.</summary>
    public Func<ModelId, ModelLoadOptions, CancellationToken, ValueTask>? BeforeStartWorkerAsync { get; set; }

    /// <summary>Optional async hook invoked inside <see cref="FakeWorker.CollectMetricsAsync"/>.</summary>
    public Func<FakeWorker, CancellationToken, ValueTask>? OnCollectMetricsAsync { get; set; }

    /// <summary>Optional async hook invoked inside <see cref="FakeWorker.DisposeAsync"/>.</summary>
    public Func<FakeWorker, ValueTask>? OnDisposeWorkerAsync { get; set; }

    public void Register(string path, ModelInfo info) => _models[path] = info;

    /// <summary>Makes the next launch throw, once.</summary>
    public void FailNextLaunch(string message = "out of memory")
        => _launchFailures.Enqueue(new InvalidOperationException(message));

    public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
    {
        Interlocked.Increment(ref _probeCalls);
        return ValueTask.FromResult(Hardware);
    }

    public ValueTask<ModelInfo> InspectModelAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default)
        => ValueTask.FromResult(_models[artifacts.ModelPath]);

    /// <summary>
    /// When false, every estimate is returned as an incomplete lower bound (a term the backend
    /// could not price), which the scheduler and fit planner must refuse to act on.
    /// </summary>
    public bool CompleteEstimates { get; set; } = true;

    public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(hardware);

        OnEstimate?.Invoke(model, options, hardware);

        var needed = model.FileSizeBytes;
        var fits = hardware.Devices.Any(device => device.FreeMemoryBytes >= needed);
        return new MemoryEstimate(
            needed,
            KvCacheBytes: 0,
            ComputeBufferBytes: 0,
            DeviceBytes: fits ? needed : 0,
            HostBytes: fits ? 0 : needed,
            GpuLayers: fits ? model.BlockCount : 0)
        {
            IsComplete = CompleteEstimates,
        };
    }

    public async ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default)
    {
        Attempts.Add(options);

        if (BeforeStartWorkerAsync is not null)
        {
            await BeforeStartWorkerAsync(model, options, cancellationToken).ConfigureAwait(false);
        }

        if (_launchFailures.Count > 0)
        {
            throw _launchFailures.Dequeue();
        }

        var info = _models[artifacts.ModelPath];
        var firstDevice = Hardware is { Devices.Count: > 0 } profile ? profile.Devices[0].Id : "CUDA0";
        var measured = Measure?.Invoke(info, options)
            ?? new Dictionary<string, ulong>(StringComparer.Ordinal)
            {
                [firstDevice] = info.FileSizeBytes,
            };

        var worker = new FakeWorker(model, options, measured, DeviceMemoryKnown, OnCollectMetricsAsync, OnDisposeWorkerAsync);
        _launched.Add(worker);
        return worker;
    }
}

/// <summary>A worker that serves nothing and records that it was torn down.</summary>
internal sealed class FakeWorker : IInferenceWorker
{
    private readonly TaskCompletionSource _disposeStarted = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource _disposed = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly IReadOnlyDictionary<string, ulong> _deviceMemory;
    private readonly bool _deviceMemoryKnown;
    private readonly Func<FakeWorker, CancellationToken, ValueTask>? _onCollectMetrics;
    private readonly Func<FakeWorker, ValueTask>? _onDispose;
    private int _disposeCount;

    public FakeWorker(
        ModelId model,
        ModelLoadOptions loadOptions,
        IReadOnlyDictionary<string, ulong> deviceMemory,
        bool deviceMemoryKnown = true,
        Func<FakeWorker, CancellationToken, ValueTask>? onCollectMetrics = null,
        Func<FakeWorker, ValueTask>? onDispose = null)
    {
        Model = model;
        LoadOptions = loadOptions;
        _deviceMemory = deviceMemory;
        _deviceMemoryKnown = deviceMemoryKnown;
        _onCollectMetrics = onCollectMetrics;
        _onDispose = onDispose;
    }

    public ModelId Model { get; }

    public ModelLoadOptions LoadOptions { get; }

    public bool IsHealthy { get; set; } = true;

    /// <summary>How many times <see cref="DisposeAsync"/> was entered.</summary>
    public int DisposeCount => Volatile.Read(ref _disposeCount);

    /// <summary>Completes as soon as <see cref="DisposeAsync"/> begins.</summary>
    public Task DisposeStarted => _disposeStarted.Task;

    /// <summary>Completes when the scheduler tears this worker down.</summary>
    public Task Disposed => _disposed.Task;

    public IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        CancellationToken cancellationToken = default)
        => throw new NotSupportedException();

    /// <summary>Returns one vector per input, each holding the input's length.</summary>
    /// <remarks>
    /// Deterministic and trivially checkable: a test asserting the round trip through base64 needs
    /// values it can predict, not values that look like embeddings.
    /// </remarks>
    public ValueTask<EmbeddingResult> EmbedAsync(
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        var vectors = new ReadOnlyMemory<float>[request.Inputs.Count];
        for (var index = 0; index < request.Inputs.Count; index++)
        {
            vectors[index] = new float[] { request.Inputs[index].Length, index };
        }

        return ValueTask.FromResult(new EmbeddingResult(vectors, new InferenceUsage(request.Inputs.Count, 0)));
    }

    /// <summary>Scores each document by its length, so a test can predict the ordering.</summary>
    /// <remarks>
    /// Deterministic on purpose: a test asserting that results come back sorted needs values it can
    /// predict, not values that look like relevance.
    /// </remarks>
    public ValueTask<RerankResult> RerankAsync(
        RerankRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        var scored = request.Documents
            .Select((document, index) => new RerankedDocument(index, document.Length))
            .OrderByDescending(document => document.Score)
            .ToList();

        return ValueTask.FromResult(new RerankResult(
            scored,
            new InferenceUsage(request.Documents.Count, 0)));
    }

    public async ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
    {
        if (_onCollectMetrics is not null)
        {
            await _onCollectMetrics(this, cancellationToken).ConfigureAwait(false);
        }

        return new WorkerMetrics(0, _deviceMemory, 0, DateTimeOffset.UnixEpoch, _deviceMemoryKnown);
    }

    public async ValueTask DisposeAsync()
    {
        Interlocked.Increment(ref _disposeCount);
        IsHealthy = false;
        _disposeStarted.TrySetResult();

        if (_onDispose is not null)
        {
            await _onDispose(this).ConfigureAwait(false);
        }

        _disposed.TrySetResult();
    }
}

/// <summary>
/// A clock that only moves when a test moves it.
/// </summary>
/// <remarks>
/// Keep-alive expiry is the one part of the scheduler that is about time, and testing it against a
/// real clock means sleeping. ollama's scheduler tests contain six <c>time.Sleep</c> calls for
/// exactly this reason and are flaky under load. Timers fire on the thread pool here, as the system
/// provider's do, so the code under test cannot accidentally depend on being called back inline.
/// </remarks>
internal sealed class TestTimeProvider : TimeProvider
{
    private readonly Lock _sync = new();
    private readonly List<TestTimer> _timers = [];
    private DateTimeOffset _now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public override DateTimeOffset GetUtcNow()
    {
        lock (_sync)
        {
            return _now;
        }
    }

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        var timer = new TestTimer(this, callback, state);
        lock (_sync)
        {
            timer.DueAt = _now + (dueTime < TimeSpan.Zero ? TimeSpan.MaxValue : dueTime);
            _timers.Add(timer);
        }

        Fire();
        return timer;
    }

    /// <summary>Moves the clock and runs anything that has come due.</summary>
    public void Advance(TimeSpan by)
    {
        lock (_sync)
        {
            _now += by;
        }

        Fire();
    }

    internal void Remove(TestTimer timer)
    {
        lock (_sync)
        {
            _timers.Remove(timer);
        }
    }

    private void Fire()
    {
        List<TestTimer> due;
        lock (_sync)
        {
            due = [.. _timers.Where(timer => timer.DueAt <= _now)];
            foreach (var timer in due)
            {
                _timers.Remove(timer);
            }
        }

        foreach (var timer in due)
        {
            timer.Fire();
        }
    }

    internal sealed class TestTimer(TestTimeProvider owner, TimerCallback callback, object? state) : ITimer
    {
        public DateTimeOffset DueAt { get; set; }

        public bool Change(TimeSpan dueTime, TimeSpan period) => true;

        public void Fire() => _ = Task.Run(() => callback(state));

        public void Dispose() => owner.Remove(this);

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }
    }
}

/// <summary>
/// A controllable clock whose timers never fire automatically, allowing tests to inspect exact
/// timer due-times and trigger stale or delayed timer callbacks deterministically.
/// </summary>
internal sealed class ManualTimerTimeProvider : TimeProvider
{
    private readonly Lock _sync = new();
    private DateTimeOffset _now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public List<ScheduledTimer> Timers { get; } = [];

    public override DateTimeOffset GetUtcNow()
    {
        lock (_sync)
        {
            return _now;
        }
    }

    public void Advance(TimeSpan by)
    {
        lock (_sync)
        {
            _now += by;
        }
    }

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        var timer = new ScheduledTimer(callback, state, dueTime);
        lock (_sync)
        {
            Timers.Add(timer);
        }

        return timer;
    }

    internal sealed class ScheduledTimer(TimerCallback callback, object? state, TimeSpan dueTime) : ITimer
    {
        public TimeSpan DueTime { get; } = dueTime;

        public bool IsDisposed { get; private set; }

        public void Fire() => callback(state);

        public bool Change(TimeSpan dueTime, TimeSpan period) => true;

        public void Dispose() => IsDisposed = true;

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }
    }
}

/// <summary>A clock whose timer creation always fails, for verifying lease-release resilience.</summary>
internal sealed class ThrowingTimerTimeProvider : TimeProvider
{
    public override DateTimeOffset GetUtcNow() => new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        => throw new InvalidOperationException("Simulated timer creation failure.");
}

/// <summary>Scripted machines and models for scheduling tests.</summary>
internal static class SchedulerFixtures
{
    public const ulong Gib = 1024UL * 1024 * 1024;

    public static ModelInfo Model(ulong sizeBytes) => new(
        "llama",
        "Q4_K_M",
        7_000_000_000,
        8192,
        ModelCapabilities.Chat,
        sizeBytes,
        32,
        4096,
        (128 + 128) * 8 * 32,
        0,
        0,
        128,
        128,
        8,
        32,
        0,
        0);

    public static HardwareProfile Gpu(ulong freeBytes, ulong totalBytes = 0, string id = "CUDA0") => new(
        [new DeviceInfo(id, "Test GPU", "cuda", totalBytes == 0 ? freeBytes : totalBytes, freeBytes, false)],
        64 * Gib,
        32 * Gib,
        "win-cuda-13.3-x64");

    public static HardwareProfile TwoGpus(
        ulong firstFree,
        ulong secondFree,
        ulong totalEach = 24 * Gib) => new(
        [
            new DeviceInfo("CUDA0", "Test GPU 0", "cuda", totalEach, firstFree, false),
            new DeviceInfo("CUDA1", "Test GPU 1", "cuda", totalEach, secondFree, false),
        ],
        64 * Gib,
        32 * Gib,
        "win-cuda-13.3-x64");

    public static ModelId Id(string name) => new() { Name = name, Digest = null };

    /// <summary>A resident model described entirely by the fields the policy orders on.</summary>
    public static ResidentModel Resident(
        string name,
        ulong deviceBytes,
        TimeSpan? keepAlive = null,
        int activeLeases = 0,
        int lastUsedMinute = 0,
        string device = "CUDA0",
        bool deviceMemoryKnown = true) => new(
            Id(name),
            new ModelLoadOptions { KeepAlive = keepAlive ?? TimeSpan.FromMinutes(5) },
            new Dictionary<string, ulong>(StringComparer.Ordinal) { [device] = deviceBytes },
            activeLeases,
            new DateTimeOffset(2026, 1, 1, 0, lastUsedMinute, 0, TimeSpan.Zero),
            deviceMemoryKnown);
}
