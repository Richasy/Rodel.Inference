namespace Rodel.Inference;

/// <summary>
/// Options that determine how a model is loaded, and therefore what a worker can serve without
/// being restarted.
/// </summary>
/// <remarks>
/// These are separated from per-request parameters on purpose: changing any value here requires
/// tearing down and relaunching the worker, whereas sampling settings do not. The one exception is
/// <see cref="KeepAlive"/>, which no worker ever sees — it is how long the scheduler holds the
/// worker, not how the worker was built, so it is excluded from the reuse comparison and simply
/// adopted from the newest request.
/// </remarks>
public sealed record ModelLoadOptions
{
    /// <summary>Context length in tokens. Null lets the runtime derive it from the model.</summary>
    /// <remarks>
    /// This is the <em>total</em> cache, matching <c>llama-server --ctx-size</c>, not a per-sequence
    /// budget. With <see cref="ParallelSequences"/> above one the engine divides it among slots, so
    /// eight slots at 40960 give each sequence 5120 tokens of one allocation rather than allocating
    /// eight caches. Reducing concurrency therefore buys per-sequence context, never memory.
    /// </remarks>
    public int? ContextLength { get; init; }

    /// <summary>Number of sequences the worker may decode concurrently.</summary>
    public int ParallelSequences { get; init; } = 1;

    /// <summary>
    /// Layers to offload to accelerators. Null means the runtime decides; zero forces CPU-only.
    /// </summary>
    public int? GpuLayers { get; init; }

    /// <summary>Logical batch size. Null lets the runtime decide.</summary>
    public int? BatchSize { get; init; }

    /// <summary>
    /// How the key/value cache is stored. Quantizing it is the cheapest way to buy context length
    /// back on a device that cannot hold the cache at full width.
    /// </summary>
    public KvCacheType KvCacheType { get; init; } = KvCacheType.F16;

    /// <summary>Devices the model may be placed on. Empty means the scheduler chooses.</summary>
    public IReadOnlyList<string> DeviceIds { get; init; } = [];

    /// <summary>How long an idle worker stays resident before it is unloaded.</summary>
    /// <remarks>
    /// Zero unloads the worker as soon as its last request finishes; a negative value holds it until
    /// something needs its memory. A worker that is serving a request is never unloaded by this.
    /// </remarks>
    public TimeSpan KeepAlive { get; init; } = TimeSpan.FromMinutes(5);
}

/// <summary>A worker process that has one model loaded and is ready to serve requests.</summary>
/// <remarks>
/// A worker owns exactly one model. That constraint is what makes a crash recoverable: the
/// supervisor can terminate and relaunch the process tree without disturbing other loaded models.
/// </remarks>
public interface IInferenceWorker : IAsyncDisposable
{
    /// <summary>The model this worker serves.</summary>
    ModelId Model { get; }

    /// <summary>The load options this worker was started with.</summary>
    ModelLoadOptions LoadOptions { get; }

    /// <summary>Whether the worker is currently able to accept requests.</summary>
    bool IsHealthy { get; }

    /// <summary>
    /// Runs one request, yielding the canonical event stream.
    /// </summary>
    /// <remarks>
    /// Cancelling <paramref name="cancellationToken"/> must reach the worker promptly and stop
    /// token generation, not merely abandon the local enumerator: an abandoned generation keeps
    /// occupying a slot and burning compute.
    /// </remarks>
    IAsyncEnumerable<InferenceEvent> InferAsync(
        InferenceRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>Collects point-in-time metrics, including the memory the worker actually occupies.</summary>
    ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default);
}

/// <summary>Observed state of a running worker.</summary>
/// <param name="ResidentMemoryBytes">Host memory the worker process occupies.</param>
/// <param name="DeviceMemoryBytes">Device memory per device id, as measured after load.</param>
/// <param name="ActiveRequests">Requests currently being served.</param>
/// <param name="IdleSince">When the worker last finished a request, or null if it is busy.</param>
public sealed record WorkerMetrics(
    ulong ResidentMemoryBytes,
    IReadOnlyDictionary<string, ulong> DeviceMemoryBytes,
    int ActiveRequests,
    DateTimeOffset? IdleSince);
