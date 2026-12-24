// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>How a multimodal projector (<c>mmproj</c>) is placed when the model carries one.</summary>
public enum ProjectorMode
{
    /// <summary>Load the projector alongside the model on the accelerator, matching upstream's default.</summary>
    Default,

    /// <summary>Keep multimodal input enabled, but hold the projector in host memory (<c>--no-mmproj-offload</c>).</summary>
    Host,

    /// <summary>Do not load the projector; the worker runs text-only and rejects image/audio input.</summary>
    Disabled,
}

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

    /// <summary>Speculative decoding, or null to leave it disabled.</summary>
    public SpeculationOptions? Speculation { get; init; }

    /// <summary>CPU expert placement and GPU caching, or null to use normal model placement.</summary>
    public MoeExpertCacheOptions? MoeExpertCache { get; init; }

    /// <summary>How the companion multimodal projector is placed, when the model has one.</summary>
    public ProjectorMode ProjectorMode { get; init; } = ProjectorMode.Default;

    /// <summary>Devices the model may be placed on. Empty means the scheduler chooses.</summary>
    public IReadOnlyList<string> DeviceIds { get; init; } = [];

    /// <summary>What the worker is built to do.</summary>
    /// <remarks>
    /// Part of what a worker <em>is</em>, not a per-request choice: the backend is launched with a
    /// flag that restricts it to one job. Two purposes for one model are therefore two workers, and
    /// this is what keeps the scheduler from handing an embedding request to a chat worker.
    /// </remarks>
    public WorkerPurpose Purpose { get; init; } = WorkerPurpose.Generate;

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

    /// <summary>
    /// Embeds a batch of texts.
    /// </summary>
    /// <param name="request">The texts to embed.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>One vector per input, in the order asked for.</returns>
    /// <remarks>
    /// Separate from <see cref="InferAsync"/> rather than a mode of it: there is no token stream to
    /// yield, and the worker serving this was launched to do only this. A worker whose
    /// <see cref="ModelLoadOptions.Purpose"/> is not <see cref="WorkerPurpose.Embed"/> is expected
    /// to throw rather than to produce something plausible.
    /// </remarks>
    ValueTask<EmbeddingResult> EmbedAsync(
        EmbeddingRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Scores documents against a query.
    /// </summary>
    /// <param name="request">The query and its candidate documents.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>Every document scored, in descending order.</returns>
    /// <remarks>
    /// Separate from <see cref="EmbedAsync"/> for the same reason that is separate from
    /// <see cref="InferAsync"/>: the worker serving this was launched to do only this. A worker
    /// whose <see cref="ModelLoadOptions.Purpose"/> is not <see cref="WorkerPurpose.Rerank"/> is
    /// expected to throw rather than to produce something plausible — a cross-encoder score from a
    /// model with no classification head is a number, and a meaningless one.
    /// </remarks>
    ValueTask<RerankResult> RerankAsync(
        RerankRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>Synthesizes speech from text.</summary>
    /// <param name="request">Text, voice and sampling controls.</param>
    /// <param name="cancellationToken">Cancels synthesis and stops the worker computation.</param>
    /// <returns>Encoded audio and its measured durations.</returns>
    /// <remarks>
    /// Separate from <see cref="InferAsync"/> because speech is binary output, not a chat event
    /// stream. A worker whose <see cref="ModelLoadOptions.Purpose"/> is not
    /// <see cref="WorkerPurpose.Synthesize"/> is expected to throw rather than reinterpret the text
    /// as a chat prompt.
    /// </remarks>
    ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromException<SpeechSynthesisResult>(
            new NotSupportedException("This worker does not support speech synthesis."));
}

/// <summary>Observed state of a running worker.</summary>
/// <param name="ResidentMemoryBytes">Host memory the worker process occupies.</param>
/// <param name="DeviceMemoryBytes">Device memory per device id, as measured after load.</param>
/// <param name="ActiveRequests">Requests currently being served.</param>
/// <param name="IdleSince">When the worker last finished a request, or null if it is busy.</param>
/// <param name="DeviceMemoryKnown">
/// Whether <paramref name="DeviceMemoryBytes"/> is a measurement rather than an absence of one.
/// </param>
/// <remarks>
/// <para>
/// <b>An empty <paramref name="DeviceMemoryBytes"/> is ambiguous, and this resolves it.</b> A
/// worker that measured zero device bytes and a worker that could not measure them at all both
/// report an empty dictionary, and the scheduler must not treat the second as the first: crediting
/// an eviction with a measured-zero footprint frees nothing, and worse, offering a model whose cost
/// is unknown as an eviction candidate risks unloading it to make room it will not actually free.
/// </para>
/// <para>
/// The llama.cpp backend parses <c>llama-server</c>'s own allocation report and sets this
/// <see langword="true"/>. The ONNX Runtime backend can only read a whole-device NVML delta around
/// the load, which is unavailable when NVML is absent or the delta is not positive — so it reports
/// <see langword="false"/>, and the scheduler keeps such a worker out of automatic eviction while
/// still expiring it by keep-alive and unloading it on demand.
/// </para>
/// </remarks>
public sealed record WorkerMetrics(
    ulong ResidentMemoryBytes,
    IReadOnlyDictionary<string, ulong> DeviceMemoryBytes,
    int ActiveRequests,
    DateTimeOffset? IdleSince,
    bool DeviceMemoryKnown = true);
