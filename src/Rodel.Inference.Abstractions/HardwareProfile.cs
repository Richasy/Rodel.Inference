// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference;

/// <summary>
/// A compute device the host can place a model on.
/// </summary>
/// <param name="Id">Backend-scoped identifier, for example <c>CUDA0</c>.</param>
/// <param name="Name">Human-readable device name.</param>
/// <param name="Backend">The backend that owns the device, for example <c>cuda</c> or <c>vulkan</c>.</param>
/// <param name="TotalMemoryBytes">Total device memory.</param>
/// <param name="FreeMemoryBytes">
/// Memory currently free as reported by the driver. This reflects external consumers too, so the
/// scheduler must re-read it rather than assuming it only changes when this host loads a model.
/// </param>
/// <param name="IsIntegrated">
/// Whether the device shares system memory with the CPU, which changes both fit estimation and
/// whether memory-mapped weights are worth using.
/// </param>
public sealed record DeviceInfo(
    string Id,
    string Name,
    string Backend,
    ulong TotalMemoryBytes,
    ulong FreeMemoryBytes,
    bool IsIntegrated);

/// <summary>The hardware a runtime discovered, and the backend payload it resolved for it.</summary>
/// <param name="Devices">Accelerators available to this runtime, possibly empty for CPU-only hosts.</param>
/// <param name="TotalSystemMemoryBytes">Total host RAM, used when a model must spill to CPU.</param>
/// <param name="FreeSystemMemoryBytes">Host RAM currently free.</param>
/// <param name="BackendId">
/// The native payload variant selected for this machine, for example <c>win-cuda-13.3-x64</c>.
/// </param>
public sealed record HardwareProfile(
    IReadOnlyList<DeviceInfo> Devices,
    ulong TotalSystemMemoryBytes,
    ulong FreeSystemMemoryBytes,
    string BackendId);

/// <summary>Static facts read from a model artifact without loading its weights.</summary>
/// <remarks>
/// The hyperparameters are here rather than in a backend-specific type because they are facts about
/// a transformer, not about a container format: an ONNX artifact declares the same quantities. They
/// are what makes <see cref="IInferenceRuntime.EstimateMemory"/> a pure function, which in turn is
/// what lets a caller price dozens of hypothetical configurations without loading anything.
/// </remarks>
/// <param name="Architecture">Model architecture identifier, for example <c>qwen3</c>.</param>
/// <param name="Quantization">Quantization scheme, for example <c>Q4_K_M</c>.</param>
/// <param name="ParameterCount">Parameter count when the artifact declares it.</param>
/// <param name="TrainedContextLength">The context length the model was trained for.</param>
/// <param name="Capabilities">What the model supports.</param>
/// <param name="FileSizeBytes">Total on-disk size of all artifacts for the model, shards included.</param>
/// <param name="BlockCount">Number of repeating transformer blocks.</param>
/// <param name="EmbeddingLength">Embedding width.</param>
/// <param name="KvElementsPerToken">
/// Key and value elements one token costs across every block holding a full-context cache, summed
/// rather than expressed as a width and a count. Per-block geometry makes the scalar form wrong:
/// <c>gemma4</c> gives its full-attention blocks one KV head and its sliding blocks eight, so no
/// single head count describes it.
/// </param>
/// <param name="SwaKvElementsPerToken">
/// The same, for blocks attending over a sliding window. Zero unless the model interleaves them.
/// These are summed separately because the two caches hold a different number of tokens.
/// </param>
/// <param name="SlidingWindow">
/// Tokens a sliding block attends over, or zero when none does. The cache still holds a little more
/// than this — the backend adds a batch and rounds up — but the window is the fact the model states.
/// </param>
/// <param name="KeyLength">Per-head key width of the full-attention blocks, for display.</param>
/// <param name="ValueLength">Per-head value width of the full-attention blocks, for display.</param>
/// <param name="HeadCountKv">
/// KV head count of the full-attention blocks. Nothing sizes anything from it —
/// <paramref name="KvElementsPerToken"/> already carries the per-block sum — but it is a real fact
/// about the model and the published index keeps it for readers written before those sums existed.
/// </param>
/// <param name="AttentionLayerCount">
/// How many of <paramref name="BlockCount"/> blocks hold a KV cache. Equal to it for an ordinary
/// transformer, and smaller for a hybrid model whose remaining blocks hold a recurrent state
/// instead. Charging a KV cache to every block is what ollama
/// <see href="https://github.com/ollama/ollama/pull/12186">#12186</see> fixed by its own
/// description — "the default logic assumes full attention for all layers" — and what ollama
/// <see href="https://github.com/ollama/ollama/issues/12692">#12692</see> still reports.
/// </param>
/// <param name="SlidingLayerCount">
/// How many of those cached blocks attend over a sliding window rather than the whole context.
/// </param>
/// <param name="RecurrentStateBytes">
/// The fixed state every non-attention block holds, summed over those blocks, for one sequence.
/// Zero for an ordinary transformer. Unlike a KV cache this does not grow with the context length,
/// which is the whole reason a hybrid model can be offered a very long context at all.
/// </param>
public sealed record ModelInfo(
    string Architecture,
    string? Quantization,
    long? ParameterCount,
    int TrainedContextLength,
    ModelCapabilities Capabilities,
    ulong FileSizeBytes,
    int BlockCount,
    int EmbeddingLength,
    ulong KvElementsPerToken,
    ulong SwaKvElementsPerToken,
    int SlidingWindow,
    int KeyLength,
    int ValueLength,
    int HeadCountKv,
    int AttentionLayerCount,
    int SlidingLayerCount,
    ulong RecurrentStateBytes)
{
    /// <summary>Whether the model mixes attention blocks with recurrent blocks.</summary>
    /// <remarks>
    /// A fully recurrent model has no attention blocks and is not a hybrid. Derived rather than
    /// stored, so it cannot disagree with the counts it describes.
    /// </remarks>
    public bool IsHybrid => AttentionLayerCount > 0 && AttentionLayerCount < BlockCount;

    /// <summary>Whether some blocks attend over a sliding window rather than the whole context.</summary>
    public bool HasSlidingWindow => SlidingLayerCount > 0 && SlidingWindow > 0;

    /// <summary>Number of MoE experts declared by the model.</summary>
    public int ExpertCount { get; init; }

    /// <summary>Known bytes of the separately bound draft weights.</summary>
    public ulong DraftWeightsBytes { get; init; }

    /// <summary>Draft geometry, when its header describes a complete ordinary model.</summary>
    public ModelInfo? DraftInfo { get; init; }

    /// <summary>
    /// Bytes of tensors that llama.cpp reads lazily from disk under its default
    /// <c>--lazy-mode auto</c> (tensors such as <c>per_layer_token_embd.weight</c> above 4 GiB).
    /// </summary>
    public ulong LazyWeightsBytes { get; init; }

    /// <summary>Bytes of the companion multimodal projector included in <see cref="FileSizeBytes"/>.</summary>
    public ulong ProjectorWeightsBytes { get; init; }
}

/// <summary>How the key/value cache is stored, which trades accuracy for memory.</summary>
/// <remarks>
/// One setting covers both the key and the value cache. The upstream engine accepts them separately,
/// but two knobs where one does the job is a configuration surface nobody asked for.
/// </remarks>
[SuppressMessage(
    "Naming",
    "CA1707:Identifiers should not contain underscores",
    Justification = "These are upstream's identifiers, passed verbatim to llama-server's -ctk and "
        + "-ctv flags and printed in its logs. A name that exists nowhere upstream would need a "
        + "translation table and would not survive a search of either project.")]
public enum KvCacheType
{
    /// <summary>16-bit, the default and the only universally supported choice.</summary>
    F16,

    /// <summary>8-bit, roughly halving the cache at a small accuracy cost.</summary>
    Q8_0,

    /// <summary>4-bit, roughly quartering the cache at a noticeable accuracy cost.</summary>
    Q4_0,

    /// <summary>OCP FP8 E4M3, one byte per element. Requires a compatible model and backend.</summary>
    F8_E4M3,
}

/// <summary>A prediction of what loading a model under given options will cost.</summary>
/// <remarks>
/// Estimating from the artifact's byte size alone is not sufficient: the KV cache, the compute
/// buffers and any projector scale with context and batch size, and on a partial offload they land
/// on different devices than the weights do.
/// </remarks>
/// <param name="WeightsBytes">Weight memory.</param>
/// <param name="KvCacheBytes">KV cache memory at the requested context length and parallelism.</param>
/// <param name="ComputeBufferBytes">Transient compute buffers at the requested batch size.</param>
/// <param name="DeviceBytes">The share of the total that lands on accelerators.</param>
/// <param name="HostBytes">The share of the total that stays in host memory.</param>
/// <param name="GpuLayers">How many of the model's blocks this placement puts on accelerators.</param>
public sealed record MemoryEstimate(
    ulong WeightsBytes,
    ulong KvCacheBytes,
    ulong ComputeBufferBytes,
    ulong DeviceBytes,
    ulong HostBytes,
    int GpuLayers)
{
    /// <summary>
    /// Whether every term of the footprint was actually accounted for, so the total may be trusted
    /// as a fit decision.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Complete by default, which is what the llama.cpp estimator produces: it measures or derives
    /// every term. A backend that cannot price a term sets this to <see langword="false"/> and
    /// reports what it does know as a documented lower bound — the ONNX Runtime GenAI backend does
    /// this because the transient compute allocation is unknown until measured, and this repository
    /// forbids shipping an invented coefficient in its place.
    /// </para>
    /// <para>
    /// An incomplete estimate is not a fit decision. The scheduler must not evict against it or claim
    /// it fits, and the fit planner must not offer numeric remedies from it — the total is a floor,
    /// not the real footprint, so acting on it would be acting on a number known to be too low.
    /// </para>
    /// </remarks>
    public bool IsComplete { get; init; } = true;

    /// <summary>Whether DeviceBytes and HostBytes describe a predicted placement rather than an unknown distribution.</summary>
    public bool IsPlacementKnown { get; init; } = true;

    /// <summary>Projector bytes intentionally held in host memory (<see cref="ProjectorMode.Host"/>), separate from spilled transformer layers.</summary>
    public ulong HostProjectorBytes { get; init; }

    /// <summary>Host bytes caused by transformer layers spilling off accelerators.</summary>
    public ulong SpilledHostBytes => HostBytes > HostProjectorBytes ? HostBytes - HostProjectorBytes : 0;

    /// <summary>Total predicted footprint.</summary>
    public ulong TotalBytes => WeightsBytes + KvCacheBytes + ComputeBufferBytes;

    /// <summary>Whether every transformer layer and cache fits without spilling layers to the CPU.</summary>
    /// <remarks>
    /// Derived rather than stored. Holding it separately would allow it to disagree with the
    /// placement it describes, and a documented value that can contradict the code is the defect
    /// this repository has already had once.
    /// </remarks>
    public bool FitsFullyOnDevices => IsPlacementKnown && SpilledHostBytes == 0;
}
