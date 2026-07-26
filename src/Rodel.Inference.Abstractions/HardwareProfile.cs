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
/// <param name="BlockCount">Number of repeating transformer blocks, each of which holds KV cache.</param>
/// <param name="EmbeddingLength">Embedding width.</param>
/// <param name="HeadCountKv">
/// Key/value head count. Under grouped-query attention this is smaller than the query head count,
/// and it is the one that sizes the KV cache.
/// </param>
/// <param name="KeyLength">Per-head key width.</param>
/// <param name="ValueLength">Per-head value width.</param>
public sealed record ModelInfo(
    string Architecture,
    string? Quantization,
    long? ParameterCount,
    int TrainedContextLength,
    ModelCapabilities Capabilities,
    ulong FileSizeBytes,
    int BlockCount,
    int EmbeddingLength,
    int HeadCountKv,
    int KeyLength,
    int ValueLength);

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
    /// <summary>Total predicted footprint.</summary>
    public ulong TotalBytes => WeightsBytes + KvCacheBytes + ComputeBufferBytes;

    /// <summary>Whether the total fits without spilling layers to the CPU.</summary>
    /// <remarks>
    /// Derived rather than stored. Holding it separately would allow it to disagree with the
    /// placement it describes, and a documented value that can contradict the code is the defect
    /// this repository has already had once.
    /// </remarks>
    public bool FitsFullyOnDevices => HostBytes == 0;
}
