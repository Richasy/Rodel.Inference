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
/// <param name="Architecture">Model architecture identifier, for example <c>qwen3</c>.</param>
/// <param name="Quantization">Quantization scheme, for example <c>Q4_K_M</c>.</param>
/// <param name="ParameterCount">Parameter count when the artifact declares it.</param>
/// <param name="TrainedContextLength">The context length the model was trained for.</param>
/// <param name="Capabilities">What the model supports.</param>
/// <param name="FileSizeBytes">Total on-disk size of all artifacts for the model.</param>
public sealed record ModelInfo(
    string Architecture,
    string? Quantization,
    long? ParameterCount,
    int TrainedContextLength,
    ModelCapabilities Capabilities,
    ulong FileSizeBytes);

/// <summary>A prediction of what loading a model under given options will cost.</summary>
/// <remarks>
/// Estimating from the artifact's byte size alone is not sufficient: the KV cache, the compute
/// buffers and any projector scale with context and batch size, and on a partial offload they land
/// on different devices than the weights do.
/// </remarks>
/// <param name="WeightsBytes">Weight memory.</param>
/// <param name="KvCacheBytes">KV cache memory at the requested context length and parallelism.</param>
/// <param name="ComputeBufferBytes">Transient compute buffers at the requested batch size.</param>
/// <param name="FitsFullyOnDevices">Whether the total fits without spilling layers to the CPU.</param>
public sealed record MemoryEstimate(
    ulong WeightsBytes,
    ulong KvCacheBytes,
    ulong ComputeBufferBytes,
    bool FitsFullyOnDevices)
{
    /// <summary>Total predicted footprint.</summary>
    public ulong TotalBytes => WeightsBytes + KvCacheBytes + ComputeBufferBytes;
}
