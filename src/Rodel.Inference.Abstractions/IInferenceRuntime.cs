namespace Rodel.Inference;

/// <summary>
/// A backend capable of loading models and serving inference, such as llama.cpp or ONNX Runtime.
/// </summary>
/// <remarks>
/// <para>
/// The surface is deliberately wider than a single generate call. A local inference host has to
/// decide <em>whether</em> a model can be loaded before it commits to loading it, which requires
/// hardware probing, artifact inspection and memory estimation as separate, individually testable
/// steps. Collapsing them into one call would make the scheduler unable to plan.
/// </para>
/// <para>
/// Implementations are expected to be safe for concurrent use. Worker lifetime is owned by the
/// caller: <see cref="StartWorkerAsync"/> hands back an <see cref="IInferenceWorker"/> that the
/// scheduler disposes when it evicts the model.
/// </para>
/// </remarks>
public interface IInferenceRuntime
{
    /// <summary>Stable identifier for this backend, for example <c>llama.cpp</c>.</summary>
    string Id { get; }

    /// <summary>
    /// Discovers the devices this backend can use and the native payload selected for them.
    /// </summary>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The hardware profile, or null when the backend is unusable on this machine.</returns>
    ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// Reads a model artifact's metadata without loading its weights.
    /// </summary>
    /// <param name="modelPath">Path to the primary model artifact.</param>
    /// <param name="cancellationToken">Cancels the inspection.</param>
    /// <returns>Static facts about the model.</returns>
    ValueTask<ModelInfo> InspectModelAsync(string modelPath, CancellationToken cancellationToken = default);

    /// <summary>
    /// Predicts the memory cost of loading a model under the given options.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options to evaluate.</param>
    /// <param name="hardware">The target hardware.</param>
    /// <returns>The predicted footprint and whether it fits without spilling.</returns>
    MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware);

    /// <summary>
    /// Launches a worker for a model and waits until it is ready to serve.
    /// </summary>
    /// <param name="model">Identity of the model being loaded.</param>
    /// <param name="modelPath">Path to the primary model artifact.</param>
    /// <param name="options">Load options the worker is started with.</param>
    /// <param name="cancellationToken">Cancels the launch and tears down any partially started process.</param>
    /// <returns>A worker that is ready to accept requests.</returns>
    ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        string modelPath,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default);
}
