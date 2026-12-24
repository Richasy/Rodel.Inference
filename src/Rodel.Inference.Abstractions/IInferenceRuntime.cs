// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    /// Discovers the devices this backend can use for a specific artifact set.
    /// </summary>
    /// <param name="artifacts">The model whose provider requirements may constrain the probe.</param>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The hardware profile, or null when the backend is unusable for these artifacts.</returns>
    /// <remarks>
    /// The default delegates to the model-independent probe, which is correct for llama.cpp: one
    /// payload can place any GGUF model it supports. ONNX Runtime GenAI overrides this because a
    /// model directory pins its execution provider in <c>genai_config.json</c>; probing CUDA for a
    /// CPU variant would put the memory estimate on a device the worker will never use.
    /// </remarks>
    ValueTask<HardwareProfile?> ProbeModelHardwareAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        return ProbeHardwareAsync(cancellationToken);
    }

    /// <summary>
    /// Reads a model artifact's metadata without loading its weights.
    /// </summary>
    /// <param name="artifacts">The files the model consists of.</param>
    /// <param name="cancellationToken">Cancels the inspection.</param>
    /// <returns>Static facts about the model.</returns>
    /// <remarks>
    /// The projector is part of <paramref name="artifacts"/> because it is the only thing that says
    /// a model is multimodal. The weights file declares nothing about a vision or audio encoder, so
    /// a capability derived from it alone is false for every model that has one.
    /// </remarks>
    ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default);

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
    /// <param name="artifacts">The files the worker is given.</param>
    /// <param name="options">Load options the worker is started with.</param>
    /// <param name="cancellationToken">Cancels the launch and tears down any partially started process.</param>
    /// <returns>A worker that is ready to accept requests.</returns>
    ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default);
}
