// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Executes the worker launch, single step-down retry, metrics collection, and atomic publication
/// as one ownership transaction so any worker that fails to publish is always disposed.
/// </summary>
internal static class WorkerLauncher
{
    public static async Task<ModelLease> LaunchAndPublishAsync(
        IInferenceRuntime runtime,
        WorkerKey requestedKey,
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        ModelInfo info,
        HardwareProfile? hardware,
        AdmissionPlan plan,
        Func<Exception, FitRemedy?, ModelLoadException> recordFailure,
        Func<IInferenceWorker, WorkerKey, ModelLoadOptions, WorkerMetrics, AdmissionPlan, ModelLease?> tryPublish,
        object disposalOwner,
        CancellationToken cancellationToken)
    {
        IInferenceWorker? ownedWorker = null;
        var launched = options;
        try
        {
            try
            {
                ownedWorker = await runtime
                    .StartWorkerAsync(model, artifacts, options, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (ArgumentException invalid)
            {
                throw new ModelLoadException(
                    new InferenceError(InferenceErrorKind.InvalidRequest, invalid.Message),
                    invalid);
            }
            catch (Exception failure) when (failure is not OperationCanceledException)
            {
                var remedy = (hardware is not null && CanDegrade(options)
                    ? ModelFitPlanner.NextStepDown(runtime, info, options, hardware)
                    : null) ?? throw recordFailure(failure, null);

                try
                {
                    ownedWorker = await runtime
                        .StartWorkerAsync(model, artifacts, remedy.Options, cancellationToken)
                        .ConfigureAwait(false);
                }
                catch (Exception retried) when (retried is not OperationCanceledException)
                {
                    throw recordFailure(retried, remedy);
                }

                launched = remedy.Options;
                plan = plan with
                {
                    Explanation = plan.Explanation
                        + $" '{model.Name}' did not start as asked, so it was retried with {remedy.Summary}"
                        + $" ({remedy.Cost}).",
                };
            }

            var metrics = await ownedWorker.CollectMetricsAsync(cancellationToken).ConfigureAwait(false);
            var launchedKey = ReferenceEquals(launched, options)
                ? requestedKey
                : WorkerKey.Create(runtime.Id, model, launched);

            var lease = tryPublish(ownedWorker, launchedKey, launched, metrics, plan);
            ObjectDisposedException.ThrowIf(lease is null, disposalOwner);

            // Ownership has been atomically transferred to ResidentRegistry.
            ownedWorker = null;
            return lease;
        }
        finally
        {
            if (ownedWorker is not null)
            {
                await ownedWorker.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Whether a failed launch is worth retrying with one setting reduced.
    /// </summary>
    /// <remarks>
    /// Only when the caller pinned something. <c>llama-server</c> fits unset parameters itself, and
    /// refuses to touch one the user set — it aborts fitting outright on an explicit
    /// <c>n_gpu_layers</c> or <c>tensor_split</c>, and only reduces context when <c>--ctx-size</c>
    /// was left off (<c>fit.cpp</c>).
    /// </remarks>
    private static bool CanDegrade(ModelLoadOptions options)
        => options.ContextLength is not null || options.GpuLayers is not null;
}
