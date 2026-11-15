// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference.Server;

/// <summary>Where an interactive run executes.</summary>
internal enum RunTarget
{
    /// <summary>Through a service that is already running, which owns the model's residency.</summary>
    Attached,

    /// <summary>In a worker this run starts and stops.</summary>
    Private,
}

/// <summary>Where a run will execute, and why.</summary>
/// <param name="Target">Which path serves the conversation.</param>
/// <param name="Explanation">One sentence, printed, so the choice is never silent.</param>
internal sealed record RunPlacement(RunTarget Target, string Explanation);

/// <summary>
/// Decides whether an interactive run uses a running service or its own worker.
/// </summary>
/// <remarks>
/// <para>
/// The problem this solves is a second copy of the same model in device memory. A service holds a
/// model resident for the whole machine, and a run that loads its own alongside it pays for the
/// weights twice — the waste ollama users hit by starting a second server
/// (<a href="https://github.com/ollama/ollama/issues/13230">#13230</a>,
/// <a href="https://github.com/ollama/ollama/issues/9054">#9054</a>).
/// </para>
/// <para>
/// <b>Anything pinned means a private worker.</b> Context length and layer offload are decided when
/// a model is <em>loaded</em>, so a run that pins one and attaches to a service holding that model
/// differently has only three possible behaviours, and the evidence rules out two of them:
/// silently ignoring the flag is a filed defect (LM Studio
/// <a href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463">#1463</a>, where
/// just-in-time loading dropped a saved context length), and silently reloading the service's copy
/// evicts a model other applications are using — ollama
/// <a href="https://github.com/ollama/ollama/issues/8029">#8029</a> is two clients with different
/// context sizes thrashing one model in and out, and
/// <a href="https://github.com/ollama/ollama/issues/8903">#8903</a> is the same between two
/// front-ends. A private worker is the third, and it is both honest and harmless.
/// </para>
/// <para>
/// There is deliberately no comparison between the pinned values and the resident ones. It would
/// save a worker in the narrow case where they happen to match, and it would need a rule for
/// whether an explicit <c>--ctx 4096</c> matches a resident model loaded at the backend's default —
/// a rule that exists only to disambiguate the optimisation it enables.
/// </para>
/// </remarks>
internal static class RunPlacementPolicy
{
    /// <summary>
    /// Decides where a run executes.
    /// </summary>
    /// <param name="local">Whether the caller asked for a private worker outright.</param>
    /// <param name="contextLength">A pinned context length, if any.</param>
    /// <param name="gpuLayers">A pinned layer offload, if any.</param>
    /// <param name="endpoint">Where a service answered, or null when none did.</param>
    /// <param name="serviceHasModel">Whether that service actually serves this model.</param>
    /// <returns>The placement and the reason for it.</returns>
    public static RunPlacement Decide(
        bool local,
        int? contextLength,
        int? gpuLayers,
        Uri? endpoint,
        bool serviceHasModel)
    {
        if (local)
        {
            return new RunPlacement(RunTarget.Private, "running in a private worker: --local was given.");
        }

        if (contextLength is not null || gpuLayers is not null)
        {
            // Named rather than implied. A caller who pinned something and silently got a service's
            // settings instead has been given the wrong answer with no way to notice.
            var pinned = contextLength is not null && gpuLayers is not null
                ? "--ctx and --gpu-layers"
                : contextLength is not null ? "--ctx" : "--gpu-layers";

            return new RunPlacement(
                RunTarget.Private,
                $"running in a private worker: {pinned} is decided when a model loads, "
                + "and a running service holds its own copy for every application on this machine.");
        }

        if (endpoint is null)
        {
            return new RunPlacement(
                RunTarget.Private,
                "running in a private worker: no service is running. Start one with: rin serve");
        }

        // Asked of the service rather than worked out from paths. A service is pinned to the store
        // it was installed against, so it can be running and still not serve what was just pulled
        // into a different one; its own model list is the only answer that cannot be stale.
        if (!serviceHasModel)
        {
            return new RunPlacement(
                RunTarget.Private,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"running in a private worker: the service at {endpoint} does not serve this model."));
        }

        return new RunPlacement(
            RunTarget.Attached,
            string.Create(
                CultureInfo.InvariantCulture,
                $"using the service at {endpoint}, which keeps the model loaded for every application."));
    }
}
