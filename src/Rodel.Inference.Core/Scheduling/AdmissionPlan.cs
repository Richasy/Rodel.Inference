// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>What the scheduler intends to do with a request.</summary>
public enum AdmissionOutcome
{
    /// <summary>A resident worker already serves this model under these options.</summary>
    Reuse,

    /// <summary>Start a worker without unloading anything.</summary>
    Load,

    /// <summary>Unload the listed models, in order, and then start a worker.</summary>
    Evict,

    /// <summary>
    /// The memory needed is held by workers that are serving requests. Wait for one to go idle.
    /// </summary>
    Wait,
}

/// <summary>
/// The decision the policy reached, and the evidence behind it.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Explanation"/> is part of the result rather than a log line because "why did it
/// reload / unload / refuse?" is the question users cannot answer for themselves. ollama
/// <see href="https://github.com/ollama/ollama/issues/14347">#14347</see> is someone who configured
/// everything correctly and had no way to see why it had no effect, and
/// <see href="https://github.com/ollama/ollama/issues/8903">#8903</see> is a model reloading on
/// every client switch with the cause visible only by diffing two command lines out of a log.
/// </para>
/// <para>
/// <see cref="FitsAfterPlan"/> is reported and never enforced. `llama-server` fits unset parameters
/// itself and sees the model after loading it, so refusing a load on our own prediction would block
/// one that would have worked. See ADR 0003 D0.
/// </para>
/// </remarks>
/// <param name="Outcome">What to do.</param>
/// <param name="Reusable">The worker to reuse, when <see cref="AdmissionOutcome.Reuse"/>.</param>
/// <param name="Evictions">Models to unload first, in order. Empty unless evicting.</param>
/// <param name="FitsAfterPlan">
/// Whether the load is predicted to fit entirely on devices once the plan is carried out. False
/// together with an empty <see cref="Evictions"/> is the "would not fit even with everything
/// unloaded" answer.
/// </param>
/// <param name="Explanation">One line describing the decision, for display.</param>
public sealed record AdmissionPlan(
    AdmissionOutcome Outcome,
    ResidentModel? Reusable,
    IReadOnlyList<ResidentModel> Evictions,
    bool FitsAfterPlan,
    string Explanation);
