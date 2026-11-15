// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// A caller's claim on a loaded worker.
/// </summary>
/// <remarks>
/// <para>
/// Callers receive a lease rather than the worker itself because a worker outlives the request that
/// caused it to load. If callers held the worker they would also have to decide when to dispose it,
/// and residency would be whatever the last caller happened to do. The lease also makes "this model
/// is answering right now" a fact the scheduler owns rather than one it polls for, which is what
/// lets it refuse to evict a worker mid-request.
/// </para>
/// <para>
/// Disposing the lease does not stop the worker. It returns the claim, after which the keep-alive
/// clock starts.
/// </para>
/// </remarks>
public sealed class ModelLease : IDisposable
{
    private readonly Action _release;
    private bool _released;

    internal ModelLease(IInferenceWorker worker, AdmissionPlan plan, Action release)
    {
        Worker = worker;
        Plan = plan;
        _release = release;
    }

    /// <summary>The worker serving this lease.</summary>
    public IInferenceWorker Worker { get; }

    /// <summary>What the scheduler decided in order to produce this worker, and why.</summary>
    public AdmissionPlan Plan { get; }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_released)
        {
            return;
        }

        _released = true;
        _release();
    }
}
