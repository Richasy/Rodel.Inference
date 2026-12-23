// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// A worker removed from active residency whose teardown is owned by <see cref="WorkerRetirement"/>.
/// </summary>
internal sealed class RetiringEntry(ResidentEntry entry, Task drainedTask)
{
    private readonly TaskCompletionSource _completion = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public ResidentEntry Entry { get; } = entry;

    public Task DrainedTask { get; } = drainedTask;

    public Task Completion => _completion.Task;

    public void SetCompleted() => _completion.TrySetResult();

    public void SetFaulted(Exception exception)
    {
        _completion.TrySetException(exception);

        // Observe the task exception so background retirements (expiry or cancelled UnloadAsync)
        // never surface as unobserved task exceptions during GC while active awaiters still see it.
        _ = _completion.Task.Exception;
    }
}

/// <summary>
/// Owns retiring workers from the instant they leave <see cref="ResidentRegistry"/> until their
/// process disposal finishes, regardless of caller cancellation.
/// </summary>
internal sealed class WorkerRetirement(Lock sync, Action onWorkerRetired)
{
    private readonly Dictionary<ResidentEntryId, RetiringEntry> _retiring = [];

    /// <summary>
    /// Registers an entry as retiring. Must be called under the scheduler's lock in the same
    /// critical section that removes the entry from <see cref="ResidentRegistry"/>.
    /// </summary>
    public RetiringEntry RegisterLocked(ResidentEntry entry)
    {
        var handle = new RetiringEntry(entry, entry.GetDrainedTask());
        _retiring.Add(entry.Id, handle);
        return handle;
    }

    public (List<RetiringEntry> Handles, List<ITimer> Timers) RegisterAllLocked(List<ResidentEntry> entries)
    {
        var handles = new List<RetiringEntry>(entries.Count);
        var timers = new List<ITimer>(entries.Count);
        foreach (var entry in entries)
        {
            if (entry.InvalidateExpiry() is { } timer)
            {
                timers.Add(timer);
            }

            handles.Add(RegisterLocked(entry));
        }

        return (handles, timers);
    }

    public bool TryGetCompletionLocked(ResidentEntryId id, out Task completion)
    {
        if (_retiring.TryGetValue(id, out var handle))
        {
            completion = handle.Completion;
            return true;
        }

        completion = Task.CompletedTask;
        return false;
    }

    public void Start(RetiringEntry handle, CancellationToken shutdownToken)
        => _ = RetireCoreAsync(handle, shutdownToken);

    public void StartAll(
        List<RetiringEntry> handles,
        List<ITimer> timersToDispose,
        CancellationToken shutdownToken)
    {
        foreach (var timer in timersToDispose)
        {
            timer.Dispose();
        }

        foreach (var handle in handles)
        {
            Start(handle, shutdownToken);
        }
    }

    public async Task<bool> EvictVictimsAsync(
        ResidentRegistry registry,
        IReadOnlyList<ResidentModel> victims,
        Dictionary<ResidentModel, ResidentEntryId> snapshotIds,
        Func<bool> isRunning,
        object disposalOwner,
        CancellationToken shutdownToken,
        CancellationToken cancellationToken)
    {
        List<ITimer>? timersToDispose = null;
        List<RetiringEntry>? newlyRetiring = null;
        List<Task>? inProgressRetirements = null;

        lock (sync)
        {
            ObjectDisposedException.ThrowIf(!isRunning(), disposalOwner);

            var resolved = new List<ResidentEntry>(victims.Count);
            HashSet<ResidentEntryId>? seen = null;
            foreach (var victim in victims)
            {
                if (!snapshotIds.TryGetValue(victim, out var entryId))
                {
                    continue;
                }

                seen ??= [];
                if (!seen.Add(entryId))
                {
                    continue;
                }

                if (!registry.TryGet(entryId, out var entry))
                {
                    // If the victim just moved into retirement (e.g., expiry or unload), still
                    // wait for its process exit so its device memory is actually returned.
                    if (TryGetCompletionLocked(entryId, out var completion))
                    {
                        inProgressRetirements ??= [];
                        inProgressRetirements.Add(completion);
                    }

                    continue;
                }

                if (entry.Leases > 0)
                {
                    return false;
                }

                resolved.Add(entry);
            }

            if (resolved.Count > 0)
            {
                foreach (var entry in resolved)
                {
                    registry.Remove(entry.Id);
                }

                (newlyRetiring, timersToDispose) = RegisterAllLocked(resolved);
            }
        }

        if (newlyRetiring is not null)
        {
            StartAll(newlyRetiring, timersToDispose!, shutdownToken);
            foreach (var item in newlyRetiring)
            {
                await item.Completion.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        if (inProgressRetirements is not null)
        {
            foreach (var completion in inProgressRetirements)
            {
                await completion.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        return true;
    }

    public async Task PruneIdleUnhealthyAsync(
        ResidentRegistry registry,
        Func<bool> isRunning,
        CancellationToken shutdownToken)
    {
        List<ITimer> timersToDispose;
        List<RetiringEntry> retiring;

        lock (sync)
        {
            if (!isRunning())
            {
                return;
            }

            var dead = registry.RemoveIdleUnhealthy();
            if (dead.Count == 0)
            {
                return;
            }

            (retiring, timersToDispose) = RegisterAllLocked(dead);
        }

        StartAll(retiring, timersToDispose, shutdownToken);
        foreach (var item in retiring)
        {
            await item.Completion.ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Awaits all currently retiring workers until their teardown completes.
    /// </summary>
    public async Task DrainAllAsync()
    {
        while (true)
        {
            Task[] snapshot;
            lock (sync)
            {
                if (_retiring.Count == 0)
                {
                    return;
                }

                snapshot = new Task[_retiring.Count];
                var index = 0;
                foreach (var handle in _retiring.Values)
                {
                    snapshot[index++] = handle.Completion;
                }
            }

            await Task.WhenAll(snapshot).ConfigureAwait(false);
        }
    }

    private async Task RetireCoreAsync(RetiringEntry handle, CancellationToken shutdownToken)
    {
        Exception? failure = null;
        try
        {
            if (!handle.DrainedTask.IsCompleted)
            {
                try
                {
                    await handle.DrainedTask.WaitAsync(shutdownToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (shutdownToken.IsCancellationRequested)
                {
                    // Scheduler is shutting down; stop waiting for leases and tear down immediately.
                }
            }

            await handle.Entry.Worker.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            failure = ex;
        }
        finally
        {
            lock (sync)
            {
                _retiring.Remove(handle.Entry.Id);
            }

            if (failure is null)
            {
                handle.SetCompleted();
            }
            else
            {
                handle.SetFaulted(failure);
            }

            onWorkerRetired();
        }
    }
}
