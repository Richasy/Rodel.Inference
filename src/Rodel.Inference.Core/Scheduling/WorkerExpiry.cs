// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Schedules generation-stamped keep-alive expiry timers with bounded rearming so arbitrarily large
/// finite durations never exceed <see cref="System.Threading.Timer"/>'s maximum single-shot delay.
/// </summary>
internal sealed class WorkerExpiry(
    Lock sync,
    TimeProvider time,
    ResidentRegistry registry,
    WorkerRetirement retirement,
    Func<bool> isRunning,
    CancellationToken shutdownToken)
{
    // System.Threading.Timer rejects dueTime > uint.MaxValue - 1 ms (~49.71 days).
    private static readonly TimeSpan MaxTimerDelay =
        TimeSpan.FromTicks((long)(uint.MaxValue - 1) * TimeSpan.TicksPerMillisecond);

    public static DateTimeOffset ComputeExpiryTime(DateTimeOffset now, TimeSpan keepAlive)
    {
        if (keepAlive <= TimeSpan.Zero)
        {
            return now;
        }

        var maxOffset = DateTimeOffset.MaxValue - now;
        return keepAlive >= maxOffset ? DateTimeOffset.MaxValue : now + keepAlive;
    }

    public void Arm(ResidentEntry entry, long generation, DateTimeOffset expiresAt)
    {
        var remaining = expiresAt - time.GetUtcNow();
        var due = remaining <= TimeSpan.Zero
            ? TimeSpan.Zero
            : (remaining > MaxTimerDelay ? MaxTimerDelay : remaining);

        var timer = time.CreateTimer(
            static state =>
            {
                var (owner, target, expectedGeneration) = ((WorkerExpiry, ResidentEntry, long))state!;
                owner.OnTimerFired(target, expectedGeneration);
            },
            (this, entry, generation),
            due,
            Timeout.InfiniteTimeSpan);

        var keepTimer = false;
        lock (sync)
        {
            if (isRunning()
                && registry.Contains(entry.Id)
                && entry.Leases <= 0
                && entry.ExpiryGeneration == generation)
            {
                entry.SetExpiryTimer(timer);
                keepTimer = true;
            }
        }

        if (!keepTimer)
        {
            timer.Dispose();
        }
    }

    private void OnTimerFired(ResidentEntry entry, long generation)
    {
        var shouldRearm = false;
        var nextGeneration = 0L;
        DateTimeOffset expiresAt = default;
        ITimer? timerToDispose = null;
        RetiringEntry? retiring = null;

        var now = time.GetUtcNow();
        lock (sync)
        {
            if (!isRunning()
                || !registry.Contains(entry.Id)
                || entry.Leases > 0
                || entry.ExpiryGeneration != generation)
            {
                return;
            }

            if (entry.ExpiresAt > now)
            {
                shouldRearm = true;
                timerToDispose = entry.InvalidateExpiry();
                nextGeneration = entry.ExpiryGeneration;
                expiresAt = entry.ExpiresAt;
            }
            else
            {
                registry.Remove(entry.Id);
                timerToDispose = entry.InvalidateExpiry();
                retiring = retirement.RegisterLocked(entry);
            }
        }

        timerToDispose?.Dispose();

        if (shouldRearm)
        {
            Arm(entry, nextGeneration, expiresAt);
            return;
        }

        if (retiring is not null)
        {
            retirement.Start(retiring, shutdownToken);
        }
    }
}
