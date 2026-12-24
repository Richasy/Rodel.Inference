// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Shutdown-aware single-flight request gate for workers that serve one request at a time.
/// </summary>
/// <remarks>
/// Rejects new entrants once shutdown begins, immediately cancels queued waiters, and awaits any
/// active lease before completing shutdown so underlying worker resources are never disposed while
/// an in-flight request still uses them.
/// </remarks>
internal sealed class WorkerRequestGate : IAsyncDisposable
{
    private readonly Lock _sync = new();
    private readonly Queue<Waiter> _waiters = new();
    private readonly TaskCompletionSource _drained = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool _held;
    private bool _shuttingDown;

    internal bool IsShuttingDown
    {
        get
        {
            lock (_sync)
            {
                return _shuttingDown;
            }
        }
    }

    internal bool IsActive
    {
        get
        {
            lock (_sync)
            {
                return _held;
            }
        }
    }

    internal int WaitingCount
    {
        get
        {
            lock (_sync)
            {
                var count = 0;
                foreach (var waiter in _waiters)
                {
                    if (!waiter.Completed)
                    {
                        count++;
                    }
                }

                return count;
            }
        }
    }

    /// <summary>Acquires the exclusive request lease, waiting in FIFO order if busy.</summary>
    internal ValueTask<Lease> EnterAsync(CancellationToken cancellationToken = default)
    {
        if (cancellationToken.IsCancellationRequested)
        {
            return ValueTask.FromCanceled<Lease>(cancellationToken);
        }

        Waiter waiter;
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_shuttingDown, this);

            if (!_held)
            {
                _held = true;
                return ValueTask.FromResult(new Lease(this));
            }

            waiter = new Waiter(cancellationToken);
            _waiters.Enqueue(waiter);
        }

        if (cancellationToken.CanBeCanceled)
        {
            var registration = cancellationToken.Register(
                static state =>
                {
                    var (gate, target) = ((WorkerRequestGate, Waiter))state!;
                    gate.CancelWaiter(target);
                },
                (this, waiter));

            var alreadyCompleted = false;
            lock (_sync)
            {
                if (waiter.Completed)
                {
                    alreadyCompleted = true;
                }
                else
                {
                    waiter.Registration = registration;
                }
            }

            if (alreadyCompleted)
            {
                registration.Dispose();
            }
        }

        return new ValueTask<Lease>(waiter.Tcs.Task);
    }

    /// <summary>
    /// Transitions the gate into shutdown, immediately cancels all queued waiters, rejects new
    /// entrants, and awaits completion of any active lease. Shared and idempotent across callers.
    /// </summary>
    internal ValueTask ShutdownAndDrainAsync()
    {
        List<Waiter>? toCancel = null;

        lock (_sync)
        {
            if (!_shuttingDown)
            {
                _shuttingDown = true;

                while (_waiters.Count > 0)
                {
                    var waiter = _waiters.Dequeue();
                    if (!waiter.Completed)
                    {
                        waiter.Completed = true;
                        toCancel ??= [];
                        toCancel.Add(waiter);
                    }
                }

                if (!_held)
                {
                    _drained.TrySetResult();
                }
            }
        }

        if (toCancel is not null)
        {
            foreach (var waiter in toCancel)
            {
                waiter.Registration.Dispose();
                waiter.Tcs.TrySetCanceled();
            }
        }

        return new ValueTask(_drained.Task);
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync() => ShutdownAndDrainAsync();

    private void CancelWaiter(Waiter waiter)
    {
        CancellationTokenRegistration registration;
        lock (_sync)
        {
            if (waiter.Completed)
            {
                return;
            }

            waiter.Completed = true;
            registration = waiter.Registration;
            waiter.Registration = default;
        }

        registration.Dispose();
        waiter.Tcs.TrySetCanceled(waiter.CancellationToken);
    }

    private void Release()
    {
        Waiter? next = null;
        CancellationTokenRegistration nextRegistration = default;
        var shouldSignalDrained = false;

        lock (_sync)
        {
            if (_shuttingDown)
            {
                _held = false;
                shouldSignalDrained = true;
            }
            else
            {
                while (_waiters.Count > 0)
                {
                    var candidate = _waiters.Dequeue();
                    if (candidate.Completed)
                    {
                        continue;
                    }

                    candidate.Completed = true;
                    next = candidate;
                    nextRegistration = candidate.Registration;
                    candidate.Registration = default;
                    break;
                }

                if (next is null)
                {
                    _held = false;
                }
            }
        }

        if (shouldSignalDrained)
        {
            _drained.TrySetResult();
            return;
        }

        if (next is not null)
        {
            nextRegistration.Dispose();
            next.Tcs.TrySetResult(new Lease(this));
        }
    }

    internal sealed class Lease : IDisposable
    {
        private WorkerRequestGate? _owner;

        internal Lease(WorkerRequestGate owner) => _owner = owner;

        public void Dispose() => Interlocked.Exchange(ref _owner, null)?.Release();
    }

    private sealed class Waiter(CancellationToken cancellationToken)
    {
        public TaskCompletionSource<Lease> Tcs { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);

        public CancellationToken CancellationToken { get; } = cancellationToken;

        public CancellationTokenRegistration Registration { get; set; }

        public bool Completed { get; set; }
    }
}
