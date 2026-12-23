// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Polls a worker's readiness probe under a single deadline using adaptive backoff while racing
/// child process exit.
/// </summary>
internal static class WorkerReadiness
{
    /// <summary>Adaptive backoff intervals: 20 ms -> 40 ms -> 80 ms -> 100 ms steady state.</summary>
    internal static readonly TimeSpan[] BackoffSchedule =
    [
        TimeSpan.FromMilliseconds(20),
        TimeSpan.FromMilliseconds(40),
        TimeSpan.FromMilliseconds(80),
        TimeSpan.FromMilliseconds(100),
    ];

    internal static ValueTask WaitAsync(
        SupervisedChildProcess process,
        string workerName,
        TimeSpan timeout,
        Func<CancellationToken, ValueTask<bool>> probeAsync,
        TimeProvider? timeProvider = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(process);

        return WaitAsync(
            process.WaitForExitAsync(CancellationToken.None),
            () => process.TryGetExitCode(out var exitCode) ? exitCode : null,
            workerName,
            timeout,
            probeAsync,
            timeProvider,
            cancellationToken);
    }

    internal static async ValueTask WaitAsync(
        Task processExited,
        Func<int?> getExitCode,
        string workerName,
        TimeSpan timeout,
        Func<CancellationToken, ValueTask<bool>> probeAsync,
        TimeProvider? timeProvider = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(processExited);
        ArgumentNullException.ThrowIfNull(getExitCode);
        ArgumentException.ThrowIfNullOrWhiteSpace(workerName);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(timeout, TimeSpan.Zero);
        ArgumentNullException.ThrowIfNull(probeAsync);

        var provider = timeProvider ?? TimeProvider.System;
        using var deadlineCts = new CancellationTokenSource(timeout, provider);
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, deadlineCts.Token);
        using var exitAwareCts = CancellationTokenSource.CreateLinkedTokenSource(linkedCts.Token);
        using var exitHookCts = new CancellationTokenSource();

        _ = processExited.ContinueWith(
            static (_, state) =>
            {
                try
                {
                    ((CancellationTokenSource)state!).Cancel();
                }
                catch (ObjectDisposedException)
                {
                }
            },
            exitAwareCts,
            exitHookCts.Token,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);

        var attempt = 0;

        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();

                if (processExited.IsCompleted)
                {
                    throw EarlyExit(workerName, getExitCode());
                }

                if (deadlineCts.IsCancellationRequested)
                {
                    throw new TimeoutException($"{workerName} did not become ready within {timeout}.");
                }

                bool ready;
                try
                {
                    ready = await probeAsync(exitAwareCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    if (processExited.IsCompleted)
                    {
                        throw EarlyExit(workerName, getExitCode());
                    }

                    if (deadlineCts.IsCancellationRequested)
                    {
                        throw new TimeoutException($"{workerName} did not become ready within {timeout}.");
                    }

                    throw;
                }

                if (ready)
                {
                    return;
                }

                if (processExited.IsCompleted)
                {
                    throw EarlyExit(workerName, getExitCode());
                }

                if (deadlineCts.IsCancellationRequested)
                {
                    throw new TimeoutException($"{workerName} did not become ready within {timeout}.");
                }

                var delay = BackoffSchedule[Math.Min(attempt, BackoffSchedule.Length - 1)];
                attempt++;

                try
                {
                    await Task.Delay(delay, provider, exitAwareCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    if (processExited.IsCompleted)
                    {
                        throw EarlyExit(workerName, getExitCode());
                    }

                    if (deadlineCts.IsCancellationRequested)
                    {
                        throw new TimeoutException($"{workerName} did not become ready within {timeout}.");
                    }

                    throw;
                }
            }
        }
        finally
        {
            exitHookCts.Cancel();
        }
    }

    private static InvalidOperationException EarlyExit(string workerName, int? exitCode) =>
        exitCode is { } code
            ? new InvalidOperationException($"{workerName} exited with code {code} before becoming ready.")
            : new InvalidOperationException($"{workerName} exited before becoming ready.");
}
