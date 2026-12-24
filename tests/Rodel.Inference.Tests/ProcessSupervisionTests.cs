// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ProcessSupervisionTests
{
    private static readonly TimeSpan ProcessTimeout = TimeSpan.FromSeconds(15);

    [TestMethod]
    public async Task ExitBeforeReady_WorkerReadinessFailsFastWithExitCode()
    {
        var startInfo = CreateShellStartInfo("exit 42", "exit 42");
        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;

        var exitedFired = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        await using var child = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions
            {
                DrainStandardOutput = true,
                DrainStandardError = true,
            });

        child.Exited += (_, _) => exitedFired.TrySetResult();

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            () => WorkerReadiness.WaitAsync(
                child,
                "early-exit-worker",
                TimeSpan.FromSeconds(30),
                static _ => ValueTask.FromResult(false)).AsTask().WaitAsync(ProcessTimeout));

        StringAssert.Contains(failure.Message, "42");
        Assert.IsTrue(child.HasExited);
        Assert.AreEqual(42, child.ExitCode);
        await exitedFired.Task.WaitAsync(ProcessTimeout);
    }

    [TestMethod]
    public void JobCreationFailure_FailsClosedWithoutSpawningChild()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var spawned = false;
        var startInfo = CreateShellStartInfo("exit 0", "exit 0");

        var failure = Assert.ThrowsExactly<InvalidOperationException>(() =>
            SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    JobFactory = static () => (null, "simulated CreateJobObject failure"),
                    OnProcessCreatedSuspended = _ => spawned = true,
                }));

        StringAssert.Contains(failure.Message, "simulated CreateJobObject failure");
        Assert.IsFalse(spawned, "Child must never be spawned when job creation fails.");
    }

    [TestMethod]
    public void JobEnrollmentFailure_FailsClosedAndTerminatesSuspendedChild()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var suspendedPid = 0;
        var startInfo = CreatePowerShellStartInfo("Start-Sleep -Seconds 60");
        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;

        var failure = Assert.ThrowsExactly<InvalidOperationException>(() =>
            SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    OnProcessCreatedSuspended = pid => suspendedPid = pid,
                    JobAssigner = static (_, _) => "simulated AssignProcessToJobObject failure",
                }));

        StringAssert.Contains(failure.Message, "simulated AssignProcessToJobObject failure");
        Assert.IsGreaterThan(0, suspendedPid);
        AssertProcessHasExited(suspendedPid);
    }

    [TestMethod]
    public async Task PipeOverflowOnBothStreams_DoesNotDeadlockAndBoundsDiagnosticTails()
    {
        var startInfo = OperatingSystem.IsWindows()
            ? CreatePowerShellStartInfo(
                "$chunk = 'X' * 1024; "
                + "for ($i = 1; $i -le 120; $i++) { "
                + "[Console]::Out.WriteLine(\"OUT-$i-$chunk\"); "
                + "[Console]::Error.WriteLine(\"ERR-$i-$chunk\"); "
                + "}; "
                + "[Console]::Out.WriteLine('L' * 20000); "
                + "[Console]::Error.WriteLine('E' * 20000)")
            : CreateShellStartInfo(
                string.Empty,
                "i=1; while [ $i -le 120 ]; do printf 'OUT-%d-%01024d\\n' $i 0; printf 'ERR-%d-%01024d\\n' $i 0 >&2; i=$((i+1)); done");

        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;

        var stdoutCount = 0;
        var stderrCount = 0;
        var stdoutTail = new DiagnosticTail(maxLines: 8, maxLineChars: 128, maxTotalChars: 512, maxSnippetChars: 200);
        var stderrTail = new DiagnosticTail(maxLines: 8, maxLineChars: 128, maxTotalChars: 512, maxSnippetChars: 200);

        await using var child = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions
            {
                DrainStandardOutput = true,
                DrainStandardError = true,
                StdoutTail = stdoutTail,
                StderrTail = stderrTail,
                StdoutObserver = _ => Interlocked.Increment(ref stdoutCount),
                StderrObserver = _ => Interlocked.Increment(ref stderrCount),
            });

        var exitCode = await child.WaitForExitAsync().WaitAsync(ProcessTimeout);
        await child.StdoutDrain!.Completion.WaitAsync(ProcessTimeout);
        await child.StderrDrain!.Completion.WaitAsync(ProcessTimeout);

        Assert.AreEqual(0, exitCode);
        Assert.IsGreaterThanOrEqualTo(120, Volatile.Read(ref stdoutCount));
        Assert.IsGreaterThanOrEqualTo(120, Volatile.Read(ref stderrCount));

        Assert.IsLessThanOrEqualTo(8, stdoutTail.LineCount);
        Assert.IsLessThanOrEqualTo(512, stdoutTail.TotalChars);
        Assert.IsLessThanOrEqualTo(8, stderrTail.LineCount);
        Assert.IsLessThanOrEqualTo(512, stderrTail.TotalChars);

        var outSnippet = stdoutTail.Snapshot();
        var errSnippet = stderrTail.Snapshot();
        Assert.IsNotNull(outSnippet);
        Assert.IsNotNull(errSnippet);
        Assert.IsLessThanOrEqualTo(201, outSnippet.Length);
        Assert.IsLessThanOrEqualTo(201, errSnippet.Length);
    }

    [TestMethod]
    public async Task DescendantRetainingInheritedPipeAfterRootExit_JobTerminatesBeforePipeDrainEof()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        // Root spawns a grandchild that inherits stdout/stderr handles without redirection, prints
        // the grandchild PID, and exits immediately. Only terminating the Windows Job Object before
        // awaiting pipe EOF reaps the grandchild and unblocks the drains.
        var script =
            "$psi = [System.Diagnostics.ProcessStartInfo]::new('powershell.exe', '-NoProfile -NonInteractive -Command \"Start-Sleep -Seconds 60\"'); "
            + "$psi.UseShellExecute = $false; "
            + "$psi.CreateNoWindow = $true; "
            + "$gc = [System.Diagnostics.Process]::Start($psi); "
            + "[Console]::Out.WriteLine('GRANDCHILD_PID=' + $gc.Id); "
            + "[Console]::Out.Flush(); "
            + "exit 0";

        var startInfo = CreatePowerShellStartInfo(script);
        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;

        var grandchildPidTcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);

        await using var child = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions
            {
                DrainStandardOutput = true,
                DrainStandardError = true,
                StdoutObserver = line =>
                {
                    const string prefix = "GRANDCHILD_PID=";
                    if (line.StartsWith(prefix, StringComparison.Ordinal)
                        && int.TryParse(line.AsSpan(prefix.Length), NumberStyles.Integer, CultureInfo.InvariantCulture, out var pid))
                    {
                        grandchildPidTcs.TrySetResult(pid);
                    }
                },
            });

        var grandchildPid = await grandchildPidTcs.Task.WaitAsync(ProcessTimeout);
        var rootExitCode = await child.WaitForExitAsync().WaitAsync(ProcessTimeout);

        Assert.AreEqual(0, rootExitCode);
        Assert.IsTrue(child.HasExited);
        Assert.IsFalse(
            child.StdoutDrain!.Completion.IsCompleted,
            "Inherited pipe must remain open while grandchild is still alive.");

        await child.TerminateAndWaitAsync().WaitAsync(ProcessTimeout);

        Assert.IsTrue(child.StdoutDrain.Completion.IsCompleted);
        Assert.IsTrue(child.StderrDrain!.Completion.IsCompleted);
        AssertProcessHasExited(grandchildPid);
    }

    [TestMethod]
    public async Task CancelIgnoringChild_TerminateAndWaitKillsProcessTreeAndConcurrentDisposalsShareTask()
    {
        var readyTcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var startInfo = OperatingSystem.IsWindows()
            ? CreatePowerShellStartInfo("[Console]::Out.WriteLine('READY'); [Console]::Out.Flush(); while ($true) { Start-Sleep -Seconds 60 }")
            : CreateShellStartInfo(string.Empty, "trap '' INT TERM; echo READY; while true; do sleep 60; done");

        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;

        var child = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions
            {
                DrainStandardOutput = true,
                DrainStandardError = true,
                StdoutObserver = line =>
                {
                    if (string.Equals(line, "READY", StringComparison.Ordinal))
                    {
                        readyTcs.TrySetResult();
                    }
                },
            });

        try
        {
            await readyTcs.Task.WaitAsync(ProcessTimeout);
            Assert.IsFalse(child.HasExited);
            Assert.IsGreaterThan(0UL, child.ResidentBytes);

            var pid = child.Id;
            var concurrent = new Task[]
            {
                child.TerminateAndWaitAsync(),
                child.TerminateAndWaitAsync(),
                child.DisposeAsync().AsTask(),
                child.DisposeAsync().AsTask(),
            };

            await Task.WhenAll(concurrent).WaitAsync(ProcessTimeout);

            Assert.IsTrue(child.HasExited);
            Assert.IsTrue(child.StdoutDrain!.Completion.IsCompleted);
            Assert.IsTrue(child.StderrDrain!.Completion.IsCompleted);
            AssertProcessHasExited(pid);

            // Idempotent re-disposal after completion.
            await child.DisposeAsync();
        }
        finally
        {
            await child.DisposeAsync();
        }
    }

    [TestMethod]
    public async Task OwnedProtocolStreams_ExposeStdinStdoutWhileDrainingStderr()
    {
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        var startInfo = OperatingSystem.IsWindows()
            ? CreatePowerShellStartInfo(
                "$line = [Console]::In.ReadLine(); "
                + "[Console]::Error.WriteLine('stderr-diagnostic-line'); "
                + "[Console]::Out.WriteLine('ECHO:' + $line); "
                + "[Console]::Out.Flush()")
            : CreateShellStartInfo(string.Empty, "IFS= read -r line; echo stderr-diagnostic-line >&2; printf 'ECHO:%s\\n' \"$line\"");

        startInfo.RedirectStandardInput = true;
        startInfo.RedirectStandardOutput = true;
        startInfo.RedirectStandardError = true;
        startInfo.StandardInputEncoding = utf8NoBom;
        startInfo.StandardOutputEncoding = utf8NoBom;

        await using var child = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions
            {
                DrainStandardOutput = false,
                DrainStandardError = true,
            });

        Assert.IsNotNull(child.StandardInput);
        Assert.IsNotNull(child.StandardOutput);
        Assert.IsNull(child.StdoutDrain);
        Assert.IsNull(child.StandardError);
        Assert.IsNotNull(child.StderrDrain);

        await child.StandardInput.WriteLineAsync("ping-frame");
        var reply = await child.StandardOutput.ReadLineAsync().WaitAsync(ProcessTimeout);

        Assert.AreEqual("ECHO:ping-frame", reply);
        await child.WaitForExitAsync().WaitAsync(ProcessTimeout);
        await child.StderrDrain.Completion.WaitAsync(ProcessTimeout);

        var stderrSnippet = child.StderrTail!.Snapshot();
        Assert.IsNotNull(stderrSnippet);
        StringAssert.Contains(stderrSnippet, "stderr-diagnostic-line");
    }

    [TestMethod]
    public async Task ProcessOutputDrain_IsolatesPerLineObserverExceptions()
    {
        using var reader = new StringReader("line-1\nline-2\nline-3\r\nline-4");
        var observed = new List<string>();
        var errors = new List<Exception>();

        await using var drain = new ProcessOutputDrain(
            reader,
            observer: line =>
            {
                if (string.Equals(line, "line-2", StringComparison.Ordinal))
                {
                    throw new InvalidOperationException("observer boom");
                }

                observed.Add(line);
            },
            onObserverError: errors.Add);

        await drain.Completion.WaitAsync(ProcessTimeout);

        CollectionAssert.AreEqual(new[] { "line-1", "line-3", "line-4" }, observed);
        Assert.AreEqual(1, errors.Count);
        Assert.AreEqual("observer boom", errors[0].Message);
        CollectionAssert.AreEqual(new[] { "line-1", "line-2", "line-3", "line-4" }, drain.Tail.SnapshotLines().ToArray());
    }

    [TestMethod]
    public void DiagnosticTail_EnforcesLineCharAndSnippetCapsNonBlocking()
    {
        var tail = new DiagnosticTail(maxLines: 3, maxLineChars: 10, maxTotalChars: 24, maxSnippetChars: 15);
        Assert.IsNull(tail.Snapshot());

        tail.Append("1234567890EXTRA");
        tail.Append("abcdefghijEXTRA");
        tail.Append("klmnopqrstEXTRA");
        tail.Append("uvwx");

        Assert.IsLessThanOrEqualTo(3, tail.LineCount);
        Assert.IsLessThanOrEqualTo(24, tail.TotalChars);
        Assert.IsTrue(tail.SnapshotLines().All(line => line.Length <= 10));

        var snippet = tail.Snapshot();
        Assert.IsNotNull(snippet);
        Assert.IsLessThanOrEqualTo(16, snippet.Length);
        StringAssert.EndsWith(snippet, "…");
    }

    [TestMethod]
    public async Task WorkerRequestGate_ShutdownRejectsNewCancelsWaitersAndAwaitsActiveLease()
    {
        var gate = new WorkerRequestGate();
        var activeLease = await gate.EnterAsync();

        var waiter1 = gate.EnterAsync().AsTask();
        var waiter2 = gate.EnterAsync().AsTask();

        Assert.IsTrue(gate.IsActive);
        Assert.AreEqual(2, gate.WaitingCount);
        Assert.IsFalse(waiter1.IsCompleted);
        Assert.IsFalse(waiter2.IsCompleted);

        var shutdown1 = gate.ShutdownAndDrainAsync().AsTask();
        var shutdown2 = gate.DisposeAsync().AsTask();

        await Assert.ThrowsExactlyAsync<TaskCanceledException>(() => waiter1.WaitAsync(ProcessTimeout));
        await Assert.ThrowsExactlyAsync<TaskCanceledException>(() => waiter2.WaitAsync(ProcessTimeout));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(() => gate.EnterAsync().AsTask());

        Assert.IsFalse(shutdown1.IsCompleted, "Shutdown must await active lease release.");
        Assert.IsFalse(shutdown2.IsCompleted, "Concurrent disposal must share the same drain wait.");

        activeLease.Dispose();
        await Task.WhenAll(shutdown1, shutdown2).WaitAsync(ProcessTimeout);

        // Idempotent second release on the same lease must not throw.
        activeLease.Dispose();
        Assert.IsFalse(gate.IsActive);
    }

    [TestMethod]
    public async Task WorkerRequestGate_IdempotentReleaseAndWaiterCancellationPreserveSingleFlight()
    {
        await using var gate = new WorkerRequestGate();
        var lease1 = await gate.EnterAsync();

        using var cancelledWaiterCts = new CancellationTokenSource();
        var cancelledWaiter = gate.EnterAsync(cancelledWaiterCts.Token).AsTask();
        var liveWaiter = gate.EnterAsync().AsTask();

        await cancelledWaiterCts.CancelAsync();
        await Assert.ThrowsExactlyAsync<TaskCanceledException>(() => cancelledWaiter.WaitAsync(ProcessTimeout));

        lease1.Dispose();
        var lease2 = await liveWaiter.WaitAsync(ProcessTimeout);

        var queuedBehindLease2 = gate.EnterAsync().AsTask();
        Assert.IsFalse(queuedBehindLease2.IsCompleted);

        // Releasing lease1 a second time must be a no-op and never release lease2's slot.
        lease1.Dispose();
        Assert.IsFalse(queuedBehindLease2.IsCompleted);

        lease2.Dispose();
        using var lease3 = await queuedBehindLease2.WaitAsync(ProcessTimeout);
        Assert.IsTrue(gate.IsActive);
    }

    [TestMethod]
    public async Task WorkerReadiness_UsesAdaptiveBackoffAndSingleDeadlineDeterministically()
    {
        var clock = new SteppingTimeProvider();
        var neverExits = new TaskCompletionSource();
        var probes = 0;

        var waitTask = WorkerReadiness.WaitAsync(
            neverExits.Task,
            static () => null,
            "backoff-worker",
            TimeSpan.FromSeconds(10),
            _ =>
            {
                probes++;
                return ValueTask.FromResult(probes >= 6);
            },
            clock,
            CancellationToken.None).AsTask();

        // First timer is the single deadline (10s).
        var deadlineDue = await clock.WaitForNextTimerAsync(ProcessTimeout);
        Assert.AreEqual(TimeSpan.FromSeconds(10), deadlineDue);

        var expectedDelays = new[]
        {
            TimeSpan.FromMilliseconds(20),
            TimeSpan.FromMilliseconds(40),
            TimeSpan.FromMilliseconds(80),
            TimeSpan.FromMilliseconds(100),
            TimeSpan.FromMilliseconds(100),
        };

        foreach (var expected in expectedDelays)
        {
            var recorded = await clock.WaitForNextTimerAsync(ProcessTimeout);
            Assert.AreEqual(expected, recorded);
            clock.Advance(expected);
        }

        await waitTask.WaitAsync(ProcessTimeout);
        Assert.AreEqual(6, probes);
    }

    [TestMethod]
    public async Task WorkerReadiness_ThrowsTimeoutAtSingleDeadlineAndCancelsOnCallerToken()
    {
        var clock = new SteppingTimeProvider();
        var neverExits = new TaskCompletionSource();

        var timeoutTask = WorkerReadiness.WaitAsync(
            neverExits.Task,
            static () => null,
            "slow-worker",
            TimeSpan.FromMilliseconds(50),
            static _ => ValueTask.FromResult(false),
            clock,
            CancellationToken.None).AsTask();

        _ = await clock.WaitForNextTimerAsync(ProcessTimeout); // 50ms deadline
        _ = await clock.WaitForNextTimerAsync(ProcessTimeout); // 20ms backoff
        clock.Advance(TimeSpan.FromMilliseconds(50));

        await Assert.ThrowsExactlyAsync<TimeoutException>(() => timeoutTask.WaitAsync(ProcessTimeout));

        var cancelClock = new SteppingTimeProvider();
        using var cts = new CancellationTokenSource();
        var cancelTask = WorkerReadiness.WaitAsync(
            neverExits.Task,
            static () => null,
            "cancel-worker",
            TimeSpan.FromSeconds(10),
            static _ => ValueTask.FromResult(false),
            cancelClock,
            cts.Token).AsTask();

        _ = await cancelClock.WaitForNextTimerAsync(ProcessTimeout);
        _ = await cancelClock.WaitForNextTimerAsync(ProcessTimeout);
        await cts.CancelAsync();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(() => cancelTask.WaitAsync(ProcessTimeout));

        // Process exiting mid-probe must cancel the in-flight probe immediately and report early exit.
        var midProbeExited = new TaskCompletionSource();
        var probeEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var midProbeTask = WorkerReadiness.WaitAsync(
            midProbeExited.Task,
            static () => 99,
            "mid-probe-worker",
            TimeSpan.FromSeconds(10),
            async ct =>
            {
                probeEntered.TrySetResult();
                await Task.Delay(Timeout.InfiniteTimeSpan, ct);
                return false;
            },
            TimeProvider.System,
            CancellationToken.None).AsTask();

        await probeEntered.Task.WaitAsync(ProcessTimeout);
        midProbeExited.TrySetResult();

        var exitFailure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            () => midProbeTask.WaitAsync(ProcessTimeout));
        StringAssert.Contains(exitFailure.Message, "99");
    }

    [TestMethod]
    public void WorkerLoopbackHttp_CreatesProxyDisabledInfiniteTimeoutClients()
    {
        using var handler = WorkerLoopbackHttp.CreateHandler();
        Assert.IsFalse(handler.UseProxy);

        using var bare = WorkerLoopbackHttp.Create();
        Assert.AreEqual(Timeout.InfiniteTimeSpan, bare.Timeout);

        using var authenticated = WorkerLoopbackHttp.Create(18080, "secret-token");
        Assert.AreEqual(Timeout.InfiniteTimeSpan, authenticated.Timeout);
        Assert.AreEqual(new Uri("http://127.0.0.1:18080/"), authenticated.BaseAddress);
        Assert.AreEqual("Bearer", authenticated.DefaultRequestHeaders.Authorization?.Scheme);
        Assert.AreEqual("secret-token", authenticated.DefaultRequestHeaders.Authorization?.Parameter);
    }

    [TestMethod]
    public void SystemMemoryProbe_ReportsConsistentTotals()
    {
        var (total, free) = SystemMemoryProbe.Read();

        Assert.IsGreaterThan(0UL, total);
        Assert.IsLessThanOrEqualTo(total, free);
    }

    private static ProcessStartInfo CreateShellStartInfo(string windowsArgs, string unixArgs)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = OperatingSystem.IsWindows() ? "cmd.exe" : "/bin/sh",
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        if (OperatingSystem.IsWindows())
        {
            startInfo.ArgumentList.Add("/d");
            startInfo.ArgumentList.Add("/c");
            startInfo.ArgumentList.Add(windowsArgs);
        }
        else
        {
            startInfo.ArgumentList.Add("-c");
            startInfo.ArgumentList.Add(unixArgs);
        }

        return startInfo;
    }

    private static ProcessStartInfo CreatePowerShellStartInfo(string script)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = OperatingSystem.IsWindows() ? "powershell.exe" : "pwsh",
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        startInfo.ArgumentList.Add("-NoProfile");
        startInfo.ArgumentList.Add("-NonInteractive");
        startInfo.ArgumentList.Add("-Command");
        startInfo.ArgumentList.Add(script);
        return startInfo;
    }

    private static void AssertProcessHasExited(int pid)
    {
        try
        {
            using var process = Process.GetProcessById(pid);
            if (!process.HasExited)
            {
                Assert.IsTrue(process.WaitForExit(3000), $"Expected process {pid} to have exited.");
            }
        }
        catch (ArgumentException)
        {
            // Process no longer exists.
        }
    }

    private sealed class SteppingTimeProvider : TimeProvider
    {
        private readonly Lock _sync = new();
        private readonly List<SteppingTimer> _timers = [];
        private readonly Queue<TimeSpan> _registeredDueTimes = new();
        private readonly Queue<TaskCompletionSource<TimeSpan>> _waiters = new();
        private DateTimeOffset _now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

        public override DateTimeOffset GetUtcNow()
        {
            lock (_sync)
            {
                return _now;
            }
        }

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            var timer = new SteppingTimer(this, callback, state);
            TaskCompletionSource<TimeSpan>? waiter = null;

            lock (_sync)
            {
                timer.DueAt = dueTime < TimeSpan.Zero ? DateTimeOffset.MaxValue : _now + dueTime;
                _timers.Add(timer);

                if (_waiters.Count > 0)
                {
                    waiter = _waiters.Dequeue();
                }
                else
                {
                    _registeredDueTimes.Enqueue(dueTime);
                }
            }

            waiter?.TrySetResult(dueTime);
            FireDue();
            return timer;
        }

        public Task<TimeSpan> WaitForNextTimerAsync(TimeSpan timeout)
        {
            lock (_sync)
            {
                if (_registeredDueTimes.Count > 0)
                {
                    return Task.FromResult(_registeredDueTimes.Dequeue());
                }

                var waiter = new TaskCompletionSource<TimeSpan>(TaskCreationOptions.RunContinuationsAsynchronously);
                _waiters.Enqueue(waiter);
                return waiter.Task.WaitAsync(timeout);
            }
        }

        public void Advance(TimeSpan by)
        {
            lock (_sync)
            {
                _now += by;
            }

            FireDue();
        }

        private void Remove(SteppingTimer timer)
        {
            lock (_sync)
            {
                _timers.Remove(timer);
            }
        }

        private void FireDue()
        {
            List<SteppingTimer> due;
            lock (_sync)
            {
                due = [.. _timers.Where(timer => timer.DueAt <= _now)];
                foreach (var timer in due)
                {
                    _timers.Remove(timer);
                }
            }

            foreach (var timer in due)
            {
                timer.Fire();
            }
        }

        private sealed class SteppingTimer(SteppingTimeProvider owner, TimerCallback callback, object? state) : ITimer
        {
            public DateTimeOffset DueAt { get; set; }

            public bool Change(TimeSpan dueTime, TimeSpan period) => true;

            public void Fire() => _ = Task.Run(() => callback(state));

            public void Dispose() => owner.Remove(this);

            public ValueTask DisposeAsync()
            {
                Dispose();
                return ValueTask.CompletedTask;
            }
        }
    }
}
