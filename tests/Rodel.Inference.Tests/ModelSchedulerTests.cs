// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Assertions on what the scheduler actually does with the decisions the policy reaches.
/// </summary>
/// <remarks>
/// The runtime is scripted and the clock is controlled, so nothing here launches a process, touches
/// a device or sleeps. Every wait is on a signal the code under test raises.
/// </remarks>
[TestClass]
public sealed class ModelSchedulerTests
{
    private static readonly ModelArtifacts Small = new(@"C:\models\small.gguf");
    private static readonly ModelArtifacts Tiny = new(@"C:\models\tiny.gguf");
    private static readonly ModelArtifacts Large = new(@"C:\models\large.gguf");

    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    private static ScriptedRuntime Runtime(ulong freeBytes = 24 * SchedulerFixtures.Gib)
    {
        var runtime = new ScriptedRuntime
        {
            Hardware = SchedulerFixtures.Gpu(freeBytes, totalBytes: 24 * SchedulerFixtures.Gib),
        };

        runtime.Register(Small.ModelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));
        runtime.Register(Tiny.ModelPath, SchedulerFixtures.Model(1 * SchedulerFixtures.Gib));
        runtime.Register(Large.ModelPath, SchedulerFixtures.Model(23 * SchedulerFixtures.Gib));
        return runtime;
    }

    // ---- Residency and reuse -----------------------------------------------------------------

    [TestMethod]
    public async Task AcquireAsync_ReusesALoadedWorkerRatherThanStartingASecond()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        using (var first = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()))
        using (var second = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()))
        {
            Assert.AreSame(first.Worker, second.Worker);
            Assert.AreEqual(AdmissionOutcome.Reuse, second.Plan.Outcome);
        }

        Assert.AreEqual(1, runtime.Launched.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_HoldsOneModelUnderTwoSetsOfOptionsWhenBothFit()
    {
        // Refusing this is what makes two clients that disagree about one setting reload the model
        // on every switch: ollama#8903. Both fit, so both stay.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        using var first = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions { ContextLength = 4096 });
        using var second = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions { ContextLength = 8192 });

        Assert.AreNotSame(first.Worker, second.Worker);
        Assert.AreEqual(2, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_ReusesAcrossADifferentKeepAliveWithoutRestarting()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        using var first = await scheduler.AcquireAsync(
            model,
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) });

        using var second = await scheduler.AcquireAsync(
            model,
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromHours(24) });

        Assert.AreSame(first.Worker, second.Worker);
        Assert.AreEqual(1, runtime.Launched.Count);
        Assert.AreEqual(TimeSpan.FromHours(24), scheduler.Residents[0].LoadOptions.KeepAlive);
    }

    [TestMethod]
    public async Task AcquireAsync_ReplacesAWorkerThatDiedWhileItWasResident()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        using (var lease = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions()))
        {
            ((FakeWorker)lease.Worker).IsHealthy = false;
        }

        using var next = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());

        Assert.AreEqual(2, runtime.Launched.Count);
        Assert.AreNotEqual(AdmissionOutcome.Reuse, next.Plan.Outcome);
    }

    // ---- Keep-alive --------------------------------------------------------------------------

    [TestMethod]
    public async Task KeepAlive_UnloadsAWorkerThatHasBeenIdleForItsDuration()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);

        var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) });

        var worker = (FakeWorker)lease.Worker;
        lease.Dispose();

        time.Advance(TimeSpan.FromMinutes(4));
        Assert.IsFalse(worker.Disposed.IsCompleted);

        time.Advance(TimeSpan.FromMinutes(1));
        await worker.Disposed.WaitAsync(Patience);
    }

    [TestMethod]
    public async Task KeepAlive_DoesNotExpireAWorkerThatIsStillLeased()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);

        using var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromSeconds(1) });

        time.Advance(TimeSpan.FromHours(1));

        Assert.IsFalse(((FakeWorker)lease.Worker).Disposed.IsCompleted);
        Assert.AreEqual(1, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task KeepAlive_OfZeroUnloadsAsSoonAsTheLastLeaseIsReturned()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.Zero });

        var worker = (FakeWorker)lease.Worker;
        lease.Dispose();

        await worker.Disposed.WaitAsync(Patience);
    }

    [TestMethod]
    public async Task KeepAlive_BelowZeroHoldsTheModelIndefinitely()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);

        var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromSeconds(-1) });

        var worker = (FakeWorker)lease.Worker;
        lease.Dispose();
        time.Advance(TimeSpan.FromDays(30));

        Assert.IsFalse(worker.Disposed.IsCompleted);
        Assert.AreEqual(1, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task KeepAlive_RestartsTheClockWhenTheModelIsUsedAgain()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);
        var options = new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) };

        var first = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, options);
        var worker = (FakeWorker)first.Worker;
        first.Dispose();

        time.Advance(TimeSpan.FromMinutes(4));
        var second = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, options);
        second.Dispose();

        time.Advance(TimeSpan.FromMinutes(4));
        Assert.IsFalse(worker.Disposed.IsCompleted);

        time.Advance(TimeSpan.FromMinutes(1));
        await worker.Disposed.WaitAsync(Patience);
    }

    // ---- Eviction ----------------------------------------------------------------------------

    [TestMethod]
    public async Task AcquireAsync_UnloadsAResidentModelToMakeRoom()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var small = await scheduler.AcquireAsync(SchedulerFixtures.Id("small"), Small, new ModelLoadOptions());
        var evicted = (FakeWorker)small.Worker;
        small.Dispose();

        // The 2 GiB model is resident, so 22 of 24 GiB are free and the 23 GiB model does not fit
        // until it is unloaded.
        runtime.Hardware = SchedulerFixtures.Gpu(
            22 * SchedulerFixtures.Gib,
            totalBytes: 24 * SchedulerFixtures.Gib);

        using var large = await scheduler.AcquireAsync(SchedulerFixtures.Id("large"), Large, new ModelLoadOptions());

        Assert.AreEqual(AdmissionOutcome.Evict, large.Plan.Outcome);
        await evicted.Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_WaitsForABusyModelInsteadOfInterruptingIt()
    {
        // The scheduler must not take the memory from a request in flight. It waits, and the load
        // proceeds the moment the lease comes back - llama.cpp#21678, fixed the same way in #23640.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var busy = await scheduler.AcquireAsync(SchedulerFixtures.Id("small"), Small, new ModelLoadOptions());
        var held = (FakeWorker)busy.Worker;

        runtime.Hardware = SchedulerFixtures.Gpu(
            22 * SchedulerFixtures.Gib,
            totalBytes: 24 * SchedulerFixtures.Gib);

        var pending = scheduler.AcquireAsync(SchedulerFixtures.Id("large"), Large, new ModelLoadOptions());

        // That the wait is correct rather than merely slow is asserted on the pure policy
        // (Decide_WaitsWhenOnlyABusyModelHoldsTheMemory); here the point is that the worker serving
        // a live lease is still alive when the second request is admitted.
        Assert.IsFalse(pending.IsCompleted);
        Assert.IsFalse(held.Disposed.IsCompleted);

        busy.Dispose();

        using var large = await pending.WaitAsync(Patience);
        await held.Disposed.WaitAsync(Patience);
        Assert.AreEqual(AdmissionOutcome.Evict, large.Plan.Outcome);
    }

    [TestMethod]
    public async Task DisposeAsync_TearsDownEveryResidentWorker()
    {
        var runtime = Runtime();
        var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var first = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions());
        var second = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("b"),
            Small,
            new ModelLoadOptions { ContextLength = 4096 });

        first.Dispose();
        second.Dispose();
        await scheduler.DisposeAsync();

        await ((FakeWorker)first.Worker).Disposed.WaitAsync(Patience);
        await ((FakeWorker)second.Worker).Disposed.WaitAsync(Patience);
    }

    // ---- Failure handling --------------------------------------------------------------------

    [TestMethod]
    public async Task AcquireAsync_RetriesOnceWithOneSettingReducedWhenAPinnedLoadFails()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        runtime.FailNextLaunch();

        using var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { ContextLength = 8192 });

        Assert.AreEqual(2, runtime.Attempts.Count);
        Assert.AreEqual(8192, runtime.Attempts[0].ContextLength);
        Assert.AreEqual(4096, runtime.Attempts[1].ContextLength);
        StringAssert.Contains(lease.Plan.Explanation, "retried with --ctx 4096");
    }

    [TestMethod]
    public async Task AcquireAsync_DoesNotSecondGuessTheWorkerWhenNothingWasPinned()
    {
        // With no parameter pinned, llama-server has already fitted the load with a view of the
        // model this process does not have. Stepping down from here is a worse guess dressed as a
        // better one.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        runtime.FailNextLaunch();

        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()));

        Assert.AreEqual(1, runtime.Attempts.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_StopsAfterOneReducedRetry()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        runtime.FailNextLaunch();
        runtime.FailNextLaunch();

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(
                SchedulerFixtures.Id("a"),
                Small,
                new ModelLoadOptions { ContextLength = 8192 }));

        Assert.AreEqual(2, runtime.Attempts.Count);
        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, failure.Error.Kind);
        StringAssert.Contains(failure.Message, "--ctx 4096");
    }

    [TestMethod]
    public async Task AcquireAsync_RefusesToRelaunchAFailingModelUntilTheBackoffHasElapsed()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);
        runtime.FailNextLaunch();

        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()));

        var refused = await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()));

        // Still one attempt: the second request never reached the runtime.
        Assert.AreEqual(1, runtime.Attempts.Count);
        StringAssert.Contains(refused.Message, "not retrying");

        time.Advance(CrashBackoff.Delay(1));
        using var recovered = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions());

        Assert.AreEqual(2, runtime.Attempts.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_DoesNotShareLaunchBackoffAcrossWorkerPurposes()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime);
        runtime.FailNextLaunch();

        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(
                SchedulerFixtures.Id("a"),
                Small,
                new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize }));

        using var generated = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { Purpose = WorkerPurpose.Generate });

        Assert.AreEqual(2, runtime.Attempts.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_ForgetsTheFailureCountAfterASuccessfulStart()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);
        runtime.FailNextLaunch();

        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()));

        time.Advance(CrashBackoff.Delay(1));
        var lease = await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions());
        lease.Dispose();
        await scheduler.DisposeAsync();

        var fresh = new ModelScheduler(runtime, time);
        runtime.FailNextLaunch();
        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            fresh.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions()));

        await fresh.DisposeAsync();
        Assert.AreEqual(3, runtime.Attempts.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_LoadsWithoutAPlanWhenNoBackendReportsDevices()
    {
        var runtime = Runtime();
        runtime.Hardware = null;
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        using var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions());

        Assert.AreEqual(AdmissionOutcome.Load, lease.Plan.Outcome);
        StringAssert.Contains(lease.Plan.Explanation, "without a memory plan");
    }

    // ---- Lifecycle, ownership, identity, and edge-case regressions ---------------------------

    [TestMethod]
    public async Task DisposeAsync_ConcurrentlyCancelsWaitingAndQueuedAcquisitionsDrainsInFlightAndRejectsPostStoppingPublication()
    {
        var largeEstimated = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var inFlightLaunchStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allowInFlightLaunchFinish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        var runtime = Runtime();
        runtime.OnEstimate = (info, _, _) =>
        {
            if (info.FileSizeBytes == 23 * SchedulerFixtures.Gib)
            {
                largeEstimated.TrySetResult();
            }
        };
        runtime.BeforeStartWorkerAsync = (model, _, _) =>
        {
            if (model.Name == "inflight")
            {
                inFlightLaunchStarted.TrySetResult();

                // Deliberately ignore cancellationToken to prove post-Stopping publication is
                // rejected atomically and the unowned worker is disposed before shutdown finishes.
                return new ValueTask(allowInFlightLaunchFinish.Task);
            }

            return ValueTask.CompletedTask;
        };

        var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var busyLease = await scheduler.AcquireAsync(SchedulerFixtures.Id("small"), Small, new ModelLoadOptions());
        var smallWorker = (FakeWorker)busyLease.Worker;

        runtime.Hardware = SchedulerFixtures.Gpu(22 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);

        // 1. Waiting acquisition parked on _idle (outside admission gate).
        var waitingOnIdle = scheduler.AcquireAsync(SchedulerFixtures.Id("large"), Large, new ModelLoadOptions());
        await largeEstimated.Task.WaitAsync(Patience);

        // 2. In-flight acquisition holding admission gate inside StartWorkerAsync.
        var inFlightLaunch = scheduler.AcquireAsync(SchedulerFixtures.Id("inflight"), Tiny, new ModelLoadOptions());
        await inFlightLaunchStarted.Task.WaitAsync(Patience);

        // 3. Queued acquisition waiting on the admission gate behind inFlightLaunch.
        var queuedOnAdmission = scheduler.AcquireAsync(SchedulerFixtures.Id("queued"), Tiny, new ModelLoadOptions());

        // Concurrent DisposeAsync callers must share one shutdown task.
        var dispose1 = scheduler.DisposeAsync().AsTask();
        var dispose2 = scheduler.DisposeAsync().AsTask();

        await Assert.ThrowsAsync<OperationCanceledException>(() => waitingOnIdle.WaitAsync(Patience));
        await Assert.ThrowsAsync<OperationCanceledException>(() => queuedOnAdmission.WaitAsync(Patience));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("late"), Tiny, new ModelLoadOptions()));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(() =>
            scheduler.UnloadAsync(SchedulerFixtures.Id("small")).AsTask());

        Assert.IsFalse(dispose1.IsCompleted, "shutdown must drain in-flight acquisitions before completing");
        Assert.IsFalse(dispose2.IsCompleted, "concurrent shutdown callers must share the same completion");

        allowInFlightLaunchFinish.TrySetResult();

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(() => inFlightLaunch.WaitAsync(Patience));
        await Task.WhenAll(dispose1, dispose2).WaitAsync(Patience);

        var unownedWorker = runtime.Launched.Single(w => w.Model.Name == "inflight");
        await unownedWorker.Disposed.WaitAsync(Patience);
        await smallWorker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, unownedWorker.DisposeCount);
        Assert.AreEqual(1, smallWorker.DisposeCount);

        // Subsequent DisposeAsync and late lease release must remain idempotent and safe.
        await scheduler.DisposeAsync();
        busyLease.Dispose();
    }

    [TestMethod]
    public async Task AcquireAsync_DisposesStartedWorkerWhenCollectMetricsCancels()
    {
        var metricsEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var runtime = Runtime();
        runtime.OnCollectMetricsAsync = async (_, ct) =>
        {
            metricsEntered.TrySetResult();
            await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        };

        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        using var cts = new CancellationTokenSource();

        var acquiring = scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions(), cts.Token);
        await metricsEntered.Task.WaitAsync(Patience);

        await cts.CancelAsync();
        await Assert.ThrowsAsync<OperationCanceledException>(() => acquiring.WaitAsync(Patience));

        Assert.AreEqual(1, runtime.Launched.Count);
        await runtime.Launched[0].Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, runtime.Launched[0].DisposeCount);
        Assert.AreEqual(0, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_DisposesRetriedWorkerWhenCollectMetricsCancels()
    {
        var metricsEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var runtime = Runtime();
        runtime.FailNextLaunch();
        runtime.OnCollectMetricsAsync = async (_, ct) =>
        {
            metricsEntered.TrySetResult();
            await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        };

        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        using var cts = new CancellationTokenSource();

        var acquiring = scheduler.AcquireAsync(
            SchedulerFixtures.Id("a"),
            Small,
            new ModelLoadOptions { ContextLength = 8192 },
            cts.Token);

        await metricsEntered.Task.WaitAsync(Patience);
        await cts.CancelAsync();
        await Assert.ThrowsAsync<OperationCanceledException>(() => acquiring.WaitAsync(Patience));

        Assert.AreEqual(2, runtime.Attempts.Count);
        Assert.AreEqual(1, runtime.Launched.Count);
        await runtime.Launched[0].Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, runtime.Launched[0].DisposeCount);
        Assert.AreEqual(0, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_EvictsResidentWhoseKeepAliveChangedOnReuse()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var smallId = SchedulerFixtures.Id("small");

        var first = await scheduler.AcquireAsync(
            smallId,
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) });
        var smallWorker = (FakeWorker)first.Worker;
        first.Dispose();

        // Reuse updates KeepAlive on the resident without restarting the worker.
        var reused = await scheduler.AcquireAsync(
            smallId,
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromHours(24) });
        Assert.AreSame(smallWorker, reused.Worker);
        reused.Dispose();

        runtime.Hardware = SchedulerFixtures.Gpu(22 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);

        using var large = await scheduler.AcquireAsync(SchedulerFixtures.Id("large"), Large, new ModelLoadOptions());

        Assert.AreEqual(AdmissionOutcome.Evict, large.Plan.Outcome);
        await smallWorker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, scheduler.Residents.Count);
        Assert.AreEqual("large", scheduler.Residents[0].Model.Name);
    }

    [TestMethod]
    public async Task AcquireAsync_RefusesBackoffBeforeProbingHardwareOrEvictingHealthyResidents()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);

        // Place model "broken" into crash backoff while no residents exist.
        runtime.FailNextLaunch();
        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("broken"), Large, new ModelLoadOptions()));

        // Load a healthy resident that would have to be evicted if "broken" planned admission.
        var healthy = await scheduler.AcquireAsync(SchedulerFixtures.Id("healthy"), Small, new ModelLoadOptions());
        var healthyWorker = (FakeWorker)healthy.Worker;
        healthy.Dispose();

        runtime.Hardware = SchedulerFixtures.Gpu(22 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);
        var probesBefore = runtime.ProbeCalls;

        var refused = await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("broken"), Large, new ModelLoadOptions()));

        StringAssert.Contains(refused.Message, "not retrying");
        Assert.AreEqual(probesBefore, runtime.ProbeCalls, "backoff must reject before probing hardware");
        Assert.IsFalse(healthyWorker.Disposed.IsCompleted, "backoff must not evict healthy residents");
        Assert.AreEqual(1, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task KeepAlive_IgnoresStaleExpiryCallbackAfterReuseAndRelease()
    {
        var runtime = Runtime();
        var clock = new ManualTimerTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, clock);
        var model = SchedulerFixtures.Id("a");
        var options = new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) };

        var first = await scheduler.AcquireAsync(model, Small, options);
        var worker = (FakeWorker)first.Worker;
        first.Dispose();

        Assert.AreEqual(1, clock.Timers.Count);
        var staleTimer = clock.Timers[0];

        clock.Advance(TimeSpan.FromMinutes(4));
        var second = await scheduler.AcquireAsync(model, Small, options);
        Assert.IsTrue(staleTimer.IsDisposed);
        second.Dispose();

        Assert.AreEqual(2, clock.Timers.Count);
        var currentTimer = clock.Timers[1];

        // Simulate stale timer delivery after the original 5-minute deadline elapsed.
        clock.Advance(TimeSpan.FromMinutes(1));
        staleTimer.Fire();

        Assert.IsFalse(worker.DisposeStarted.IsCompleted, "stale expiry generation must be ignored");
        Assert.AreEqual(1, scheduler.Residents.Count);

        // Advance to the refreshed deadline and fire the current generation timer.
        clock.Advance(TimeSpan.FromMinutes(4));
        currentTimer.Fire();

        await worker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(0, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_HonorsCallerCancellationBeforeFastReusePath()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        var initial = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        initial.Dispose();

        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync();

        await Assert.ThrowsAsync<OperationCanceledException>(() =>
            scheduler.AcquireAsync(model, Small, new ModelLoadOptions(), cancelled.Token));

        Assert.AreEqual(1, scheduler.Residents.Count);
        Assert.AreEqual(0, scheduler.Residents[0].ActiveLeases);

        // Non-cancelled callers can still reuse the resident normally.
        using var reused = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        Assert.AreEqual(AdmissionOutcome.Reuse, reused.Plan.Outcome);
        Assert.AreEqual(1, runtime.Launched.Count);
    }

    [TestMethod]
    public async Task AcquireAsync_ReleasesAdmissionGateWhileWaitingForBusyModelSoUnrelatedFittingModelLoads()
    {
        var largeEstimated = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var runtime = Runtime();
        runtime.OnEstimate = (info, _, _) =>
        {
            if (info.FileSizeBytes == 23 * SchedulerFixtures.Gib)
            {
                largeEstimated.TrySetResult();
            }
        };

        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        var busySmall = await scheduler.AcquireAsync(SchedulerFixtures.Id("small"), Small, new ModelLoadOptions());
        runtime.Hardware = SchedulerFixtures.Gpu(22 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);

        // Large needs busySmall's memory and waits on _idle.
        var largePending = scheduler.AcquireAsync(SchedulerFixtures.Id("large"), Large, new ModelLoadOptions());
        await largeEstimated.Task.WaitAsync(Patience);

        // Unrelated Tiny model fits in the 22 GiB free and must NOT block behind Large.
        var tinyLease = await scheduler.AcquireAsync(SchedulerFixtures.Id("tiny"), Tiny, new ModelLoadOptions()).WaitAsync(Patience);
        Assert.IsFalse(largePending.IsCompleted);
        Assert.AreEqual(2, scheduler.Residents.Count);

        // After Tiny and Small finish, Large recomputes admission against current residents and loads.
        tinyLease.Dispose();
        busySmall.Dispose();

        using var largeLease = await largePending.WaitAsync(Patience);
        Assert.AreEqual(AdmissionOutcome.Evict, largeLease.Plan.Outcome);
    }

    [TestMethod]
    public async Task AcquireAsync_NormalizesSpeculationDefaultMaxDraftTokensAcrossReuseAndBackoff()
    {
        var runtime = Runtime();
        var time = new TestTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, time);

        var implicitNgram = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.NgramSimple },
        };
        var explicitNgram = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.NgramSimple, MaxDraftTokens = 48 },
        };

        using (var first = await scheduler.AcquireAsync(SchedulerFixtures.Id("spec"), Small, implicitNgram))
        using (var second = await scheduler.AcquireAsync(SchedulerFixtures.Id("spec"), Small, explicitNgram))
        {
            Assert.AreSame(first.Worker, second.Worker);
            Assert.AreEqual(AdmissionOutcome.Reuse, second.Plan.Outcome);
        }

        Assert.AreEqual(1, runtime.Launched.Count);

        // Backoff also shares normalized WorkerKey between implicit and explicit default 48.
        runtime.FailNextLaunch();
        await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("failing-spec"), Small, implicitNgram));

        var refused = await Assert.ThrowsExactlyAsync<ModelLoadException>(() =>
            scheduler.AcquireAsync(SchedulerFixtures.Id("failing-spec"), Small, explicitNgram));

        StringAssert.Contains(refused.Message, "not retrying");
        Assert.AreEqual(2, runtime.Attempts.Count);
    }

    [TestMethod]
    public async Task KeepAlive_ExtremeDurationRearmsWithinTimerBoundsAndWorksWithSystemTimeProvider()
    {
        var maxSystemDelay = TimeSpan.FromTicks((long)(uint.MaxValue - 1) * TimeSpan.TicksPerMillisecond);

        // Verify TimeProvider.System accepts >49.7-day and TimeSpan.MaxValue KeepAlive without throwing.
        var systemRuntime = Runtime();
        await using (var systemScheduler = new ModelScheduler(systemRuntime, TimeProvider.System))
        {
            (await systemScheduler.AcquireAsync(
                SchedulerFixtures.Id("hundred-days"),
                Small,
                new ModelLoadOptions { KeepAlive = TimeSpan.FromDays(100) })).Dispose();

            (await systemScheduler.AcquireAsync(
                SchedulerFixtures.Id("max-value"),
                Tiny,
                new ModelLoadOptions { KeepAlive = TimeSpan.MaxValue })).Dispose();

            Assert.AreEqual(2, systemScheduler.Residents.Count);
        }

        // Verify bounded multi-leg rearming expires only after the full 100-day duration elapses.
        var runtime = Runtime();
        var clock = new ManualTimerTimeProvider();
        await using var scheduler = new ModelScheduler(runtime, clock);

        var lease = await scheduler.AcquireAsync(
            SchedulerFixtures.Id("long-lived"),
            Small,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromDays(100) });
        var worker = (FakeWorker)lease.Worker;
        lease.Dispose();

        Assert.AreEqual(1, clock.Timers.Count);
        Assert.IsLessThanOrEqualTo(maxSystemDelay, clock.Timers[0].DueTime);

        clock.Advance(clock.Timers[0].DueTime);
        clock.Timers[0].Fire();
        Assert.IsFalse(worker.DisposeStarted.IsCompleted, "first bounded leg must rearm rather than expire early");
        Assert.AreEqual(2, clock.Timers.Count);
        Assert.IsLessThanOrEqualTo(maxSystemDelay, clock.Timers[1].DueTime);

        clock.Advance(clock.Timers[1].DueTime);
        clock.Timers[1].Fire();
        Assert.IsFalse(worker.DisposeStarted.IsCompleted, "second bounded leg must rearm for remaining time");
        Assert.AreEqual(3, clock.Timers.Count);
        Assert.IsLessThanOrEqualTo(maxSystemDelay, clock.Timers[2].DueTime);

        clock.Advance(clock.Timers[2].DueTime);
        clock.Timers[2].Fire();
        await worker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(0, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task LeaseDispose_UpdatesAccountingAndSignalsIdleEvenWhenTimerSchedulingFails()
    {
        var largeEstimated = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var runtime = Runtime();
        runtime.OnEstimate = (info, _, _) =>
        {
            if (info.FileSizeBytes == 23 * SchedulerFixtures.Gib)
            {
                largeEstimated.TrySetResult();
            }
        };

        await using var scheduler = new ModelScheduler(runtime, new ThrowingTimerTimeProvider());

        // First verify lease release updates ActiveLeases even when timer creation fails.
        var standalone = await scheduler.AcquireAsync(SchedulerFixtures.Id("standalone"), Tiny, new ModelLoadOptions());
        Assert.ThrowsExactly<InvalidOperationException>(() => standalone.Dispose());
        Assert.AreEqual(0, scheduler.Residents.Single(r => r.Model.Name == "standalone").ActiveLeases);
        Assert.AreEqual(1, await scheduler.UnloadAsync(SchedulerFixtures.Id("standalone")));

        // Next verify _idle is still signaled when timer creation fails, unblocking a waiting acquisition.
        var busySmall = await scheduler.AcquireAsync(SchedulerFixtures.Id("small"), Small, new ModelLoadOptions());
        runtime.Hardware = SchedulerFixtures.Gpu(22 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);

        var largePending = scheduler.AcquireAsync(
            SchedulerFixtures.Id("large"),
            Large,
            new ModelLoadOptions { KeepAlive = TimeSpan.FromSeconds(-1) });
        await largeEstimated.Task.WaitAsync(Patience);

        Assert.ThrowsExactly<InvalidOperationException>(() => busySmall.Dispose());

        using var largeLease = await largePending.WaitAsync(Patience);
        Assert.AreEqual(AdmissionOutcome.Evict, largeLease.Plan.Outcome);
    }

    [TestMethod]
    public async Task AcquireAsync_FreezesCallerDeviceIdsSoPostCallMutationCannotTriggerInfiniteLoop()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("device-pinned");

        var callerDevices = new[] { "CUDA0" };
        var options = new ModelLoadOptions { DeviceIds = callerDevices };

        using (var first = await scheduler.AcquireAsync(model, Small, options))
        {
            Assert.AreEqual(1, runtime.Launched.Count);
        }

        // Mutate the caller's array after AcquireAsync has already published the resident entry.
        callerDevices[0] = "CUDA1";

        // Resident snapshot must retain the frozen admission-time DeviceIds ("CUDA0").
        CollectionAssert.AreEqual(new[] { "CUDA0" }, scheduler.Residents[0].LoadOptions.DeviceIds.ToArray());

        // Acquiring for ["CUDA1"] must cleanly launch a second worker instead of disagreeing
        // between SchedulerPolicy.Decide and ResidentRegistry.FindHealthyReusable in an infinite loop.
        var probesBefore = runtime.ProbeCalls;
        using (var second = await scheduler
            .AcquireAsync(model, Small, new ModelLoadOptions { DeviceIds = ["CUDA1"] })
            .WaitAsync(Patience))
        {
            Assert.AreEqual(AdmissionOutcome.Load, second.Plan.Outcome);
            Assert.AreEqual(2, runtime.Launched.Count);
            Assert.IsLessThanOrEqualTo(
                2,
                runtime.ProbeCalls - probesBefore,
                "mutating caller DeviceIds must not cause retry loops");
        }

        // Acquiring with the original ["CUDA0"] must still hit fast reuse on the first worker.
        using (var reused = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions { DeviceIds = ["CUDA0"] }))
        {
            Assert.AreEqual(AdmissionOutcome.Reuse, reused.Plan.Outcome);
            Assert.AreSame(runtime.Launched[0], reused.Worker);
        }
    }
}
