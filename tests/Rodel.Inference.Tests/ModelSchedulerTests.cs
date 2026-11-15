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
    private static readonly ModelArtifacts Large = new(@"C:\models\large.gguf");

    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    private static ScriptedRuntime Runtime(ulong freeBytes = 24 * SchedulerFixtures.Gib)
    {
        var runtime = new ScriptedRuntime
        {
            Hardware = SchedulerFixtures.Gpu(freeBytes, totalBytes: 24 * SchedulerFixtures.Gib),
        };

        runtime.Register(Small.ModelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));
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
}
