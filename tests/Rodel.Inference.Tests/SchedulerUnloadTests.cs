// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Assertions on unloading a model on demand.
/// </summary>
/// <remarks>
/// Keep-alive already returns memory on its own schedule; this is the lever for wanting it back now.
/// Without one, the only way to free a resident model is to stop the daemon — which is ollama
/// <see href="https://github.com/ollama/ollama/issues/4077">#4077</see>, answered to this day by a
/// chat request carrying <c>keep_alive: 0</c> and an empty prompt.
/// </remarks>
[TestClass]
public sealed class SchedulerUnloadTests
{
    private static readonly ModelArtifacts Small = new(@"C:\models\small.gguf");
    private static readonly ModelArtifacts Other = new(@"C:\models\other.gguf");

    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    [TestMethod]
    public async Task UnloadAsync_TearsTheWorkerDownAndClearsResidency()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        (await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions())).Dispose();
        Assert.AreEqual(1, scheduler.Residents.Count);

        var unloaded = await scheduler.UnloadAsync(SchedulerFixtures.Id("a"));

        Assert.AreEqual(1, unloaded);
        Assert.AreEqual(0, scheduler.Residents.Count);
        await runtime.Launched[0].Disposed.WaitAsync(Patience);
    }

    [TestMethod]
    public async Task UnloadAsync_ReportsNothingWhenTheModelWasNotResident()
    {
        // Not an error. The caller asked for the memory to be free, and it is.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        Assert.AreEqual(0, await scheduler.UnloadAsync(SchedulerFixtures.Id("absent")));
    }

    [TestMethod]
    public async Task UnloadAsync_LeavesOtherModelsResident()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());

        (await scheduler.AcquireAsync(SchedulerFixtures.Id("a"), Small, new ModelLoadOptions())).Dispose();
        (await scheduler.AcquireAsync(SchedulerFixtures.Id("b"), Other, new ModelLoadOptions())).Dispose();

        await scheduler.UnloadAsync(SchedulerFixtures.Id("a"));

        Assert.AreEqual(1, scheduler.Residents.Count);
        Assert.AreEqual("b", scheduler.Residents[0].Model.Name);
    }

    [TestMethod]
    public async Task UnloadAsync_TakesBothPurposesOfOneModel()
    {
        // A chat resident and an embedding resident are two workers only because the backend forces
        // them to be. That is not a distinction to make somebody spell out to reclaim their memory.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        (await scheduler.AcquireAsync(model, Small, new ModelLoadOptions())).Dispose();
        (await scheduler.AcquireAsync(
            model,
            Small,
            new ModelLoadOptions { Purpose = WorkerPurpose.Embed })).Dispose();

        Assert.AreEqual(2, scheduler.Residents.Count);
        Assert.AreEqual(2, await scheduler.UnloadAsync(model));
        Assert.AreEqual(0, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task UnloadAsync_WaitsForAWorkerThatIsStillServing()
    {
        // Waited for, never interrupted — the same rule eviction follows (ADR 0004). Unloading is a
        // request to give the memory back, not to abandon an answer half-written.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        var busy = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        var unloading = scheduler.UnloadAsync(model).AsTask();

        // UnloadAsync synchronously removes the worker from residency before parking on the active lease.
        Assert.AreEqual(0, scheduler.Residents.Count);
        Assert.IsFalse(unloading.IsCompleted, "an in-flight request must not be cut off");
        Assert.IsFalse(runtime.Launched[0].DisposeStarted.IsCompleted);

        busy.Dispose();

        Assert.AreEqual(1, await unloading.WaitAsync(Patience));
        await runtime.Launched[0].Disposed.WaitAsync(Patience);
    }

    [TestMethod]
    public async Task UnloadAsync_StopsOfferingTheWorkerForReuseBeforeItWaits()
    {
        // Removed from the table first, so nothing new leases a worker on its way out. Otherwise a
        // request arriving during the drain would keep the unload waiting indefinitely.
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        var busy = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        var unloading = scheduler.UnloadAsync(model).AsTask();

        Assert.AreEqual(0, scheduler.Residents.Count);

        using var replacement = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        Assert.AreNotSame(busy.Worker, replacement.Worker);
        Assert.AreEqual(2, runtime.Launched.Count);
        Assert.IsFalse(unloading.IsCompleted);

        busy.Dispose();
        Assert.AreEqual(1, await unloading.WaitAsync(Patience));
        await runtime.Launched[0].Disposed.WaitAsync(Patience);
    }

    [TestMethod]
    public async Task UnloadAsync_CancellingCallerWaitStillCompletesWorkerTeardownAfterLeaseEnds()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        var busy = await scheduler.AcquireAsync(model, Small, new ModelLoadOptions());
        var worker = runtime.Launched[0];

        using var cts = new CancellationTokenSource();
        var unloading = scheduler.UnloadAsync(model, cts.Token).AsTask();

        Assert.AreEqual(0, scheduler.Residents.Count);
        await cts.CancelAsync();

        await Assert.ThrowsAsync<OperationCanceledException>(() => unloading.WaitAsync(Patience));
        Assert.IsFalse(worker.DisposeStarted.IsCompleted, "in-flight request must still finish cleanly");

        busy.Dispose();
        await worker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, worker.DisposeCount);
    }

    [TestMethod]
    public async Task DisposeAsync_AwaitsRetiringWorkerAfterUnloadCallerCancelled()
    {
        var allowDispose = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var runtime = Runtime();
        runtime.OnDisposeWorkerAsync = _ => new ValueTask(allowDispose.Task);

        var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        (await scheduler.AcquireAsync(model, Small, new ModelLoadOptions())).Dispose();
        var worker = runtime.Launched[0];

        using var cts = new CancellationTokenSource();
        var unloading = scheduler.UnloadAsync(model, cts.Token).AsTask();
        await worker.DisposeStarted.WaitAsync(Patience);

        await cts.CancelAsync();
        await Assert.ThrowsAsync<OperationCanceledException>(() => unloading.WaitAsync(Patience));

        var disposing = scheduler.DisposeAsync().AsTask();
        Assert.IsFalse(disposing.IsCompleted, "DisposeAsync must wait for in-flight retiring workers");

        allowDispose.TrySetResult();
        await disposing.WaitAsync(Patience);
        await worker.Disposed.WaitAsync(Patience);
        Assert.AreEqual(1, worker.DisposeCount);
    }

    [TestMethod]
    public async Task UnloadAsync_LetsTheModelBeLoadedAgainAfterwards()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var model = SchedulerFixtures.Id("a");

        (await scheduler.AcquireAsync(model, Small, new ModelLoadOptions())).Dispose();
        await scheduler.UnloadAsync(model);
        (await scheduler.AcquireAsync(model, Small, new ModelLoadOptions())).Dispose();

        Assert.AreEqual(2, runtime.Launched.Count);
        Assert.AreEqual(1, scheduler.Residents.Count);
    }

    [TestMethod]
    public async Task UnloadAsync_MatchesOmittedAndExplicitLatestCanonically()
    {
        var runtime = Runtime();
        await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
        var digest = "sha256:" + new string('a', 64);

        // Resident loaded under canonical :latest must unload via omitted tag (with or without digest).
        var canonical = new ModelId { Name = "hf:owner/repo:latest", Digest = digest };
        var unrelated = new ModelId { Name = "hf:owner/repo:Q4_K_M", Digest = digest };
        (await scheduler.AcquireAsync(canonical, Small, new ModelLoadOptions())).Dispose();
        (await scheduler.AcquireAsync(unrelated, Other, new ModelLoadOptions())).Dispose();

        Assert.AreEqual(1, await scheduler.UnloadAsync(new ModelId { Name = "hf:owner/repo", Digest = digest }));
        Assert.AreEqual(1, scheduler.Residents.Count);
        Assert.AreEqual("hf:owner/repo:Q4_K_M", scheduler.Residents[0].Model.Name);

        // Resident loaded with omitted tag must unload via explicit :latest.
        var omitted = new ModelId { Name = "hf:owner/repo", Digest = digest };
        (await scheduler.AcquireAsync(omitted, Small, new ModelLoadOptions())).Dispose();

        Assert.AreEqual(1, await scheduler.UnloadAsync(new ModelId { Name = "hf:owner/repo:latest", Digest = digest }));
        Assert.AreEqual(1, scheduler.Residents.Count);

        // Unloading without a digest (e.g. after on-disk removal) still matches canonical :latest.
        (await scheduler.AcquireAsync(canonical, Small, new ModelLoadOptions())).Dispose();
        Assert.AreEqual(1, await scheduler.UnloadAsync(new ModelId { Name = "hf:owner/repo" }));
        Assert.AreEqual(1, scheduler.Residents.Count);
        Assert.AreEqual("hf:owner/repo:Q4_K_M", scheduler.Residents[0].Model.Name);
    }

    private static ScriptedRuntime Runtime()
    {
        var runtime = new ScriptedRuntime
        {
            Hardware = SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
        };

        runtime.Register(Small.ModelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));
        runtime.Register(Other.ModelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));
        return runtime;
    }
}
