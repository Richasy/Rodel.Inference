// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Exhaustive assertions on the scheduler's decisions.
/// </summary>
/// <remarks>
/// Nothing here starts a process, touches a device or waits on a clock. The decision is a pure
/// function of a described machine and a described set of resident models, which is what makes
/// "who is evicted, in what order, and is the request admitted" answerable exactly rather than
/// approximately.
/// </remarks>
[TestClass]
public sealed class SchedulerPolicyTests
{
    private static string[] Order(params ResidentModel[] residents)
        => [.. SchedulerPolicy.OrderForEviction(residents).Select(resident => resident.Model.Name)];

    private static AdmissionPlan Decide(
        HardwareProfile hardware,
        ulong requestBytes,
        params ResidentModel[] residents)
        => SchedulerPolicy.Decide(
            new ScriptedRuntime(),
            new SchedulerSnapshot(hardware, residents),
            SchedulerFixtures.Id("incoming"),
            SchedulerFixtures.Model(requestBytes),
            new ModelLoadOptions());

    private static string[] Victims(AdmissionPlan plan)
        => [.. plan.Evictions.Select(resident => resident.Model.Name)];

    // ---- Eviction ordering -------------------------------------------------------------------

    [TestMethod]
    public void OrderForEviction_ExcludesBusyModelsEntirely()
    {
        // Not "ranks them last" - excluded. Ranking them last still lets one be chosen when it is
        // the only candidate, which is what interrupts a request in flight: llama.cpp#21678.
        var order = Order(
            SchedulerFixtures.Resident("busy", 1, activeLeases: 1),
            SchedulerFixtures.Resident("idle", 1));

        CollectionAssert.AreEqual(new[] { "idle" }, order);
    }

    [TestMethod]
    public void OrderForEviction_IsEmptyWhenEverythingIsBusy()
    {
        var order = Order(
            SchedulerFixtures.Resident("a", 1, activeLeases: 1),
            SchedulerFixtures.Resident("b", 1, activeLeases: 3));

        Assert.AreEqual(0, order.Length);
    }

    [TestMethod]
    public void OrderForEviction_ExcludesResidentsWhoseDeviceFootprintIsUnknown()
    {
        // An ONNX Runtime worker whose device memory NVML could not read reports its footprint as
        // unknown. Automatic eviction exists to free the memory a new load needs, and unloading a
        // resident credited with no measured device bytes cannot be shown to free any - so it is
        // kept out of the victim set entirely, while a resident with a real measurement stays in.
        var order = Order(
            SchedulerFixtures.Resident("onnx", 0, deviceMemoryKnown: false),
            SchedulerFixtures.Resident("llama", 1, deviceMemoryKnown: true));

        CollectionAssert.AreEqual(new[] { "llama" }, order);
    }

    [TestMethod]
    public void Decide_EvictsOnlyTheKnownResidentWhenAnUnknownOneShares()
    {
        // [unknown ONNX, known llama]: the incoming model fits once the known resident is unloaded,
        // and the unknown one is never chosen even though it is idle - because its measured
        // footprint is empty and unloading it would free nothing the planner can count.
        var hardware = SchedulerFixtures.Gpu(freeBytes: 1 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib);

        var plan = Decide(
            hardware,
            requestBytes: 10 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("onnx", 20 * SchedulerFixtures.Gib, deviceMemoryKnown: false),
            SchedulerFixtures.Resident("llama", 20 * SchedulerFixtures.Gib, deviceMemoryKnown: true));

        Assert.AreEqual(AdmissionOutcome.Evict, plan.Outcome);
        CollectionAssert.AreEqual(new[] { "llama" }, Victims(plan));
    }

    [TestMethod]
    public void OrderForEviction_TakesTheShortestKeepAliveFirst()
    {
        var order = Order(
            SchedulerFixtures.Resident("hour", 1, keepAlive: TimeSpan.FromHours(1)),
            SchedulerFixtures.Resident("minute", 1, keepAlive: TimeSpan.FromMinutes(1)),
            SchedulerFixtures.Resident("day", 1, keepAlive: TimeSpan.FromDays(1)));

        CollectionAssert.AreEqual(new[] { "minute", "hour", "day" }, order);
    }

    [TestMethod]
    public void OrderForEviction_PutsAPinnedModelLast()
    {
        // A negative keep-alive is "hold this until something needs the memory". It has to sort
        // behind every finite duration, not in front of them.
        var order = Order(
            SchedulerFixtures.Resident("pinned", 1, keepAlive: TimeSpan.FromSeconds(-1)),
            SchedulerFixtures.Resident("week", 1, keepAlive: TimeSpan.FromDays(7)));

        CollectionAssert.AreEqual(new[] { "week", "pinned" }, order);
    }

    [TestMethod]
    public void OrderForEviction_PutsAZeroKeepAliveFirst()
    {
        var order = Order(
            SchedulerFixtures.Resident("keep", 1, keepAlive: TimeSpan.FromMinutes(5)),
            SchedulerFixtures.Resident("transient", 1, keepAlive: TimeSpan.Zero));

        CollectionAssert.AreEqual(new[] { "transient", "keep" }, order);
    }

    [TestMethod]
    public void OrderForEviction_BreaksAKeepAliveTieByLongestIdle()
    {
        var order = Order(
            SchedulerFixtures.Resident("recent", 1, lastUsedMinute: 30),
            SchedulerFixtures.Resident("stale", 1, lastUsedMinute: 1),
            SchedulerFixtures.Resident("middle", 1, lastUsedMinute: 15));

        CollectionAssert.AreEqual(new[] { "stale", "middle", "recent" }, order);
    }

    [TestMethod]
    public void OrderForEviction_BreaksARemainingTieByModelIdentifier()
    {
        // Without a final total-ordering key the victim depends on enumeration order, which is
        // ollama#10185: the same two models produced different victims on different runs.
        var order = Order(
            SchedulerFixtures.Resident("zebra", 1),
            SchedulerFixtures.Resident("alpha", 1),
            SchedulerFixtures.Resident("mango", 1));

        CollectionAssert.AreEqual(new[] { "alpha", "mango", "zebra" }, order);
    }

    [TestMethod]
    public void OrderForEviction_IsStableUnderInputOrder()
    {
        var a = SchedulerFixtures.Resident("alpha", 1);
        var b = SchedulerFixtures.Resident("beta", 1);
        var c = SchedulerFixtures.Resident("gamma", 1);

        CollectionAssert.AreEqual(Order(a, b, c), Order(c, a, b));
        CollectionAssert.AreEqual(Order(a, b, c), Order(b, c, a));
    }

    [TestMethod]
    public void OrderForEviction_PrefersKeepAliveOverRecency()
    {
        // Every ordered pair of keys is asserted, not only adjacent ones: an untested pair is
        // exactly where this repository's one precedence defect lived.
        var order = Order(
            SchedulerFixtures.Resident("stale-long", 1, keepAlive: TimeSpan.FromHours(1), lastUsedMinute: 1),
            SchedulerFixtures.Resident("recent-short", 1, keepAlive: TimeSpan.FromMinutes(1), lastUsedMinute: 59));

        CollectionAssert.AreEqual(new[] { "recent-short", "stale-long" }, order);
    }

    [TestMethod]
    public void OrderForEviction_PrefersKeepAliveOverIdentifier()
    {
        var order = Order(
            SchedulerFixtures.Resident("alpha", 1, keepAlive: TimeSpan.FromHours(1)),
            SchedulerFixtures.Resident("zebra", 1, keepAlive: TimeSpan.FromMinutes(1)));

        CollectionAssert.AreEqual(new[] { "zebra", "alpha" }, order);
    }

    [TestMethod]
    public void OrderForEviction_PrefersRecencyOverIdentifier()
    {
        var order = Order(
            SchedulerFixtures.Resident("alpha", 1, lastUsedMinute: 30),
            SchedulerFixtures.Resident("zebra", 1, lastUsedMinute: 1));

        CollectionAssert.AreEqual(new[] { "zebra", "alpha" }, order);
    }

    // ---- Reuse -------------------------------------------------------------------------------

    [TestMethod]
    public void CanReuse_AcceptsIdenticalOptions()
    {
        Assert.IsTrue(SchedulerPolicy.CanReuse(new ModelLoadOptions(), new ModelLoadOptions(), out var reason));
        Assert.AreEqual(string.Empty, reason);
    }

    [TestMethod]
    public void CanReuse_IgnoresKeepAlive()
    {
        // Keep-alive is how long the scheduler holds the worker, not how the worker was built. A
        // worker restarted because a second caller asked to keep it longer is ollama#8903.
        Assert.IsTrue(SchedulerPolicy.CanReuse(
            new ModelLoadOptions { KeepAlive = TimeSpan.FromMinutes(5) },
            new ModelLoadOptions { KeepAlive = TimeSpan.FromHours(24) },
            out _));
    }

    [TestMethod]
    public void CanReuse_ComparesDeviceIdsByContentNotByReference()
    {
        // Record equality would compare these two lists by reference and force a reload for two
        // independently built option sets naming exactly the same devices.
        Assert.IsTrue(SchedulerPolicy.CanReuse(
            new ModelLoadOptions { DeviceIds = ["CUDA0", "CUDA1"] },
            new ModelLoadOptions { DeviceIds = ["CUDA0", "CUDA1"] },
            out _));
    }

    [TestMethod]
    public void CanReuse_RefusesADifferentDeviceSet()
    {
        Assert.IsFalse(SchedulerPolicy.CanReuse(
            new ModelLoadOptions { DeviceIds = ["CUDA0"] },
            new ModelLoadOptions { DeviceIds = ["CUDA1"] },
            out var reason));

        StringAssert.Contains(reason, "devices");
    }

    [TestMethod]
    public void CanReuse_DistinguishesDeviceIdOrder()
    {
        Assert.IsFalse(SchedulerPolicy.CanReuse(
            new ModelLoadOptions { DeviceIds = ["CUDA0", "CUDA1"] },
            new ModelLoadOptions { DeviceIds = ["CUDA1", "CUDA0"] },
            out var reason));

        StringAssert.Contains(reason, "devices");
    }

    [TestMethod]
    public void CanReuse_TreatsImplicitAndExplicitSpeculationDefaultsAsEqual()
    {
        var ngramImplicit = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.NgramSimple },
        };
        var ngramExplicit = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.NgramSimple, MaxDraftTokens = 48 },
        };

        Assert.IsTrue(SchedulerPolicy.CanReuse(ngramImplicit, ngramExplicit, out var ngramReason));
        Assert.AreEqual(string.Empty, ngramReason);

        var draft = new ModelId { Name = "draft", Digest = "sha256:abc" };
        var draftImplicit = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.DraftSimple, DraftModel = draft },
        };
        var draftExplicit = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.DraftSimple, DraftModel = draft, MaxDraftTokens = 3 },
        };

        Assert.IsTrue(SchedulerPolicy.CanReuse(draftImplicit, draftExplicit, out var draftReason));
        Assert.AreEqual(string.Empty, draftReason);
    }

    [TestMethod]
    public void Decide_DoesNotReuseResidentFromDifferentBackend()
    {
        var resident = new ResidentModel(
            SchedulerFixtures.Id("shared"),
            new ModelLoadOptions(),
            new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 4 * SchedulerFixtures.Gib },
            0,
            DateTimeOffset.UnixEpoch)
        {
            Backend = "llama.cpp",
        };

        var plan = SchedulerPolicy.Decide(
            new ScriptedRuntime { Id = "onnxruntime-genai" },
            new SchedulerSnapshot(SchedulerFixtures.Gpu(20 * SchedulerFixtures.Gib), [resident]),
            SchedulerFixtures.Id("shared"),
            SchedulerFixtures.Model(4 * SchedulerFixtures.Gib),
            new ModelLoadOptions());

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.IsNull(plan.Reusable);
    }

    [TestMethod]
    [DataRow("context length")]
    [DataRow("parallel sequences")]
    [DataRow("gpu layers")]
    [DataRow("batch size")]
    [DataRow("kv cache type")]
    public void CanReuse_RefusesAndNamesEverySettingTheWorkerWasBuiltWith(string setting)
    {
        var baseline = new ModelLoadOptions();
        var changed = setting switch
        {
            "context length" => baseline with { ContextLength = 4096 },
            "parallel sequences" => baseline with { ParallelSequences = 4 },
            "gpu layers" => baseline with { GpuLayers = 20 },
            "batch size" => baseline with { BatchSize = 256 },
            _ => baseline with { KvCacheType = KvCacheType.Q8_0 },
        };

        Assert.IsFalse(SchedulerPolicy.CanReuse(baseline, changed, out var reason));
        StringAssert.Contains(reason, setting);
    }

    // ---- Admission ---------------------------------------------------------------------------

    [TestMethod]
    public void Decide_ReusesAResidentWorkerRatherThanLoadingASecond()
    {
        var resident = new ResidentModel(
            SchedulerFixtures.Id("incoming"),
            new ModelLoadOptions(),
            new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 4 * SchedulerFixtures.Gib },
            0,
            DateTimeOffset.UnixEpoch);

        var plan = Decide(SchedulerFixtures.Gpu(20 * SchedulerFixtures.Gib), 4 * SchedulerFixtures.Gib, resident);

        Assert.AreEqual(AdmissionOutcome.Reuse, plan.Outcome);
        Assert.AreSame(resident, plan.Reusable);
    }

    [TestMethod]
    public void Decide_LoadsWithoutEvictingWhenThereIsRoom()
    {
        var plan = Decide(
            SchedulerFixtures.Gpu(20 * SchedulerFixtures.Gib),
            4 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("other", 4 * SchedulerFixtures.Gib));

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.AreEqual(0, plan.Evictions.Count);
        Assert.IsTrue(plan.FitsAfterPlan);
    }

    [TestMethod]
    public void Decide_EvictsTheFewestModelsThatMakeItFit()
    {
        // Three idle candidates and one is enough. Unloading the other two would be free damage.
        var plan = Decide(
            SchedulerFixtures.Gpu(2 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            6 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("a", 6 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(1)),
            SchedulerFixtures.Resident("b", 6 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(2)),
            SchedulerFixtures.Resident("c", 6 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(3)));

        Assert.AreEqual(AdmissionOutcome.Evict, plan.Outcome);
        CollectionAssert.AreEqual(new[] { "a" }, Victims(plan));
    }

    [TestMethod]
    public void Decide_EvictsInPolicyOrderUntilItFits()
    {
        var plan = Decide(
            SchedulerFixtures.Gpu(1 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            9 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("c", 4 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(3)),
            SchedulerFixtures.Resident("a", 4 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(1)),
            SchedulerFixtures.Resident("b", 4 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromMinutes(2)));

        Assert.AreEqual(AdmissionOutcome.Evict, plan.Outcome);
        CollectionAssert.AreEqual(new[] { "a", "b" }, Victims(plan));
    }

    [TestMethod]
    public void Decide_NeverEvictsAModelThatIsAnswering()
    {
        // The busy model is by every other measure the right victim: shortest keep-alive, longest
        // idle, first alphabetically. It is still not evicted.
        var plan = Decide(
            SchedulerFixtures.Gpu(2 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            6 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident(
                "a",
                6 * SchedulerFixtures.Gib,
                keepAlive: TimeSpan.FromMinutes(1),
                activeLeases: 1,
                lastUsedMinute: 0),
            SchedulerFixtures.Resident("z", 6 * SchedulerFixtures.Gib, keepAlive: TimeSpan.FromHours(9), lastUsedMinute: 59));

        Assert.AreEqual(AdmissionOutcome.Evict, plan.Outcome);
        CollectionAssert.AreEqual(new[] { "z" }, Victims(plan));
    }

    [TestMethod]
    public void Decide_WaitsWhenOnlyABusyModelHoldsTheMemory()
    {
        // The memory exists; the timing is wrong. Waiting costs a pause, interrupting costs someone
        // their answer - llama.cpp#21678 and its fix, #23640.
        var plan = Decide(
            SchedulerFixtures.Gpu(2 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            6 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("busy", 6 * SchedulerFixtures.Gib, activeLeases: 1));

        Assert.AreEqual(AdmissionOutcome.Wait, plan.Outcome);
        Assert.AreEqual(0, plan.Evictions.Count);
    }

    [TestMethod]
    public void Decide_EvictsNothingWhenEvictingEverythingWouldStillNotFit()
    {
        // Reported, not enforced: the load still goes ahead and the worker places what it can. What
        // must not happen is unloading two models to make room that was never going to be enough.
        var plan = Decide(
            SchedulerFixtures.Gpu(1 * SchedulerFixtures.Gib, totalBytes: 8 * SchedulerFixtures.Gib),
            40 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("a", 3 * SchedulerFixtures.Gib),
            SchedulerFixtures.Resident("b", 3 * SchedulerFixtures.Gib));

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.AreEqual(0, plan.Evictions.Count);
        Assert.IsFalse(plan.FitsAfterPlan);
        StringAssert.Contains(plan.Explanation, "even with everything else unloaded");
    }

    [TestMethod]
    public void Decide_DoesNotWaitWhenABusyModelWouldNotBeEnoughEither()
    {
        var plan = Decide(
            SchedulerFixtures.Gpu(1 * SchedulerFixtures.Gib, totalBytes: 8 * SchedulerFixtures.Gib),
            40 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("busy", 3 * SchedulerFixtures.Gib, activeLeases: 1));

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.IsFalse(plan.FitsAfterPlan);
    }

    [TestMethod]
    public void Decide_CreditsMemoryToTheDeviceThatHeldIt()
    {
        // Two cards with 1 GiB free each, and a resident model occupying 8 GiB of the second. A
        // 6 GiB request fits only because that specific card gets its memory back; pooling the two
        // would claim a fit that no legal placement supports - llama.cpp#5848.
        var hardware = SchedulerFixtures.TwoGpus(1 * SchedulerFixtures.Gib, 1 * SchedulerFixtures.Gib);
        var resident = new ResidentModel(
            SchedulerFixtures.Id("resident"),
            new ModelLoadOptions(),
            new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA1"] = 8 * SchedulerFixtures.Gib },
            0,
            DateTimeOffset.UnixEpoch);

        var plan = Decide(hardware, 6 * SchedulerFixtures.Gib, resident);

        Assert.AreEqual(AdmissionOutcome.Evict, plan.Outcome);
        CollectionAssert.AreEqual(new[] { "resident" }, Victims(plan));
    }

    [TestMethod]
    public void Decide_NeverCreditsADeviceBeyondItsTotalMemory()
    {
        // A resident's measured footprint is added back to what is free, and a stale or duplicated
        // measurement must not be able to invent capacity the card never had.
        var hardware = SchedulerFixtures.Gpu(1 * SchedulerFixtures.Gib, totalBytes: 8 * SchedulerFixtures.Gib);
        var plan = Decide(
            hardware,
            12 * SchedulerFixtures.Gib,
            SchedulerFixtures.Resident("overstated", 64 * SchedulerFixtures.Gib));

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.AreEqual(0, plan.Evictions.Count);
        Assert.IsFalse(plan.FitsAfterPlan);
    }

    [TestMethod]
    public void Decide_AppliesNoThresholdToFreeMemory()
    {
        // A model that fits exactly is admitted. ollama refuses one above 80% of free memory
        // (sched.go:551); a hidden margin is what ADR 0003 D1 forbids, and over-estimating is not
        // the safe direction - ollama#17099 cost 33.8 -> 4.7 tokens per second.
        var plan = Decide(SchedulerFixtures.Gpu(8 * SchedulerFixtures.Gib), 8 * SchedulerFixtures.Gib);

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.IsTrue(plan.FitsAfterPlan);
    }

    [TestMethod]
    public void Decide_NeverEvictsOrClaimsFitFromAnIncompleteEstimate()
    {
        // An incomplete estimate is a floor with a term the backend could not price (the ONNX
        // Runtime GenAI compute allocation, unknown until measured). Its total is known to be too
        // low, so it must not justify an eviction or claim a fit: the honest attempt is to load and
        // let the worker place what it can, exactly like the null-hardware path. Here the model
        // would "fit" on the stated device if the estimate were trusted, and there is an idle
        // resident that would be a valid victim - neither must happen.
        var plan = SchedulerPolicy.Decide(
            new ScriptedRuntime { CompleteEstimates = false },
            new SchedulerSnapshot(
                SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib),
                [SchedulerFixtures.Resident("idle", 4 * SchedulerFixtures.Gib)]),
            SchedulerFixtures.Id("incoming"),
            SchedulerFixtures.Model(4 * SchedulerFixtures.Gib),
            new ModelLoadOptions());

        Assert.AreEqual(AdmissionOutcome.Load, plan.Outcome);
        Assert.AreEqual(0, plan.Evictions.Count);
        Assert.IsFalse(plan.FitsAfterPlan);
        StringAssert.Contains(plan.Explanation, "complete memory plan", StringComparison.Ordinal);
    }
}

/// <summary>The delay before a repeatedly failing model is tried again.</summary>
[TestClass]
public sealed class CrashBackoffTests
{
    [TestMethod]
    public void Delay_IsZeroBeforeAnythingHasFailed()
        => Assert.AreEqual(TimeSpan.Zero, CrashBackoff.Delay(0));

    [TestMethod]
    [DataRow(1, 1)]
    [DataRow(2, 2)]
    [DataRow(3, 4)]
    [DataRow(4, 8)]
    [DataRow(5, 16)]
    [DataRow(6, 30)]
    public void Delay_DoublesFromOneSecond(int failures, int expectedSeconds)
        => Assert.AreEqual(TimeSpan.FromSeconds(expectedSeconds), CrashBackoff.Delay(failures));

    [TestMethod]
    public void Delay_StopsAtTheCapHoweverManyTimesItHasFailed()
    {
        // A ladder without a cap eventually refuses a model that has since been fixed. The point is
        // to stop wasting the machine, not to give up: ollama#2147 crash-looped 151 times.
        Assert.AreEqual(CrashBackoff.Maximum, CrashBackoff.Delay(7));
        Assert.AreEqual(CrashBackoff.Maximum, CrashBackoff.Delay(1000));
        Assert.AreEqual(CrashBackoff.Maximum, CrashBackoff.Delay(int.MaxValue));
    }
}
