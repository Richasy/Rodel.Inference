// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelFitPlannerTests
{
    private static FitPlan Plan(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
        ModelFitPlanner.Plan(new EstimatingRuntime(hardware), model, options, hardware);

    private static FitRemedyKind[] Kinds(FitPlan plan) => [.. plan.Remedies.Select(r => r.Kind)];

    [TestMethod]
    public void Plan_OffersNothingWhenTheRequestAlreadyFits()
    {
        // Advice nobody needs is noise. A plan that fits carries no remedies at all.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 2048 },
            FitFixtures.Gpu(24 * FitFixtures.Gib));

        Assert.IsTrue(plan.Fits);
        Assert.AreEqual(0, plan.Remedies.Count);
    }

    [TestMethod]
    public void Plan_PricesOnlyOnceWhenTheRequestFits()
    {
        var runtime = new EstimatingRuntime(FitFixtures.Gpu(24 * FitFixtures.Gib));

        _ = ModelFitPlanner.Plan(
            runtime,
            FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 2048 },
            FitFixtures.Gpu(24 * FitFixtures.Gib));

        Assert.AreEqual(1, runtime.EstimateCalls);
    }

    [TestMethod]
    public void Plan_OrdersRemediesLeastDisruptiveFirst()
    {
        // 6 GiB of weights and a 128 KiB-per-token cache on a 12 GiB card. At 65536 tokens the
        // cache is 8 GiB, so 14.19 GiB is asked of the 11.55 GiB left after backend overhead and
        // only 25 of 32 layers fit. Halving the context, or quantizing the cache to q8_0, each
        // bring it under; offloading is what remains when neither is acceptable.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib, trainedContext: 65536),
            new ModelLoadOptions { ContextLength = 65536 },
            FitFixtures.Gpu(12 * FitFixtures.Gib));

        Assert.IsFalse(plan.Fits);
        CollectionAssert.AreEqual(
            new[]
            {
                FitRemedyKind.ContextLength,
                FitRemedyKind.KvCacheType,
                FitRemedyKind.PartialOffload,
            },
            Kinds(plan));
    }

    [TestMethod]
    public void Plan_NeverOffersToReduceConcurrency()
    {
        // It reads like a memory lever and is not one: llama.cpp divides a single --ctx-size
        // allocation among slots rather than giving each its own, so fewer slots buy per-sequence
        // context, not free memory. Advice that does not work is worse than no advice.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib, trainedContext: 65536),
            new ModelLoadOptions { ContextLength = 65536, ParallelSequences = 8 },
            FitFixtures.Gpu(12 * FitFixtures.Gib));

        Assert.IsFalse(plan.Fits);
        Assert.IsGreaterThan(0, plan.Remedies.Count);
        foreach (var remedy in plan.Remedies)
        {
            Assert.AreEqual(8, remedy.Options.ParallelSequences);
        }
    }

    [TestMethod]
    public void Plan_OmitsTheCacheRemedyWhenTheCacheIsAlreadyAtItsSmallest()
    {
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 32768, KvCacheType = KvCacheType.Q4_0 },
            FitFixtures.Gpu(8 * FitFixtures.Gib));

        CollectionAssert.DoesNotContain(Kinds(plan), FitRemedyKind.KvCacheType);
    }

    [TestMethod]
    public void Plan_OmitsTheContextRemedyWhenNoShorterContextHelps()
    {
        // A model whose weights alone exceed the device cannot be rescued by context length, and
        // saying otherwise sends the user round a loop that cannot terminate.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 40 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 8192 },
            FitFixtures.Gpu(8 * FitFixtures.Gib));

        CollectionAssert.DoesNotContain(Kinds(plan), FitRemedyKind.ContextLength);
    }

    [TestMethod]
    public void Plan_ProposesTheLargestContextThatFits()
    {
        // Reaching straight for the smallest context would give away capability the device can
        // afford, which is the complaint in ollama#7629 stated the other way round.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib, trainedContext: 32768),
            new ModelLoadOptions { ContextLength = 32768 },
            FitFixtures.Gpu(8 * FitFixtures.Gib));

        var context = plan.Remedies.Single(r => r.Kind is FitRemedyKind.ContextLength);

        Assert.AreEqual(16384, context.Options.ContextLength);
        Assert.IsTrue(context.Estimate.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Plan_EveryLosslessRemedyActuallyFits()
    {
        // A suggestion that does not fit is worse than no suggestion. Every lever except partial
        // offload is only offered when the re-priced configuration clears the device.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib, trainedContext: 65536),
            new ModelLoadOptions { ContextLength = 65536 },
            FitFixtures.Gpu(12 * FitFixtures.Gib));

        foreach (var remedy in plan.Remedies.Where(r => r.Kind is not FitRemedyKind.PartialOffload))
        {
            Assert.IsTrue(remedy.Estimate.FitsFullyOnDevices, $"{remedy.Kind} was offered but does not fit.");
        }
    }

    [TestMethod]
    public void Plan_PartialOffloadProposesExactlyTheAffordableLayerCount()
    {
        var model = FitFixtures.Model(fileSizeBytes: 12 * FitFixtures.Gib, trainedContext: 4096);
        var options = new ModelLoadOptions { ContextLength = 4096 };
        var hardware = FitFixtures.Gpu(8 * FitFixtures.Gib);

        var plan = Plan(model, options, hardware);
        var offload = plan.Remedies.Single(r => r.Kind is FitRemedyKind.PartialOffload);
        var layers = offload.Options.GpuLayers ?? -1;

        Assert.AreEqual(plan.Estimate.GpuLayers, layers);
        Assert.IsGreaterThan(0, layers);
        Assert.IsLessThan(model.BlockCount, layers);
    }

    [TestMethod]
    public void Plan_OmitsPartialOffloadWhenTheHostCannotHoldTheSpill()
    {
        // Partial offload is the one remedy that never reports a full device fit, so what has to be
        // checked instead is the other side of the trade. Swapping a device OOM for a host OOM is
        // not a remedy, and the machine here has 32 GiB of RAM against a 34 GiB spill.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 40 * FitFixtures.Gib, trainedContext: 4096),
            new ModelLoadOptions { ContextLength = 4096 },
            FitFixtures.Gpu(8 * FitFixtures.Gib));

        Assert.IsFalse(plan.Fits);
        Assert.IsGreaterThan(0, plan.Estimate.GpuLayers);
        CollectionAssert.DoesNotContain(Kinds(plan), FitRemedyKind.PartialOffload);
    }

    [TestMethod]
    public void Plan_OmitsPartialOffloadWhenTheCallerAlreadyAskedForIt()
    {
        // Repeating the caller's own setting back to them is not advice.
        var model = FitFixtures.Model(fileSizeBytes: 12 * FitFixtures.Gib, trainedContext: 4096);
        var hardware = FitFixtures.Gpu(8 * FitFixtures.Gib);

        var affordable = Plan(model, new ModelLoadOptions { ContextLength = 4096 }, hardware)
            .Estimate.GpuLayers;

        var plan = Plan(
            model,
            new ModelLoadOptions { ContextLength = 4096, GpuLayers = affordable },
            hardware);

        CollectionAssert.DoesNotContain(Kinds(plan), FitRemedyKind.PartialOffload);
    }

    [TestMethod]
    public void Plan_OmitsPartialOffloadWhenThereIsNoAccelerator()
    {
        // On a CPU-only host there is no offload to reduce, and "use fewer GPU layers" would be
        // advice about hardware the machine does not have.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 40 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 4096 },
            FitFixtures.CpuOnly());

        CollectionAssert.DoesNotContain(Kinds(plan), FitRemedyKind.PartialOffload);
    }

    [TestMethod]
    public void Plan_EveryRemedyCarriesTheOptionsThatProduceIt()
    {
        // The remedy is executable, not merely descriptive: the caller can hand these options
        // straight back to the runtime.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib, trainedContext: 65536),
            new ModelLoadOptions { ContextLength = 65536 },
            FitFixtures.Gpu(12 * FitFixtures.Gib));

        Assert.IsGreaterThan(0, plan.Remedies.Count);
        foreach (var remedy in plan.Remedies)
        {
            Assert.IsNotNull(remedy.Options);
            Assert.AreNotEqual(string.Empty, remedy.Summary);
            Assert.AreNotEqual(string.Empty, remedy.Cost);
        }
    }

    [TestMethod]
    public void Plan_NamesTheFlagAUserWouldType()
    {
        // The docs print these strings, so they are pinned by a test rather than trusted to stay in
        // step with the CLI on their own.
        var plan = Plan(
            FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib, trainedContext: 65536),
            new ModelLoadOptions { ContextLength = 65536 },
            FitFixtures.Gpu(12 * FitFixtures.Gib));

        CollectionAssert.AreEqual(
            new[] { "--ctx 32768", "--kv-cache q8_0", "--gpu-layers 26" },
            plan.Remedies.Select(r => r.Summary).ToArray());
    }

    [TestMethod]
    public void Plan_OffersNoNumericRemedyFromAnIncompleteEstimate()
    {
        // An incomplete estimate is a lower bound: a term the backend could not price is reported as
        // zero. Every remedy is a smaller number searched against that same too-low total, so a
        // remedy produced from it would be advice built on a floor rather than the real footprint.
        var model = FitFixtures.Model(fileSizeBytes: 20 * FitFixtures.Gib, trainedContext: 65536);
        var options = new ModelLoadOptions { ContextLength = 65536 };
        var hardware = FitFixtures.Gpu(8 * FitFixtures.Gib);
        var runtime = new IncompleteRuntime(hardware);

        var plan = ModelFitPlanner.Plan(runtime, model, options, hardware);

        Assert.IsFalse(plan.Estimate.IsComplete);
        Assert.IsFalse(plan.Fits);
        Assert.AreEqual(0, plan.Remedies.Count, "no numeric remedy may come from an incomplete estimate.");
        Assert.IsNull(ModelFitPlanner.NextStepDown(runtime, model, options, hardware));
    }

    /// <summary>A runtime whose every estimate is a non-fitting incomplete lower bound.</summary>
    private sealed class IncompleteRuntime : IInferenceRuntime
    {
        private readonly HardwareProfile _hardware;

        public IncompleteRuntime(HardwareProfile hardware) => _hardware = hardware;

        public string Id => "incomplete";

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<HardwareProfile?>(_hardware);

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
            new(
                WeightsBytes: model.FileSizeBytes,
                KvCacheBytes: 0,
                ComputeBufferBytes: 0,
                DeviceBytes: 0,
                HostBytes: model.FileSizeBytes,
                GpuLayers: 0)
            {
                IsComplete = false,
            };

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();
    }
}
