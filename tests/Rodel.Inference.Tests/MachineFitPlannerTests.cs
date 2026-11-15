// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// The hardest question for somebody new is not installation, it is which model to choose. This is
/// the one answer this project is in a position to give — not which model is good, but which ones
/// fit the hardware in front of them.
/// </summary>
[TestClass]
public sealed class MachineFitPlannerTests
{
    private static IndexedFit Shape(int blocks = 32, int trainedContext = 40960) =>
        new("qwen3", blocks, 4096, 8, 128, 128, trainedContext);

    private static IndexedModel Model(
        string alias,
        IndexedFit? fit,
        params (string Tag, long Size)[] quantizations) =>
        new(
            alias,
            "hf",
            $"unsloth/{alias}-GGUF",
            $"Qwen/{alias}",
            "apache-2.0",
            [.. quantizations.Select(q => new IndexedQuantization(q.Tag, $"{alias}-{q.Tag}.gguf", q.Size))],
            fit);

    private static ModelIndex Index(params IndexedModel[] models) =>
        new(ModelIndex.CurrentSchemaVersion, DateTimeOffset.UtcNow, models);

    [TestMethod]
    public void Take_PricesAHybridModelFromTheBlocksThatHoldACache()
    {
        // The index carries the split so a machine can be told what it can run before anything is
        // downloaded, and a hybrid model priced as though every block held a cache is exactly the
        // model this list would wrongly exclude. Priced through the real estimator, because the
        // scripted one answers from the file size alone and could not tell the two apart.
        var hardware = SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib);
        var runtime = new EstimatingRuntime(hardware);

        var hybrid = new IndexedFit("qwen35", 32, 4096, 4, 256, 256, 262144, 8, 0);
        var asIfDense = new IndexedFit("qwen35", 32, 4096, 4, 256, 256, 262144);

        var priced = MachineFitPlanner.Take(
            runtime,
            Index(Model("hybrid", hybrid, ("Q4_K_M", 6L * 1024 * 1024 * 1024))),
            hardware,
            262144);

        var dense = MachineFitPlanner.Take(
            runtime,
            Index(Model("hybrid", asIfDense, ("Q4_K_M", 6L * 1024 * 1024 * 1024))),
            hardware,
            262144);

        Assert.AreEqual(1, priced.Fits.Count);

        // And an index written before the split was recorded still says nothing about it, so it is
        // read as every block — the assumption that build made anyway, rather than as no cache at
        // all, which would silently under-price every model in the index.
        Assert.AreEqual(0, dense.Fits.Count);
        Assert.AreEqual(1, dense.TooLarge);
    }

    [TestMethod]
    public void Take_ListsOnlyWhatFitsEntirelyOnDevice()
    {
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(8 * SchedulerFixtures.Gib);

        var index = Index(
            Model("small", Shape(), ("Q4_K_M", 4L * 1024 * 1024 * 1024)),
            Model("huge", Shape(), ("Q4_K_M", 40L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(1, survey.Fits.Count);
        Assert.AreEqual("small", survey.Fits[0].Alias);
        Assert.AreEqual(1, survey.TooLarge);
    }

    [TestMethod]
    public void Take_ChoosesTheLargestQuantizationThatFits()
    {
        // One answer per model: six quantizations of one model are not six answers, and the best
        // quality this machine can hold is the useful one.
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(8 * SchedulerFixtures.Gib);

        var index = Index(Model(
            "qwen3-8b",
            Shape(),
            ("Q8_0", 9L * 1024 * 1024 * 1024),
            ("Q6_K", 7L * 1024 * 1024 * 1024),
            ("Q4_K_M", 5L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(1, survey.Fits.Count);
        Assert.AreEqual("Q6_K", survey.Fits[0].Quantization);
    }

    [TestMethod]
    public void Take_OrdersBySizeRatherThanByName()
    {
        // Ordering is by fit, never by merit: ADR 0002 D2. The biggest thing the machine can hold
        // comes first because that is the most capability available to it.
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(16 * SchedulerFixtures.Gib);

        var index = Index(
            Model("aaa-small", Shape(), ("Q4_K_M", 2L * 1024 * 1024 * 1024)),
            Model("zzz-large", Shape(), ("Q4_K_M", 12L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual("zzz-large", survey.Fits[0].Alias);
        Assert.AreEqual("aaa-small", survey.Fits[1].Alias);
    }

    [TestMethod]
    public void Take_CountsModelsItCouldNotPriceRatherThanDroppingThem()
    {
        // A catalogue that quietly removes what it cannot describe leaves the user with no way to
        // tell that anything was removed — Foundry Local #792.
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(8 * SchedulerFixtures.Gib);

        var index = Index(
            Model("measured", Shape(), ("Q4_K_M", 1L * 1024 * 1024 * 1024)),
            Model("speech-model", fit: null, ("Q8_0", 300L * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(1, survey.Fits.Count);
        Assert.AreEqual(1, survey.Unmeasured);
        Assert.AreEqual(0, survey.TooLarge);
    }

    [TestMethod]
    public void Take_ClampsTheContextToWhatTheModelWasTrainedFor()
    {
        // Pricing a 4096-token model at 8192 would report the cost of a load nobody can ask for.
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(8 * SchedulerFixtures.Gib);

        var index = Index(Model("short-context", Shape(trainedContext: 4096), ("Q4_K_M", 1L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(4096, survey.Fits[0].ContextLength);
    }

    [TestMethod]
    public void Take_AnswersInHostMemoryWhenNoAcceleratorIsVisible()
    {
        // A machine with no accelerator is a machine, not an error: llama.cpp runs on the CPU, and
        // most laptops have nothing else. Measured on the machine this was written on, an installed
        // and verified CUDA payload still enumerated no devices.
        var runtime = new ScriptedRuntime();
        var hardware = new HardwareProfile([], 32UL * SchedulerFixtures.Gib, 16UL * SchedulerFixtures.Gib, "win-cpu-x64");

        var index = Index(
            Model("fits-in-ram", Shape(), ("Q4_K_M", 4L * 1024 * 1024 * 1024)),
            Model("too-big", Shape(), ("Q4_K_M", 40L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(FitPlacement.Host, survey.Placement);
        Assert.AreEqual(1, survey.Fits.Count);
        Assert.AreEqual("fits-in-ram", survey.Fits[0].Alias);
        Assert.AreEqual(1, survey.TooLarge);
    }

    [TestMethod]
    public void Take_ReportsNothingFittingWithoutFailing()
    {
        var runtime = new ScriptedRuntime();
        var hardware = SchedulerFixtures.Gpu(1 * SchedulerFixtures.Gib);

        var index = Index(Model("huge", Shape(), ("Q4_K_M", 40L * 1024 * 1024 * 1024)));

        var survey = MachineFitPlanner.Take(runtime, index, hardware, 8192);

        Assert.AreEqual(0, survey.Fits.Count);
        Assert.AreEqual(1, survey.TooLarge);
    }
}
