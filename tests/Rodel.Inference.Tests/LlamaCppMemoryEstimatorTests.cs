// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

/// <summary>
/// Constructs model and hardware descriptions for estimation tests.
/// </summary>
/// <remarks>
/// Every value here is chosen, not measured. The point of a pure estimator is that a machine nobody
/// owns can be described exactly and the arithmetic asserted against it, so no test in this file
/// touches a GPU or a model file.
/// </remarks>
internal static class FitFixtures
{
    public const ulong Gib = 1024UL * 1024 * 1024;

    /// <summary>A 32-layer, grouped-query model whose numbers are easy to verify by hand.</summary>
    /// <remarks>
    /// An ordinary transformer unless a caller says otherwise: every block holds a full-context KV
    /// cache, none slides and none holds a recurrent state. The per-token element count is derived
    /// from the head geometry here rather than passed in, so a test that varies the geometry does
    /// not also have to restate the sum.
    /// </remarks>
    public static ModelInfo Model(
        ulong fileSizeBytes = 4 * Gib,
        int blockCount = 32,
        int trainedContext = 8192,
        int headCountKv = 8,
        int keyLength = 128,
        int valueLength = 128,
        int embeddingLength = 4096,
        int? attentionLayerCount = null,
        ulong recurrentStateBytes = 0,
        ulong? kvElementsPerToken = null,
        ulong swaKvElementsPerToken = 0,
        int slidingWindow = 0,
        int slidingLayerCount = 0)
    {
        var cached = attentionLayerCount ?? blockCount;

        return new ModelInfo(
            "llama",
            "Q4_K_M",
            7_000_000_000,
            trainedContext,
            ModelCapabilities.Chat,
            fileSizeBytes,
            blockCount,
            embeddingLength,
            kvElementsPerToken
                ?? (ulong)(keyLength + valueLength) * (ulong)headCountKv * (ulong)(cached - slidingLayerCount),
            swaKvElementsPerToken,
            slidingWindow,
            keyLength,
            valueLength,
            headCountKv,
            cached,
            slidingLayerCount,
            recurrentStateBytes);
    }

    /// <summary>A machine with one discrete accelerator of the given free capacity.</summary>
    public static HardwareProfile Gpu(ulong freeBytes, ulong totalBytes = 0, string id = "CUDA0") =>
        new(
            [new DeviceInfo(id, "Test GPU", "cuda", totalBytes == 0 ? freeBytes : totalBytes, freeBytes, false)],
            64 * Gib,
            32 * Gib,
            "win-cuda-13.3-x64");

    /// <summary>A machine with no accelerator at all.</summary>
    public static HardwareProfile CpuOnly() => new([], 64 * Gib, 32 * Gib, "win-cpu-x64");
}

/// <summary>
/// A runtime that only prices configurations, for testing everything above the estimator.
/// </summary>
internal sealed class EstimatingRuntime : IInferenceRuntime
{
    private readonly HardwareProfile _hardware;

    public EstimatingRuntime(HardwareProfile hardware) => _hardware = hardware;

    public int EstimateCalls { get; private set; }

    public string Id => "test";

    public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
        ValueTask.FromResult<HardwareProfile?>(_hardware);

    public ValueTask<ModelInfo> InspectModelAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware)
    {
        EstimateCalls++;
        return LlamaCppMemoryEstimator.Estimate(model, options, hardware);
    }

    public ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();
}

[TestClass]
public sealed class LlamaCppMemoryEstimatorTests
{
    [TestMethod]
    public void KvCacheBytes_ScalesLinearlyWithContext()
    {
        var model = FitFixtures.Model();
        var options = new ModelLoadOptions();

        var small = LlamaCppMemoryEstimator.KvCacheBytes(model, options, 4096);
        var large = LlamaCppMemoryEstimator.KvCacheBytes(model, options, 8192);

        Assert.AreEqual(small * 2, large);
    }

    [TestMethod]
    public void KvCacheBytes_MatchesAMeasuredLoad()
    {
        // Pinned to a real measurement, not to the formula that produced it. Loading
        // Qwen3-0.6B-Q4_0 at 40960 tokens reports:
        //   llama_kv_cache: size = 4480.00 MiB (40960 cells, 28 layers, 1/1 seqs)
        var qwen3 = FitFixtures.Model(
            blockCount: 28,
            trainedContext: 40960,
            headCountKv: 8,
            embeddingLength: 1024);

        var bytes = LlamaCppMemoryEstimator.KvCacheBytes(qwen3, new ModelLoadOptions(), 40960);

        Assert.AreEqual(4480UL * 1024 * 1024, bytes);
    }

    [TestMethod]
    public void KvCacheBytes_ChargesASlidingLayerTheWindowRatherThanTheContext()
    {
        // Pinned to a real measurement. gemma-4-12B at 32768 reports two caches, because
        // llama_kv_cache_iswa allocates one of n_ctx cells and another of about the window:
        //   creating non-SWA KV cache, size = 32768 cells -> CUDA0 KV buffer size =  512.00 MiB
        //   creating     SWA KV cache, size =  4608 cells -> CUDA0 KV buffer size = 1440.00 MiB
        // Eight of its 48 blocks attend over the whole context with one KV head; the other 40 slide
        // with eight heads and narrower key and value widths.
        var gemma = FitFixtures.Model(
            blockCount: 48,
            trainedContext: 262144,
            kvElementsPerToken: 8UL * 1 * (512 + 512),
            swaKvElementsPerToken: 40UL * 8 * (256 + 256),
            slidingWindow: 1024,
            slidingLayerCount: 40);

        // The historical measurement used the backend's automatic four-sequence mode.
        var bytes = LlamaCppMemoryEstimator.KvCacheBytes(gemma, new ModelLoadOptions { ParallelSequences = -1 }, 32768);

        Assert.AreEqual((512UL + 1440) * 1024 * 1024, bytes);
    }

    [TestMethod]
    public void KvCacheBytes_StopsGrowingWithContextOnceTheWindowIsReached()
    {
        // The whole point of a sliding layer: its cache is bounded by the window, so raising the
        // context only grows the handful of full-attention blocks. Charging every block the context
        // is what reported this model as needing 199 GB when it needs 12 — ollama#16958, measured
        // there at 18.8x on Gemma 4 26B at 128k.
        var gemma = FitFixtures.Model(
            blockCount: 48,
            trainedContext: 262144,
            kvElementsPerToken: 8UL * 1 * (512 + 512),
            swaKvElementsPerToken: 40UL * 8 * (256 + 256),
            slidingWindow: 1024,
            slidingLayerCount: 40);

        var small = LlamaCppMemoryEstimator.KvCacheBytes(gemma, new ModelLoadOptions(), 32768);
        var large = LlamaCppMemoryEstimator.KvCacheBytes(gemma, new ModelLoadOptions(), 262144);

        // The sliding half is identical at both context lengths; only the full-attention half grew,
        // and it grew by exactly the factor the context did.
        var slidingHalf = 40UL * 8 * (256 + 256) * 1536 * 2;
        Assert.AreEqual((small - slidingHalf) * 8, large - slidingHalf);
    }

    [TestMethod]
    public void ResolveCells_SharesOneSlidingCacheWhenTheBackendUnifies()
    {
        // Explicit automatic concurrency makes llama-server take its auto branch,
        // and four sequences share one allocation. size_swa is then
        // PAD(min(n_ctx, n_swa * n_seq_max + n_ubatch), 256) = PAD(1024*4 + 512, 256) = 4608,
        // which is the cell count the real load printed.
        var gemma = FitFixtures.Model(
            blockCount: 48,
            kvElementsPerToken: 8UL * 1 * (512 + 512),
            swaKvElementsPerToken: 40UL * 8 * (256 + 256),
            slidingWindow: 1024,
            slidingLayerCount: 40);

        var cells = LlamaCppMemoryEstimator.ResolveCells(gemma, new ModelLoadOptions { ParallelSequences = -1 }, 32768);

        Assert.AreEqual(32768UL, cells.Base);
        Assert.AreEqual(4608UL, cells.Sliding);
    }

    [TestMethod]
    public void ResolveCells_GivesEachStreamItsOwnSlidingCacheWhenConcurrencyIsPinned()
    {
        // Passing a count explicitly leaves kv_unified at its default of false
        // (common/common.h:574), so each of the N streams holds n_ctx / N cells. The full-context
        // total is unchanged — which is what the existing "concurrency is not a memory lever"
        // measurement found — but the sliding total is not, because the window is now held per
        // stream rather than shared.
        var gemma = FitFixtures.Model(
            blockCount: 48,
            kvElementsPerToken: 8UL * 1 * (512 + 512),
            swaKvElementsPerToken: 40UL * 8 * (256 + 256),
            slidingWindow: 1024,
            slidingLayerCount: 40);

        var cells = LlamaCppMemoryEstimator.ResolveCells(
            gemma, new ModelLoadOptions { ParallelSequences = 8 }, 32768);

        Assert.AreEqual(32768UL, cells.Base);
        Assert.AreEqual(1536UL * 8, cells.Sliding);
    }

    [TestMethod]
    public void ResolveCells_NeverGivesASlidingCacheMoreCellsThanTheContext()
    {
        // min(size_base, ...) in llama.cpp: at a context shorter than the window there is nothing to
        // slide over, and a sliding cache larger than the full one would be nonsense.
        var gemma = FitFixtures.Model(
            blockCount: 48,
            kvElementsPerToken: 8UL * 1 * (512 + 512),
            swaKvElementsPerToken: 40UL * 8 * (256 + 256),
            slidingWindow: 4096,
            slidingLayerCount: 40);

        var cells = LlamaCppMemoryEstimator.ResolveCells(gemma, new ModelLoadOptions(), 2048);

        Assert.AreEqual(2048UL, cells.Base);
        Assert.AreEqual(2048UL, cells.Sliding);
    }

    [TestMethod]
    public void KvCacheBytes_ChargesOnlyTheBlocksThatHoldACache()
    {
        // Pinned to a real measurement. unsloth/Qwen3.5-9B-GGUF Q4_K_M at its trained 262144
        // context reports, with --log-verbosity 4:
        //   llama_kv_cache: CUDA0 KV buffer size = 8192.00 MiB
        // Eight of its thirty-two blocks attend; the rest hold a recurrent state. Charging all
        // thirty-two predicts 32.0 GB against a real 8.0 GB, which reported a model that fits
        // easily on a 24 GB card as needing 38.3 GB — ollama fixed the same defect in #12186 and
        // still has it open as #12692.
        var hybrid = FitFixtures.Model(
            blockCount: 32,
            trainedContext: 262144,
            headCountKv: 4,
            keyLength: 256,
            valueLength: 256,
            attentionLayerCount: 8);

        var bytes = LlamaCppMemoryEstimator.KvCacheBytes(hybrid, new ModelLoadOptions(), 262144);

        Assert.AreEqual(8192UL * 1024 * 1024, bytes);
    }

    [TestMethod]
    public void KvCacheBytes_AddsTheRecurrentStateAMeasuredHybridReported()
    {
        // The same load reports the recurrent state as its own buffer:
        //   llama_memory_recurrent: CUDA0 RS buffer size = 201.00 MiB (4 cells, 32 layers, 4 seqs)
        // 24 recurrent blocks * (n_embd_r 24576 + n_embd_s 524288) * 4 bytes * 4 sequences.
        var perSequence = (24576UL + 524288) * 24 * sizeof(float);
        var hybrid = FitFixtures.Model(
            blockCount: 32,
            trainedContext: 262144,
            headCountKv: 4,
            keyLength: 256,
            valueLength: 256,
            attentionLayerCount: 8,
            recurrentStateBytes: perSequence);

        var bytes = LlamaCppMemoryEstimator.KvCacheBytes(hybrid, new ModelLoadOptions { ParallelSequences = 4 }, 262144);

        Assert.AreEqual((8192UL * 1024 * 1024) + (201UL * 1024 * 1024), bytes);
    }

    [TestMethod]
    public void RecurrentState_ScalesWithSequencesEvenThoughTheCacheDoesNot()
    {
        // The one term concurrency really moves. The base cache is divided across slots, but
        // the recurrent memory allocates a cell per sequence (llama-memory-recurrent.cpp), so the
        // two halves of this number behave in opposite ways: the difference between these is seven
        // more sequences' worth of state and nothing else.
        const ulong perSequence = 1024;
        var hybrid = FitFixtures.Model(
            blockCount: 32,
            headCountKv: 4,
            attentionLayerCount: 8,
            recurrentStateBytes: perSequence);

        var single = LlamaCppMemoryEstimator.KvCacheBytes(hybrid, new ModelLoadOptions(), 4096);
        var eight = LlamaCppMemoryEstimator.KvCacheBytes(
            hybrid,
            new ModelLoadOptions { ParallelSequences = 8 },
            4096);

        Assert.AreEqual(perSequence * 7, eight - single);
    }

    [TestMethod]
    public void ResolveSequenceCount_MatchesTheWorkerArgumentIncludingOne()
    {
        foreach (var count in new[] { 1, 4, 8 })
        {
            var options = new ModelLoadOptions { ParallelSequences = count };
            var arguments = LlamaServerArguments.Build("m.gguf", 1, "t", options).ToArray();
            var workerCount = int.Parse(arguments[Array.IndexOf(arguments, "--parallel") + 1], System.Globalization.CultureInfo.InvariantCulture);
            Assert.AreEqual(workerCount, LlamaCppMemoryEstimator.ResolveSequenceCount(options));
        }

        Assert.AreEqual(1, LlamaCppMemoryEstimator.ResolveSequenceCount(new ModelLoadOptions()));
        Assert.AreEqual(LlamaCppMemoryEstimator.DefaultParallelSequences,
            LlamaCppMemoryEstimator.ResolveSequenceCount(new ModelLoadOptions { ParallelSequences = -1 }));
    }

    [TestMethod]
    public void DefaultSingleSequence_ChargesOneSlidingWindowAndOneRecurrentCell()
    {
        var model = FitFixtures.Model(swaKvElementsPerToken: 2048, slidingWindow: 1024,
            slidingLayerCount: 4, recurrentStateBytes: 1024);
        var options = new ModelLoadOptions();
        var cells = LlamaCppMemoryEstimator.ResolveCells(model, options, 32768);
        Assert.AreEqual(32768UL, cells.Base);
        Assert.AreEqual(1536UL, cells.Sliding);
        Assert.AreEqual(1024UL, LlamaCppMemoryEstimator.RecurrentStateBytes(model, options));
    }

    [TestMethod]
    public void KvCacheBytes_DoesNotScaleWithConcurrentSequences()
    {
        // llama.cpp divides one --ctx-size allocation among slots rather than giving each its own
        // (llama-context.cpp: n_ctx_seq = kv_unified ? n_ctx : n_ctx / n_seq_max). Measured: at
        // --ctx-size 40960, --parallel 1 reports n_ctx_seq 40960 and --parallel 8 reports 5120,
        // with the same cache allocated. Multiplying here would have overstated a --parallel 8 load
        // eightfold and sent the user chasing a remedy that saves nothing.
        var model = FitFixtures.Model();

        var single = LlamaCppMemoryEstimator.KvCacheBytes(model, new ModelLoadOptions(), 4096);
        var eight = LlamaCppMemoryEstimator.KvCacheBytes(
            model,
            new ModelLoadOptions { ParallelSequences = 8 },
            4096);

        Assert.AreEqual(single, eight);
    }

    [TestMethod]
    public void KvCacheBytes_ChargesQuantizedCachesTheirScales()
    {
        // A quantized cache is packed in 32-element blocks carrying a 16-bit scale, so q8_0 is
        // 34/64 of f16 rather than exactly half. Assuming the clean halving under-estimates.
        var model = FitFixtures.Model();

        var f16 = LlamaCppMemoryEstimator.KvCacheBytes(model, new ModelLoadOptions(), 4096);
        var q8 = LlamaCppMemoryEstimator.KvCacheBytes(
            model,
            new ModelLoadOptions { KvCacheType = KvCacheType.Q8_0 },
            4096);
        var q4 = LlamaCppMemoryEstimator.KvCacheBytes(
            model,
            new ModelLoadOptions { KvCacheType = KvCacheType.Q4_0 },
            4096);

        Assert.AreEqual(f16 * 34 / 64, q8);
        Assert.AreEqual(f16 * 18 / 64, q4);
    }

    [TestMethod]
    public void ResolveContextLength_DefaultsToTheTrainedLengthNotToFreeMemory()
    {
        // A default derived from free VRAM is what made "-c 0" stop meaning what it said in
        // llama.cpp#18376, and what made tiered defaults exhaust VRAM in ollama#14116.
        var model = FitFixtures.Model(trainedContext: 8192);

        var resolved = LlamaCppMemoryEstimator.ResolveContextLength(model, new ModelLoadOptions());

        Assert.AreEqual(8192, resolved);
    }

    [TestMethod]
    public void ResolveContextLength_HonoursAnExplicitRequest()
    {
        var model = FitFixtures.Model(trainedContext: 8192);

        var resolved = LlamaCppMemoryEstimator.ResolveContextLength(
            model,
            new ModelLoadOptions { ContextLength = 2048 });

        Assert.AreEqual(2048, resolved);
    }

    [TestMethod]
    public void Estimate_ReportsTotalAsTheSumOfItsParts()
    {
        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(),
            new ModelLoadOptions(),
            FitFixtures.Gpu(24 * FitFixtures.Gib));

        Assert.AreEqual(
            estimate.WeightsBytes + estimate.KvCacheBytes + estimate.ComputeBufferBytes,
            estimate.TotalBytes);
    }

    [TestMethod]
    public void Estimate_DeductsLazyPerLayerEmbeddingAndRespectsProjectorMode()
    {
        // Qwen4-35B-A3B IQ4_XS keeps its 10.73 GiB per_layer_token_embd.weight (> 4 GiB) on disk
        // under default --lazy-mode auto, plus a 0.84 GiB mmproj.
        const ulong lazyPle = 11_520_258_048UL;
        const ulong projector = 902_822_624UL;
        const ulong totalOnDisk = 31_018_404_608UL + projector;
        var qwen4 = FitFixtures.Model(
            fileSizeBytes: totalOnDisk,
            blockCount: 41,
            trainedContext: 1_048_576,
            headCountKv: 4,
            keyLength: 256,
            valueLength: 256,
            attentionLayerCount: 11) with
        {
            LazyWeightsBytes = lazyPle,
            ProjectorWeightsBytes = projector,
        };

        var gpu24 = FitFixtures.Gpu(22_500UL * 1024 * 1024);
        var defaultFit = LlamaCppMemoryEstimator.Estimate(qwen4, new ModelLoadOptions { ContextLength = 32768 }, gpu24);
        Assert.IsTrue(defaultFit.FitsFullyOnDevices);
        Assert.AreEqual(totalOnDisk - lazyPle, defaultFit.WeightsBytes);

        var hostProjector = LlamaCppMemoryEstimator.Estimate(
            qwen4,
            new ModelLoadOptions { ContextLength = 32768, ProjectorMode = ProjectorMode.Host },
            gpu24);
        Assert.AreEqual(totalOnDisk - lazyPle, hostProjector.WeightsBytes);
        Assert.AreEqual(projector, hostProjector.HostProjectorBytes);
        Assert.AreEqual(projector, hostProjector.HostBytes);
        Assert.AreEqual(0UL, hostProjector.SpilledHostBytes);
        Assert.AreEqual(totalOnDisk - lazyPle - projector + hostProjector.KvCacheBytes + hostProjector.ComputeBufferBytes, hostProjector.DeviceBytes);
        Assert.IsTrue(hostProjector.FitsFullyOnDevices);

        using (var chartWriter = new StringWriter())
        {
            Rodel.Inference.Server.MemoryView.Write(
                new Rodel.Inference.Server.ConsoleReporter(chartWriter, interactive: false),
                hostProjector,
                22_500UL * 1024 * 1024,
                "free on CUDA0");
            var chart = chartWriter.ToString();
            StringAssert.Contains(chart, "host projector");
            StringAssert.Contains(chart, "combined");
        }

        var disabledProjector = LlamaCppMemoryEstimator.Estimate(
            qwen4,
            new ModelLoadOptions { ContextLength = 32768, ProjectorMode = ProjectorMode.Disabled },
            gpu24);
        Assert.AreEqual(totalOnDisk - lazyPle - projector, disabledProjector.WeightsBytes);
        Assert.AreEqual(0UL, disabledProjector.HostBytes);
        Assert.IsTrue(disabledProjector.TotalBytes < hostProjector.TotalBytes);

        // On CPU-only hosts, a host-placed projector still occupies host memory; a disabled one does not.
        var cpuHostProjector = LlamaCppMemoryEstimator.Estimate(
            qwen4,
            new ModelLoadOptions { ContextLength = 32768, ProjectorMode = ProjectorMode.Host },
            FitFixtures.CpuOnly());
        Assert.AreEqual(totalOnDisk - lazyPle, cpuHostProjector.WeightsBytes);
        Assert.IsFalse(cpuHostProjector.FitsFullyOnDevices);
        var cpuDisabledProjector = LlamaCppMemoryEstimator.Estimate(
            qwen4,
            new ModelLoadOptions { ContextLength = 32768, ProjectorMode = ProjectorMode.Disabled },
            FitFixtures.CpuOnly());
        Assert.AreEqual(totalOnDisk - lazyPle - projector, cpuDisabledProjector.WeightsBytes);
    }

    [TestMethod]
    public void GgufMetadata_DetectsLazyPerLayerEmbeddingAboveFourGiBAndTrailingShard()
    {
        // Q4_0 (type 2): block 32, 18 bytes/block. 128 * 160_003_584 / 32 * 18 = 11_520_258_048 bytes (> 4 GiB).
        using var largeStream = GgufBuilder.Model("qwen4exp")
            .Tensor("per_layer_token_embd.weight", 2, 128, 160_003_584)
            .Stream();
        Assert.AreEqual(11_520_258_048UL, GgufMetadata.Read(largeStream).LazyWeightsBytes);

        // Architectures that do not mark per_layer_token_embd.weight as TENSOR_READ_LAZY (such as gemma3n) stay resident.
        using var gemma3nStream = GgufBuilder.Model("gemma3n")
            .Tensor("per_layer_token_embd.weight", 2, 128, 160_003_584)
            .Stream();
        Assert.AreEqual(0UL, GgufMetadata.Read(gemma3nStream).LazyWeightsBytes);

        // Below 4 GiB stays resident under --lazy-mode auto.
        using var smallStream = GgufBuilder.Model("qwen4exp")
            .Tensor("per_layer_token_embd.weight", 2, 128, 1024)
            .Stream();
        Assert.AreEqual(0UL, GgufMetadata.Read(smallStream).LazyWeightsBytes);

        // Split Gemma4 GGUF where per_layer_token_embd.weight lives in shard 2 (without general.architecture),
        // using upstream's actual key `embedding_length_per_layer_input`.
        var root = Path.Combine(Path.GetTempPath(), "rodel-ple-split-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var shard1 = Path.Combine(root, "gemma4-00001-of-00002.gguf");
            var shard2 = Path.Combine(root, "gemma4-00002-of-00002.gguf");
            File.WriteAllBytes(shard1, GgufBuilder.Model("gemma4")
                .UInt32Value("split.count", 2)
                .UInt32Value("gemma4.embedding_length_per_layer_input", 256)
                .Build());
            File.WriteAllBytes(shard2, new GgufBuilder()
                .Tensor("per_layer_token_embd.weight", 2, 128, 160_003_584)
                .Build());

            var info = GgufModelInspector.Inspect(new ModelArtifacts(shard1));
            Assert.AreEqual(11_520_258_048UL, info.LazyWeightsBytes);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void Estimate_FitsWhenTheDeviceHasRoom()
    {
        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 4096 },
            FitFixtures.Gpu(24 * FitFixtures.Gib));

        Assert.IsTrue(estimate.FitsFullyOnDevices);
        Assert.AreEqual(0UL, estimate.HostBytes);
        Assert.AreEqual(32, estimate.GpuLayers);
    }

    [TestMethod]
    public void Estimate_SpillsToTheHostWhenItDoesNotFit()
    {
        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(fileSizeBytes: 40 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 4096 },
            FitFixtures.Gpu(8 * FitFixtures.Gib));

        Assert.IsFalse(estimate.FitsFullyOnDevices);
        Assert.IsGreaterThan(0UL, estimate.HostBytes);
        Assert.IsLessThan(32, estimate.GpuLayers);
    }

    [TestMethod]
    public void Estimate_PlacesNothingOnDeviceWhenThereIsNoAccelerator()
    {
        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(),
            new ModelLoadOptions(),
            FitFixtures.CpuOnly());

        Assert.AreEqual(0, estimate.GpuLayers);
        Assert.AreEqual(0UL, estimate.DeviceBytes);
        Assert.AreEqual(estimate.TotalBytes, estimate.HostBytes);
        Assert.IsFalse(estimate.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_HasNoHiddenSafetyFactor()
    {
        // Over-estimation is not free: ollama#17099 is a 1.2 GiB inflation that spilled a tenth of a
        // model to the CPU and cost 33.8 -> 4.7 tokens per second. A caller that wants headroom asks
        // for it; the estimator never adds its own.
        var model = FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib);
        var options = new ModelLoadOptions { ContextLength = 4096, BatchSize = 512 };

        var estimate = LlamaCppMemoryEstimator.Estimate(model, options, FitFixtures.Gpu(24 * FitFixtures.Gib));

        var kv = LlamaCppMemoryEstimator.KvCacheBytes(model, options, 4096);
        var compute = LlamaCppMemoryEstimator.ComputeBufferBytes(model, 512);

        Assert.AreEqual(4 * FitFixtures.Gib, estimate.WeightsBytes);
        Assert.AreEqual(kv, estimate.KvCacheBytes);
        Assert.AreEqual(compute, estimate.ComputeBufferBytes);
    }

    [TestMethod]
    public void ComputeBufferBytes_MatchesMeasuredBuffers()
    {
        // Measured on a real load of Qwen3-0.6B-Q4_0 (n_embd 1024) while varying the physical batch:
        //   ubatch 128 -> 7.50 MiB, ubatch 512 -> 30.01 MiB.
        var qwen3 = FitFixtures.Model(embeddingLength: 1024);

        Assert.AreEqual(30UL * 1024 * 1024, LlamaCppMemoryEstimator.ComputeBufferBytes(qwen3, 512));
        Assert.AreEqual((ulong)(7.5 * 1024 * 1024), LlamaCppMemoryEstimator.ComputeBufferBytes(qwen3, 128));
    }

    [TestMethod]
    public void ComputeBufferBytes_DoesNotGrowPastThePhysicalBatch()
    {
        // The graph is allocated for n_ubatch, which llama.cpp caps at 512 by default. Sizing from
        // the logical batch, which defaults to 2048, would overstate the buffer fourfold.
        var model = FitFixtures.Model();

        Assert.AreEqual(
            LlamaCppMemoryEstimator.ComputeBufferBytes(model, 512),
            LlamaCppMemoryEstimator.ComputeBufferBytes(model, 4096));

        Assert.AreEqual(
            LlamaCppMemoryEstimator.ComputeBufferBytes(model, 512),
            LlamaCppMemoryEstimator.ComputeBufferBytes(model, null));
    }

    [TestMethod]
    public void Estimate_HonoursAnExplicitMargin()
    {
        // The margin is an argument rather than a constant, so the caller that wants room for
        // another consumer is the one that decides how much.
        var model = FitFixtures.Model(fileSizeBytes: 6 * FitFixtures.Gib);
        var options = new ModelLoadOptions { ContextLength = 2048 };
        var hardware = FitFixtures.Gpu(8 * FitFixtures.Gib);

        var exact = LlamaCppMemoryEstimator.Estimate(model, options, hardware);
        var reserved = LlamaCppMemoryEstimator.Estimate(model, options, hardware, 4 * FitFixtures.Gib);

        Assert.IsTrue(exact.FitsFullyOnDevices);
        Assert.IsFalse(reserved.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_CountsAnIntegratedDeviceLikeAnyOther()
    {
        // Excluding integrated devices would make every Apple Silicon and APU machine look GPU-less.
        // The free figure comes from the backend that will do the allocating, so it is not the
        // inflated WDDM number behind ollama#8181.
        var integrated = new HardwareProfile(
            [new DeviceInfo("Vulkan0", "AMD Radeon Graphics", "vulkan", 16 * FitFixtures.Gib, 12 * FitFixtures.Gib, true)],
            32 * FitFixtures.Gib,
            16 * FitFixtures.Gib,
            "win-vulkan-x64");

        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 2048 },
            integrated);

        Assert.AreEqual(32, estimate.GpuLayers);
        Assert.IsTrue(estimate.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_IgnoresDevicesTheCallerDidNotSelect()
    {
        var hardware = new HardwareProfile(
            [
                new DeviceInfo("CUDA0", "A", "cuda", 24 * FitFixtures.Gib, 24 * FitFixtures.Gib, false),
                new DeviceInfo("CUDA1", "B", "cuda", 4 * FitFixtures.Gib, 1 * FitFixtures.Gib, false),
            ],
            64 * FitFixtures.Gib,
            32 * FitFixtures.Gib,
            "win-cuda-13.3-x64");

        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(fileSizeBytes: 8 * FitFixtures.Gib),
            new ModelLoadOptions { ContextLength = 2048, DeviceIds = ["CUDA1"] },
            hardware);

        Assert.IsFalse(estimate.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_ChargesTheBackendOverheadOncePerDevice()
    {
        // Two cards pay for two CUDA contexts. Charging it once would overstate what a second card
        // adds by roughly half a gigabyte.
        var single = FitFixtures.Gpu(8 * FitFixtures.Gib);
        var dual = new HardwareProfile(
            [
                new DeviceInfo("CUDA0", "A", "cuda", 8 * FitFixtures.Gib, 8 * FitFixtures.Gib, false),
                new DeviceInfo("CUDA1", "B", "cuda", 8 * FitFixtures.Gib, 8 * FitFixtures.Gib, false),
            ],
            64 * FitFixtures.Gib,
            32 * FitFixtures.Gib,
            "win-cuda-13.3-x64");

        var model = FitFixtures.Model(fileSizeBytes: 14 * FitFixtures.Gib);
        var options = new ModelLoadOptions { ContextLength = 2048 };

        var one = LlamaCppMemoryEstimator.Estimate(model, options, single);
        var two = LlamaCppMemoryEstimator.Estimate(model, options, dual);

        Assert.IsLessThan(two.GpuLayers, one.GpuLayers);
        Assert.IsFalse(one.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_BudgetsPerDeviceRatherThanAgainstTheAggregate()
    {
        // Ten cards of 1 GiB hold 10 GiB between them, which as one pool would take this model
        // whole. Per device they cannot: each pays 457 MiB of backend overhead and then fits only
        // two layers. Summing VRAM is the failure shape of llama.cpp#5848, where 31 GiB across two
        // cards would not take a 26 GiB model.
        var model = FitFixtures.Model(fileSizeBytes: 8 * FitFixtures.Gib);
        var options = new ModelLoadOptions { ContextLength = 2048 };

        var many = LlamaCppMemoryEstimator.Estimate(
            model,
            options,
            new HardwareProfile(
                [.. Enumerable.Range(0, 10).Select(i =>
                    new DeviceInfo($"CUDA{i}", "Small", "cuda", FitFixtures.Gib, FitFixtures.Gib, false))],
                64 * FitFixtures.Gib,
                32 * FitFixtures.Gib,
                "win-cuda-13.3-x64"));

        var pooled = LlamaCppMemoryEstimator.Estimate(model, options, FitFixtures.Gpu(10 * FitFixtures.Gib));

        Assert.IsTrue(pooled.FitsFullyOnDevices, "the same memory in one device does fit");
        Assert.IsFalse(many.FitsFullyOnDevices, "split across ten devices it must not");
        Assert.IsLessThan(model.BlockCount, many.GpuLayers);
    }

    [TestMethod]
    public void Estimate_FillsOneDeviceBeforeTheNext()
    {
        // llama.cpp's default --split-mode layer gives each device a contiguous slice, and layer
        // l's cache lives on the device holding layer l. A second card therefore adds capacity, and
        // the whole model becomes placeable where one card could not take it.
        var model = FitFixtures.Model(fileSizeBytes: 8 * FitFixtures.Gib);
        var options = new ModelLoadOptions { ContextLength = 2048 };

        var one = LlamaCppMemoryEstimator.Estimate(model, options, FitFixtures.Gpu(8 * FitFixtures.Gib));
        var two = LlamaCppMemoryEstimator.Estimate(
            model,
            options,
            new HardwareProfile(
                [
                    new DeviceInfo("CUDA0", "A", "cuda", 8 * FitFixtures.Gib, 8 * FitFixtures.Gib, false),
                    new DeviceInfo("CUDA1", "B", "cuda", 8 * FitFixtures.Gib, 8 * FitFixtures.Gib, false),
                ],
                64 * FitFixtures.Gib,
                32 * FitFixtures.Gib,
                "win-cuda-13.3-x64"));

        Assert.IsFalse(one.FitsFullyOnDevices);
        Assert.IsTrue(two.FitsFullyOnDevices);
        Assert.IsGreaterThan(one.GpuLayers, two.GpuLayers);
    }

    [TestMethod]
    public void Estimate_ChargesTheExactTotalWhenEveryLayerIsPlaced()
    {
        // The per-layer share is a division and loses a remainder, so summing it back would report a
        // few bytes spilling on a load that fits entirely.
        var estimate = LlamaCppMemoryEstimator.Estimate(
            FitFixtures.Model(fileSizeBytes: (4 * FitFixtures.Gib) + 7, blockCount: 33),
            new ModelLoadOptions { ContextLength = 2048 },
            FitFixtures.Gpu(24 * FitFixtures.Gib));

        Assert.AreEqual(estimate.TotalBytes, estimate.DeviceBytes);
        Assert.AreEqual(0UL, estimate.HostBytes);
        Assert.IsTrue(estimate.FitsFullyOnDevices);
    }

    [TestMethod]
    public void Estimate_ChargesComputeBufferToFirstDeviceThatFitsComputePlusAtLeastOneLayer()
    {
        var model = FitFixtures.Model(fileSizeBytes: 4 * FitFixtures.Gib, blockCount: 32);
        var options = new ModelLoadOptions { ContextLength = 2048, BatchSize = 512 };

        var kv = LlamaCppMemoryEstimator.KvCacheBytes(model, options, 2048);
        var compute = LlamaCppMemoryEstimator.ComputeBufferBytes(model, 512);
        var perLayer = (model.FileSizeBytes / 32UL) + (kv / 32UL);

        // Give CUDA1 enough free memory for PerDeviceOverhead + 32 full layers, but NOT compute too.
        // If an empty/tiny CUDA0 wrongly consumed the compute-buffer flag, CUDA1 would appear to fit
        // all 32 layers without paying for compute.
        var cuda1ExactWithoutCompute = LlamaCppMemoryEstimator.PerDeviceOverheadBytes + (perLayer * 32UL);

        // Case 1: CUDA0 has less free memory than compute after overhead.
        var hardwareEmptyFirst = new HardwareProfile(
            [
                new DeviceInfo("CUDA0", "Tiny", "cuda", 1 * FitFixtures.Gib, LlamaCppMemoryEstimator.PerDeviceOverheadBytes + (compute / 2), false),
                new DeviceInfo("CUDA1", "Main", "cuda", 24 * FitFixtures.Gib, cuda1ExactWithoutCompute, false),
            ],
            64 * FitFixtures.Gib,
            32 * FitFixtures.Gib,
            "win-cuda-13.3-x64");

        var estimate1 = LlamaCppMemoryEstimator.Estimate(model, options, hardwareEmptyFirst);
        Assert.IsFalse(estimate1.FitsFullyOnDevices);
        Assert.IsLessThan(32, estimate1.GpuLayers);

        // Case 2: CUDA0 fits compute alone, but NOT compute + 1 layer. It still takes 0 layers and
        // MUST NOT consume the compute charge from CUDA1.
        var hardwareComputeOnlyFirst = new HardwareProfile(
            [
                new DeviceInfo("CUDA0", "Almost", "cuda", 2 * FitFixtures.Gib, LlamaCppMemoryEstimator.PerDeviceOverheadBytes + compute + (perLayer / 2), false),
                new DeviceInfo("CUDA1", "Main", "cuda", 24 * FitFixtures.Gib, cuda1ExactWithoutCompute, false),
            ],
            64 * FitFixtures.Gib,
            32 * FitFixtures.Gib,
            "win-cuda-13.3-x64");

        var estimate2 = LlamaCppMemoryEstimator.Estimate(model, options, hardwareComputeOnlyFirst);
        Assert.IsFalse(estimate2.FitsFullyOnDevices);
        Assert.IsLessThan(32, estimate2.GpuLayers);

        // Adding compute room on CUDA1 makes all 32 layers fit cleanly.
        var hardwareWithComputeRoom = new HardwareProfile(
            [
                new DeviceInfo("CUDA0", "Tiny", "cuda", 1 * FitFixtures.Gib, LlamaCppMemoryEstimator.PerDeviceOverheadBytes + (compute / 2), false),
                new DeviceInfo("CUDA1", "Main", "cuda", 24 * FitFixtures.Gib, cuda1ExactWithoutCompute + compute, false),
            ],
            64 * FitFixtures.Gib,
            32 * FitFixtures.Gib,
            "win-cuda-13.3-x64");

        var estimate3 = LlamaCppMemoryEstimator.Estimate(model, options, hardwareWithComputeRoom);
        Assert.IsTrue(estimate3.FitsFullyOnDevices);
        Assert.AreEqual(32, estimate3.GpuLayers);
    }
}
