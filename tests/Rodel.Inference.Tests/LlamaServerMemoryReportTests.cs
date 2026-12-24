// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Diagnostics;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class LlamaServerMemoryReportTests
{
    // Captured verbatim from a real load of Qwen3-0.6B-Q4_0 at --ctx-size 4096 on an RTX 4090,
    // launched with --log-verbosity 4. Inventing these would defeat the purpose of the parser.
    private const string RealLoad = """
        llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4090) (0000:01:00.0) - 23036 MiB free
        load_tensors: offloaded 29/29 layers to GPU
        load_tensors:   CPU_Mapped model buffer size =    83.46 MiB
        load_tensors:        CUDA0 model buffer size =   319.96 MiB
        llama_context:  CUDA_Host  output buffer size =     2.32 MiB
        llama_kv_cache:      CUDA0 KV buffer size =   448.00 MiB
        llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  4/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
        sched_reserve:      CUDA0 compute buffer size =    30.01 MiB
        sched_reserve:  CUDA_Host compute buffer size =     8.01 MiB
        """;

    private static LlamaServerMemoryReport Observe(string output)
    {
        var report = new LlamaServerMemoryReport();
        foreach (var line in output.Split('\n'))
        {
            report.Observe(line.TrimEnd('\r'));
        }

        return report;
    }

    // Captured verbatim from a real load of gemma-4-12B at --ctx-size 32768 on an RTX 4090. A
    // sliding-window model keeps two KV caches, and the worker announces both under an identical
    // prefix — which is the whole difficulty.
    private const string SlidingLoad = """
        llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4090) (0000:01:00.0) - 23036 MiB free
        load_tensors: offloaded 49/49 layers to GPU
        load_tensors:        CUDA0 model buffer size =  6900.00 MiB
        llama_kv_cache_iswa: creating non-SWA KV cache, size = 32768 cells
        llama_kv_cache:      CUDA0 KV buffer size =   512.00 MiB
        llama_kv_cache_iswa: creating     SWA KV cache, size = 4608 cells
        llama_kv_cache:      CUDA0 KV buffer size =  1440.00 MiB
        sched_reserve:      CUDA0 compute buffer size =   112.00 MiB
        """;

    /// <summary>
    /// A sliding-window model's two caches are both counted.
    /// </summary>
    /// <remarks>
    /// They arrive under the same component, device and kind, so keying by those three alone lets
    /// the second silently overwrite the first and the total loses a whole cache. That is ollama
    /// <see href="https://github.com/ollama/ollama/issues/17037">#17037</see>, where <c>ollama ps</c>
    /// under-reports a gemma3 load by 2.4 GiB at 128k. llama.cpp names each cache on the line
    /// before, so the name is the discriminator.
    /// </remarks>
    [TestMethod]
    public void Observe_CountsBothCachesOfASlidingWindowModel()
    {
        var report = Observe(SlidingLoad);

        Assert.AreEqual(Mib(6900.00, 512.00, 1440.00, 112.00), report.DeviceMemoryBytes()["CUDA0"]);
    }

    /// <summary>
    /// The fitting pass still loses to the real load, cache by cache.
    /// </summary>
    /// <remarks>
    /// The reason the caches are keyed rather than summed. `llama-server` announces every buffer
    /// once while fitting parameters and again while loading, and totalling both would roughly
    /// double the measurement — the defect the last-writer-wins rule exists to prevent, which had
    /// to keep working once a second cache was added to the key.
    /// </remarks>
    [TestMethod]
    public void Observe_LetsTheRealLoadReplaceTheFittingPass_ForEachCacheSeparately()
    {
        var report = Observe(SlidingLoad + "\n" + """
            llama_kv_cache_iswa: creating non-SWA KV cache, size = 32768 cells
            llama_kv_cache:      CUDA0 KV buffer size =   600.00 MiB
            llama_kv_cache_iswa: creating     SWA KV cache, size = 4608 cells
            llama_kv_cache:      CUDA0 KV buffer size =  1500.00 MiB
            """);

        Assert.AreEqual(Mib(6900.00, 600.00, 1500.00, 112.00), report.DeviceMemoryBytes()["CUDA0"]);
    }

    /// <summary>Converts a reported figure the way one allocation is converted, then totals.</summary>
    /// <remarks>
    /// Each buffer is a separate allocation and is rounded on its own, so the expected total is the
    /// sum of rounded values rather than the rounding of a summed value.
    /// </remarks>
    private static ulong Mib(params double[] values) =>
        values.Aggregate(0UL, (sum, value) => sum + (ulong)(value * 1024 * 1024));

    [TestMethod]
    public void Observe_TotalsDeviceBuffersPerDevice()
    {
        // 319.96 model + 448.00 KV + 30.01 compute on CUDA0. The host buffers are not in there,
        // which is the whole point of the GPU/host split.
        var devices = Observe(RealLoad).DeviceMemoryBytes();

        Assert.AreEqual(1, devices.Count);
        Assert.AreEqual(Mib(319.96, 448.00, 30.01), devices["CUDA0"]);
    }

    [TestMethod]
    public void Observe_KeepsHostBuffersOutOfDeviceTotals()
    {
        // 83.46 CPU_Mapped model + 2.32 CUDA_Host output + 8.01 CUDA_Host compute.
        var report = Observe(RealLoad);

        Assert.AreEqual(Mib(83.46, 2.32, 8.01), report.HostMemoryBytes());
    }

    [TestMethod]
    public void Observe_ReadsFreeMemoryAsTheWorkerSawIt()
    {
        var free = Observe(RealLoad).FreeAtLoadBytes();

        Assert.AreEqual(23036UL * 1024 * 1024, free["CUDA0"]);
    }

    [TestMethod]
    public void Observe_ReadsTheOffloadedLayerCount()
    {
        // llama.cpp counts the output layer, so a 28-block model reports 29/29. Both numbers are
        // kept as reported rather than reconciled against the block count.
        var report = Observe(RealLoad);

        Assert.AreEqual(29, report.OffloadedLayers);
        Assert.AreEqual(29, report.TotalLayers);
    }

    [TestMethod]
    public void Observe_LetsALaterReportReplaceAnEarlierOne()
    {
        // The parameter-fitting pass allocates nothing but announces the same buffers with different
        // values first. Summing every announcement would roughly double the measurement.
        var report = Observe("""
            sched_reserve:      CUDA0 compute buffer size =   120.04 MiB
            sched_reserve:      CUDA0 compute buffer size =    30.01 MiB
            """);

        Assert.AreEqual((ulong)(30.01 * 1024 * 1024), report.DeviceMemoryBytes()["CUDA0"]);
    }

    [TestMethod]
    public void Observe_KeepsBuffersOfDifferentKindsApart()
    {
        var report = Observe("""
            load_tensors:        CUDA0 model buffer size =   100.00 MiB
            llama_kv_cache:      CUDA0 KV buffer size =    50.00 MiB
            """);

        Assert.AreEqual(150UL * 1024 * 1024, report.DeviceMemoryBytes()["CUDA0"]);
    }

    [TestMethod]
    public void Observe_TotalsSeveralDevicesSeparately()
    {
        // Placement is per device, so the measurement has to be too.
        var report = Observe("""
            load_tensors:        CUDA0 model buffer size =   100.00 MiB
            load_tensors:        CUDA1 model buffer size =   200.00 MiB
            """);

        var devices = report.DeviceMemoryBytes();

        Assert.AreEqual(100UL * 1024 * 1024, devices["CUDA0"]);
        Assert.AreEqual(200UL * 1024 * 1024, devices["CUDA1"]);
    }

    [TestMethod]
    public void Observe_ToleratesALogPrefix()
    {
        // The parser is not anchored to the start of a line, so adding or removing the timestamp and
        // level flags cannot silently stop it matching.
        var report = Observe("0.00.318.010 I load_tensors:        CUDA0 model buffer size =   319.96 MiB");

        Assert.AreEqual((ulong)(319.96 * 1024 * 1024), report.DeviceMemoryBytes()["CUDA0"]);
    }

    [TestMethod]
    public void Observe_IgnoresUnrelatedOutput()
    {
        var report = Observe("""
            srv    load_model: loading model
            main: server is listening on http://127.0.0.1:8080
            """);

        Assert.IsFalse(report.HasMeasurements);
        Assert.AreEqual(0, report.DeviceMemoryBytes().Count);
    }

    [TestMethod]
    [DataRow("CUDA0", true)]
    [DataRow("CUDA0_Mapped", true)]
    [DataRow("MTL0_Mapped", true)]
    [DataRow("ROCm0", true)]
    [DataRow("Vulkan0", true)]
    [DataRow("CPU", false)]
    [DataRow("BLAS", false)]
    [DataRow("CPU_Mapped", false)]
    [DataRow("CPU_REPACK", false)]
    [DataRow("CUDA_Host", false)]
    public void IsDeviceBuffer_SeparatesDeviceMemoryFromHostMemory(string backend, bool expected)
    {
        // The names do not say what they mean: CPU_Mapped is host memory holding mapped weights
        // while MTL0_Mapped is device memory doing the same job, and CUDA_Host is pinned host memory
        // despite the vendor prefix.
        Assert.AreEqual(expected, LlamaServerMemoryReport.IsDeviceBuffer(backend));
    }

    [TestMethod]
    [DataRow("CUDA0", "CUDA0")]
    [DataRow("CUDA0_Mapped", "CUDA0")]
    [DataRow("MTL0_Mapped", "MTL0")]
    [DataRow("CUDA0_REPACK", "CUDA0")]
    [DataRow("CUDA0_Private", "CUDA0")]
    public void DeviceOf_FoldsAliasesOntoOneDevice(string backend, string expected)
    {
        // One device reports buffers under several names; counting them as separate devices would
        // split a single card's total in two.
        Assert.AreEqual(expected, LlamaServerMemoryReport.DeviceOf(backend));
    }

    [TestMethod]
    public void Observe_RemapsWorkerLocalDevicesBackToHostIds()
    {
        var report = new LlamaServerMemoryReport
        {
            DeviceIdMap = LlamaServerArguments.BuildDeviceIdMap(["CUDA2", "CUDA0"]),
        };

        report.Observe("llama_prepare_model_devices: using device CUDA0 (RTX 4090) (0000:02:00.0) - 20000 MiB free");
        report.Observe("llama_prepare_model_devices: using device CUDA1 (RTX 3090) (0000:01:00.0) - 18000 MiB free");
        report.Observe("load_tensors:        CUDA0_Mapped model buffer size =   100.00 MiB");
        report.Observe("llama_kv_cache:      CUDA0 KV buffer size =    50.00 MiB");
        report.Observe("load_tensors:        CUDA1 model buffer size =   200.00 MiB");

        var devices = report.DeviceMemoryBytes();
        Assert.AreEqual(2, devices.Count);
        Assert.AreEqual(Mib(100.00, 50.00), devices["CUDA2"]);
        Assert.AreEqual(Mib(200.00), devices["CUDA0"]);

        var free = report.FreeAtLoadBytes();
        Assert.AreEqual(20000UL * 1024 * 1024, free["CUDA2"]);
        Assert.AreEqual(18000UL * 1024 * 1024, free["CUDA0"]);
    }

    [TestMethod]
    public async Task Observe_SurvivesMalformedNumericLogLinesAndKeepsDrainAlive()
    {
        var report = new LlamaServerMemoryReport();
        var observerErrors = new List<Exception>();

        const string log = """
            load_tensors:        CUDA0 model buffer size =   1.2.3 MiB
            moe:                 CUDA0 MoE cache size = ... MiB
            llama_prepare_model_devices: using device CUDA0 (GPU) - 99999999999999999999999999999 MiB free
            load_tensors: offloaded 99999999999999999999/99999999999999999999 layers to GPU
            load_tensors:        CUDA0 model buffer size =   320.00 MiB
            load_tensors: offloaded 29/29 layers to GPU
            """;

        using var reader = new StringReader(log);
        await using var drain = new ProcessOutputDrain(
            reader,
            observer: report.Observe,
            onObserverError: observerErrors.Add);
        await drain.Completion;

        Assert.AreEqual(0, observerErrors.Count, "Malformed numbers must be ignored without throwing.");
        Assert.IsTrue(report.HasMeasurements);
        Assert.AreEqual(Mib(320.00), report.DeviceMemoryBytes()["CUDA0"]);
        Assert.AreEqual(29, report.OffloadedLayers);
        Assert.AreEqual(29, report.TotalLayers);
    }

    [TestMethod]
    public async Task CollectMetricsAsync_DistinguishesAbsentMeasurementFromMeasuredZero()
    {
        var startInfo = OperatingSystem.IsWindows()
            ? new ProcessStartInfo("cmd.exe", "/c exit 0") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true }
            : new ProcessStartInfo("/bin/sh", "-c \"exit 0\"") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };

        var report = new LlamaServerMemoryReport();
        var process = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions { DrainStandardOutput = true, DrainStandardError = true });

        using var http = WorkerLoopbackHttp.Create(new Uri("http://127.0.0.1:1/"));
        await using var worker = new LlamaServerWorker(
            new ModelId { Name = "test" },
            new ModelLoadOptions(),
            process,
            http,
            http.BaseAddress!,
            report);

        // Before any buffer line arrives, empty DeviceMemoryBytes means absence of measurement.
        var unknown = await worker.CollectMetricsAsync();
        Assert.IsFalse(unknown.DeviceMemoryKnown);
        Assert.AreEqual(0, unknown.DeviceMemoryBytes.Count);

        // Once host buffers are observed (CPU-only load), empty DeviceMemoryBytes is measured zero.
        report.Observe("load_tensors:   CPU_Mapped model buffer size =   512.00 MiB");
        var measuredZero = await worker.CollectMetricsAsync();
        Assert.IsTrue(measuredZero.DeviceMemoryKnown);
        Assert.AreEqual(0, measuredZero.DeviceMemoryBytes.Count);
    }
}
