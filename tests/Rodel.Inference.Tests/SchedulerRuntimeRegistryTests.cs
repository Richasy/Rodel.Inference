// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// One scheduler over two backends. A model is routed to the runtime its format names, the resident
/// table spans both, and no backend can reuse or evict another's worker except when the plan proves
/// it frees the room.
/// </summary>
[TestClass]
public sealed class SchedulerRuntimeRegistryTests
{
    private const ulong Gib = SchedulerFixtures.Gib;

    private static readonly ModelArtifacts Gguf = new(@"C:\models\model.gguf");
    private static readonly ModelArtifacts Onnx = ModelArtifacts.OnnxGenAiDirectory(@"C:\models\onnx");

    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    private static (ScriptedRuntime Llama, ScriptedRuntime OnnxRt, ModelScheduler Scheduler) Build(
        ulong llamaFree = 24 * Gib,
        ulong onnxFree = 24 * Gib)
    {
        var llama = new ScriptedRuntime
        {
            Id = "llama.cpp",
            Hardware = SchedulerFixtures.Gpu(llamaFree, totalBytes: 24 * Gib),
        };
        llama.Register(Gguf.ModelPath, SchedulerFixtures.Model(2 * Gib));

        var onnx = new ScriptedRuntime
        {
            Id = "onnxruntime-genai",
            Hardware = SchedulerFixtures.Gpu(onnxFree, totalBytes: 24 * Gib),
        };
        onnx.Register(Onnx.ModelPath, SchedulerFixtures.Model(2 * Gib));

        var scheduler = new ModelScheduler(
            new Dictionary<ModelArtifactFormat, IInferenceRuntime>
            {
                [ModelArtifactFormat.Gguf] = llama,
                [ModelArtifactFormat.OnnxGenAiDirectory] = onnx,
            },
            new TestTimeProvider());

        return (llama, onnx, scheduler);
    }

    [TestMethod]
    public async Task RoutesEachModelToTheRuntimeItsFormatNames()
    {
        var (llama, onnx, scheduler) = Build();
        await using (scheduler.ConfigureAwait(false))
        {
            using var g = await scheduler.AcquireAsync(SchedulerFixtures.Id("g"), Gguf, new ModelLoadOptions());
            using var o = await scheduler.AcquireAsync(SchedulerFixtures.Id("o"), Onnx, new ModelLoadOptions());

            Assert.AreEqual(1, llama.Launched.Count, "the GGUF model went to the llama.cpp runtime.");
            Assert.AreEqual(1, onnx.Launched.Count, "the ONNX model went to the ONNX runtime.");
            Assert.AreEqual(2, scheduler.Residents.Count, "one resident table spans both backends.");

            var backends = scheduler.Residents.Select(r => r.Backend).OrderBy(b => b).ToArray();
            CollectionAssert.AreEqual(new[] { "llama.cpp", "onnxruntime-genai" }, backends);
        }
    }

    [TestMethod]
    public async Task DoesNotReuseAnotherBackendsWorkerForTheSameModelId()
    {
        var (llama, onnx, scheduler) = Build();
        await using (scheduler.ConfigureAwait(false))
        {
            var id = SchedulerFixtures.Id("shared");

            using var g = await scheduler.AcquireAsync(id, Gguf, new ModelLoadOptions());
            using var o = await scheduler.AcquireAsync(id, Onnx, new ModelLoadOptions());

            // Same identity and options, but different formats: the reuse key carries the runtime id,
            // so neither backend hands back the other's worker.
            Assert.AreNotSame(g.Worker, o.Worker);
            Assert.AreEqual(1, llama.Launched.Count);
            Assert.AreEqual(1, onnx.Launched.Count);
        }
    }

    [TestMethod]
    public async Task ReusesWithinTheSameBackend()
    {
        var (llama, _, scheduler) = Build();
        await using (scheduler.ConfigureAwait(false))
        {
            var id = SchedulerFixtures.Id("g");
            using var first = await scheduler.AcquireAsync(id, Gguf, new ModelLoadOptions());
            using var second = await scheduler.AcquireAsync(id, Gguf, new ModelLoadOptions());

            Assert.AreSame(first.Worker, second.Worker);
            Assert.AreEqual(1, llama.Launched.Count);
        }
    }

    [TestMethod]
    public async Task EvictsAKnownLlamaResidentToMakeRoomForAnOnnxModel()
    {
        // The llama worker holds 22 GiB on CUDA0 (measured). The ONNX runtime sees only 2 GiB free,
        // and the 2 GiB ONNX model would fit — but the interesting case is a large ONNX model that
        // needs the llama resident's room. Canonical CUDA0 is the same device for both backends.
        var (llama, onnx, scheduler) = Build(onnxFree: 2 * Gib);
        llama.Measure = (_, _) => new Dictionary<string, ulong> { ["CUDA0"] = 22 * Gib };
        onnx.Register(Onnx.ModelPath, SchedulerFixtures.Model(20 * Gib));

        await using (scheduler.ConfigureAwait(false))
        {
            var g = await scheduler.AcquireAsync(SchedulerFixtures.Id("g"), Gguf, new ModelLoadOptions());
            var evicted = (FakeWorker)g.Worker;
            g.Dispose();

            using var o = await scheduler.AcquireAsync(SchedulerFixtures.Id("o"), Onnx, new ModelLoadOptions());

            Assert.AreEqual(AdmissionOutcome.Evict, o.Plan.Outcome);
            await evicted.Disposed.WaitAsync(Patience);
            Assert.AreEqual(1, scheduler.Residents.Count);
            Assert.AreEqual("onnxruntime-genai", scheduler.Residents[0].Backend);
        }
    }

    [TestMethod]
    public async Task DoesNotEvictAnUnknownMemoryOnnxResident()
    {
        // The ONNX worker's footprint could not be measured (NVML unavailable). A llama load that
        // needs room must not tear it down on a guess — unloading it might free nothing. The load
        // proceeds as an honest attempt instead, and the unknown resident is left untouched.
        var (llama, onnx, scheduler) = Build(llamaFree: 2 * Gib);
        onnx.DeviceMemoryKnown = false;
        onnx.Measure = (_, _) => new Dictionary<string, ulong>();
        llama.Register(Gguf.ModelPath, SchedulerFixtures.Model(20 * Gib));

        await using (scheduler.ConfigureAwait(false))
        {
            using var o = await scheduler.AcquireAsync(SchedulerFixtures.Id("o"), Onnx, new ModelLoadOptions());
            var onnxWorker = (FakeWorker)o.Worker;

            using var g = await scheduler.AcquireAsync(SchedulerFixtures.Id("g"), Gguf, new ModelLoadOptions());

            // Loaded without evicting: the unknown-footprint resident is never an automatic victim.
            Assert.AreEqual(AdmissionOutcome.Load, g.Plan.Outcome);
            Assert.IsFalse(onnxWorker.Disposed.IsCompleted, "an unknown-footprint resident must not be evicted.");
            Assert.AreEqual(2, scheduler.Residents.Count);
        }
    }

    [TestMethod]
    public async Task UnloadRemovesEveryWorkerForAModelAcrossItsBackend()
    {
        var (llama, _, scheduler) = Build();
        await using (scheduler.ConfigureAwait(false))
        {
            var id = SchedulerFixtures.Id("g");
            var a = await scheduler.AcquireAsync(id, Gguf, new ModelLoadOptions { ContextLength = 4096 });
            var b = await scheduler.AcquireAsync(id, Gguf, new ModelLoadOptions { ContextLength = 8192 });
            a.Dispose();
            b.Dispose();

            var count = await scheduler.UnloadAsync(id);

            Assert.AreEqual(2, count);
            Assert.AreEqual(0, scheduler.Residents.Count);
        }
    }

    [TestMethod]
    public async Task RefusesAFormatWithNoRegisteredRuntime()
    {
        var onnx = new ScriptedRuntime { Id = "onnxruntime-genai" };
        onnx.Register(Onnx.ModelPath, SchedulerFixtures.Model(2 * Gib));
        await using var scheduler = new ModelScheduler(
            new Dictionary<ModelArtifactFormat, IInferenceRuntime>
            {
                [ModelArtifactFormat.OnnxGenAiDirectory] = onnx,
            });

        await Assert.ThrowsExactlyAsync<ModelLoadException>(async () =>
            await scheduler.AcquireAsync(SchedulerFixtures.Id("g"), Gguf, new ModelLoadOptions()));
    }
}
