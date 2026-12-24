// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// The ONNX Runtime GenAI runtime's candidate fallback, hardware probing and honest no-plan
/// behaviour, driven by a scripted launcher over pre-installed payload directories.
/// </summary>
/// <remarks>
/// No process, no CUDA, no download. Payload directories are pre-created so the real store's
/// <c>Find</c> returns them without touching the network, and a scripted launcher supplies the
/// serve and probe outcomes a real machine would.
/// </remarks>
[TestClass]
public sealed class OnnxGenAiRuntimeTests
{
    private static readonly ModelId Model = new() { Name = "phi", Digest = null };

    [TestMethod]
    public void Id_IsStableAndExplicit() =>
        Assert.AreEqual("onnxruntime-genai", NewRuntime(new FakeLauncher(), Root()).Id);

    [TestMethod]
    public async Task StartWorkerAsync_FallsThroughToTheNextTupleWhenOneWillNotLoad()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher
        {
            Serve = tuple => tuple.Variant == OnnxGenAiVariant.Cuda12
                ? Ready(new Dictionary<string, ulong> { ["CUDA0"] = 3_000_000_000 }, known: true)
                : Fail($"{tuple.Id} did not load"),
        };

        var runtime = NewRuntime(launcher, root);
        var worker = await runtime.StartWorkerAsync(Model, Model_(root, "cuda"), new ModelLoadOptions()).ConfigureAwait(false);

        await using (worker.ConfigureAwait(false))
        {
            // CUDA 13 was tried and rejected; CUDA 12 served. The behavioural fallback, not a driver
            // table, chose it.
            CollectionAssert.AreEqual(
                new[] { "win-x64-cuda13", "win-x64-cuda12" },
                launcher.ServeAttempts.Select(tuple => tuple.Id).ToArray());

            var metrics = await worker.CollectMetricsAsync().ConfigureAwait(false);
            Assert.IsTrue(metrics.DeviceMemoryKnown);
            Assert.AreEqual(3_000_000_000UL, metrics.DeviceMemoryBytes["CUDA0"]);
        }
    }

    [TestMethod]
    public async Task StartWorkerAsync_ThrowsWithEveryReasonWhenNoTupleServes()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher { Serve = tuple => Fail($"{tuple.Id} refused") };
        var runtime = NewRuntime(launcher, root);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await runtime.StartWorkerAsync(Model, Model_(root, "cuda"), new ModelLoadOptions())).ConfigureAwait(false);

        // A CUDA model is served by the CUDA tuples only. Both are named in the failure, and the CPU
        // tuple is never even tried — a GPU model never falls through to the CPU.
        StringAssert.Contains(failure.Message, "win-x64-cuda13", StringComparison.Ordinal);
        StringAssert.Contains(failure.Message, "win-x64-cuda12", StringComparison.Ordinal);
        Assert.IsFalse(failure.Message.Contains("win-x64-cpu", StringComparison.Ordinal),
            "a CUDA model must never fall through to the CPU tuple.");
        CollectionAssert.DoesNotContain(
            launcher.ServeAttempts.Select(t => t.Id).ToArray(),
            "win-x64-cpu");
    }

    [TestMethod]
    public async Task StartWorkerAsync_RefusesAnNpuModelBeforeAnyPayloadIsTried()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher { Serve = _ => Ready(new Dictionary<string, ulong>(), known: false) };
        var runtime = NewRuntime(launcher, root);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await runtime.StartWorkerAsync(Model, Model_(root, "VitisAI"), new ModelLoadOptions())).ConfigureAwait(false);

        StringAssert.Contains(failure.Message, "does not support", StringComparison.Ordinal);
        StringAssert.Contains(failure.Message, "AMD Ryzen AI NPU", StringComparison.Ordinal);
        Assert.AreEqual(0, launcher.ServeAttempts.Count, "an NPU model must be refused before any payload is tried.");
        Assert.AreEqual(0, launcher.ProbeAttempts.Count);
    }

    [TestMethod]
    public async Task StartWorkerAsync_CarriesAnUnknownFootprintFromTheWorker()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda12);

        // The worker loaded but NVML could not measure the allocation: known is false.
        var launcher = new FakeLauncher { Serve = _ => Ready(new Dictionary<string, ulong>(), known: false) };
        var runtime = NewRuntime(launcher, root, () => [new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12)]);

        var worker = await runtime.StartWorkerAsync(Model, Model_(root, "cuda"), new ModelLoadOptions()).ConfigureAwait(false);
        await using (worker.ConfigureAwait(false))
        {
            Assert.IsFalse((await worker.CollectMetricsAsync().ConfigureAwait(false)).DeviceMemoryKnown);
        }
    }

    [TestMethod]
    public async Task StartWorkerAsync_RejectsACandidateWhoseRuntimeIsTooOldForTheModelIr()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12);

        // The model declares IR 13 (the decoder fixture's first bytes). CUDA 13's runtime here accepts
        // only IR 11 and is rejected before any serve; CUDA 12's accepts 13 and serves.
        var launcher = new FakeLauncher
        {
            Probe = tuple => tuple.Variant == OnnxGenAiVariant.Cuda13
                ? new OnnxGenAiProbeOutcome(true, null, null, null, MaxIrVersion: 11)
                : new OnnxGenAiProbeOutcome(true, null, null, null, MaxIrVersion: 13),
            Serve = _ => Ready(new Dictionary<string, ulong>(), known: false),
        };

        var runtime = NewRuntime(
            launcher,
            root,
            () =>
            [
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13),
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            ]);

        var worker = await runtime.StartWorkerAsync(Model, Model_(root, "cuda"), new ModelLoadOptions()).ConfigureAwait(false);
        await using (worker.ConfigureAwait(false))
        {
            // Both candidates were probed; only the one whose ceiling admits IR 13 was served.
            CollectionAssert.AreEqual(
                new[] { "win-x64-cuda13", "win-x64-cuda12" },
                launcher.ProbeAttempts.Select(tuple => tuple.Id).ToArray());
            CollectionAssert.AreEqual(
                new[] { "win-x64-cuda12" },
                launcher.ServeAttempts.Select(tuple => tuple.Id).ToArray());
        }
    }

    [TestMethod]
    public async Task StartWorkerAsync_ThrowsWithTheIrReasonWhenEveryRuntimeIsTooOld()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher
        {
            Probe = _ => new OnnxGenAiProbeOutcome(true, null, null, null, MaxIrVersion: 11),
        };
        var runtime = NewRuntime(launcher, root, () => [new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu)]);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await runtime.StartWorkerAsync(Model, Model_(root), new ModelLoadOptions())).ConfigureAwait(false);

        // The exact reason is preserved: the model's IR against the runtime's ceiling.
        StringAssert.Contains(failure.Message, "ONNX IR 13", StringComparison.Ordinal);
        StringAssert.Contains(failure.Message, "IR 11", StringComparison.Ordinal);
        Assert.AreEqual(0, launcher.ServeAttempts.Count, "a candidate rejected on IR must never be served.");
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_ReportsADeviceBudgetWhenNvmlAnswered()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda12);

        var launcher = new FakeLauncher
        {
            Probe = _ => new OnnxGenAiProbeOutcome(true, DeviceTotalBytes: 24_000_000_000, DeviceFreeBytes: 20_000_000_000, null),
        };

        var runtime = NewRuntime(launcher, root, () => [new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12)]);
        var profile = await runtime.ProbeHardwareAsync().ConfigureAwait(false);

        Assert.IsNotNull(profile);
        Assert.AreEqual("win-x64-cuda12", profile.BackendId);
        Assert.AreEqual(1, profile.Devices.Count);
        Assert.AreEqual("CUDA0", profile.Devices[0].Id);
        Assert.AreEqual(20_000_000_000UL, profile.Devices[0].FreeMemoryBytes);
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_ReturnsNoDeviceBudgetWhenNvmlFailed()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda12);

        // The provider loaded but NVML could not read memory. No budget is invented; the profile
        // has no device, which is what makes the scheduler's honest no-plan path launch.
        var launcher = new FakeLauncher
        {
            Probe = _ => new OnnxGenAiProbeOutcome(true, DeviceTotalBytes: null, DeviceFreeBytes: null, null),
        };

        var runtime = NewRuntime(launcher, root, () => [new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12)]);
        var profile = await runtime.ProbeHardwareAsync().ConfigureAwait(false);

        Assert.IsNotNull(profile);
        Assert.AreEqual(0, profile.Devices.Count);
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_FallsThroughAnUnusableCandidate()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12);

        var launcher = new FakeLauncher
        {
            Probe = tuple => tuple.Variant == OnnxGenAiVariant.Cuda13
                ? new OnnxGenAiProbeOutcome(false, null, null, "cublas64_13.dll missing")
                : new OnnxGenAiProbeOutcome(true, 24_000_000_000, 20_000_000_000, null),
        };

        var runtime = NewRuntime(launcher, root);
        var profile = await runtime.ProbeHardwareAsync().ConfigureAwait(false);

        Assert.IsNotNull(profile);
        Assert.AreEqual("win-x64-cuda12", profile.BackendId);
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_ReturnsNullWhenNothingIsInstalled()
    {
        // Probing reflects what is installed and usable - it does not download. Nothing on disk is
        // no probe result, not a fabricated one.
        var runtime = NewRuntime(new FakeLauncher(), Root());
        Assert.IsNull(await runtime.ProbeHardwareAsync().ConfigureAwait(false));
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_UsesOnlyTheProviderFamilyTheModelRequires()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda12, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher
        {
            Probe = _ => new OnnxGenAiProbeOutcome(true, null, null, null, MaxIrVersion: 13),
        };
        var runtime = NewRuntime(
            launcher,
            root,
            () =>
            [
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu),
            ]);

        var profile = await runtime
            .ProbeModelHardwareAsync(Model_(root), CancellationToken.None)
            .ConfigureAwait(false);

        Assert.IsNotNull(profile);
        Assert.AreEqual("win-x64-cpu", profile.BackendId);
        Assert.AreEqual(0, profile.Devices.Count);
        CollectionAssert.AreEqual(
            new[] { "win-x64-cpu" },
            launcher.ProbeAttempts.Select(tuple => tuple.Id).ToArray());
    }

    [TestMethod]
    public async Task ProbeHardwareAsync_RefusesAnUnsupportedProviderBeforeProbing()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda12, OnnxGenAiVariant.Cpu);

        var launcher = new FakeLauncher();
        var runtime = NewRuntime(launcher, root);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await runtime
                .ProbeModelHardwareAsync(Model_(root, "QNN"), CancellationToken.None)
                .ConfigureAwait(false))
            .ConfigureAwait(false);

        StringAssert.Contains(failure.Message, "QNN", StringComparison.OrdinalIgnoreCase);
        Assert.AreEqual(0, launcher.ProbeAttempts.Count);
    }

    [TestMethod]
    public async Task InspectModelAsync_RefusesArtifactsThatAreNotAnOnnxDirectory()
    {
        var runtime = NewRuntime(new FakeLauncher(), Root());
        var gguf = new ModelArtifacts(@"C:\models\model.gguf");

        await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await runtime.InspectModelAsync(gguf)).ConfigureAwait(false);
    }

    [TestMethod]
    public void DescribeUnsupportedLoadOptions_RejectsEveryIgnoredLoadKnob()
    {
        Assert.IsNull(OnnxGenAiRuntime.DescribeUnsupportedLoadOptions(new ModelLoadOptions()));

        ModelLoadOptions[] unsupported =
        [
            new() { Purpose = WorkerPurpose.Embed },
            new() { ContextLength = 2048 },
            new() { GpuLayers = 0 },
            new() { BatchSize = 128 },
            new() { ParallelSequences = 2 },
            new() { KvCacheType = KvCacheType.Q8_0 },
            new() { DeviceIds = ["CUDA0"] },
        ];

        foreach (var options in unsupported)
        {
            Assert.IsNotNull(
                OnnxGenAiRuntime.DescribeUnsupportedLoadOptions(options),
                $"The ONNX worker would silently ignore {options}.");
        }
    }

    [TestMethod]
    public async Task Admission_DeduplicatesDescriptorReadsAndEpProbesWithinOneAdmission()
    {
        var root = Root();
        Install(root, OnnxGenAiVariant.Cuda13, OnnxGenAiVariant.Cuda12);
        var artifacts = Model_(root, "cuda");

        var inspectCalls = 0;
        var time = new ManualTimeProvider(new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero));
        var launcher = new FakeLauncher
        {
            Probe = tuple => tuple.Variant == OnnxGenAiVariant.Cuda13
                ? new OnnxGenAiProbeOutcome(false, null, null, "cuda13 unavailable")
                : new OnnxGenAiProbeOutcome(true, 24_000_000_000, 20_000_000_000, null, MaxIrVersion: 13),
            Serve = _ => Ready(new Dictionary<string, ulong> { ["CUDA0"] = 4_000_000_000 }, known: true),
        };

        var runtime = NewRuntime(
            launcher,
            root,
            candidates: () =>
            [
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13),
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            ],
            inspectModel: path =>
            {
                inspectCalls++;
                return OnnxGenAiModelInspector.Read(path);
            },
            timeProvider: time);

        // One admission sequence matching ModelScheduler: ProbeModelHardware -> InspectModel -> StartWorker.
        var hardware = await runtime.ProbeModelHardwareAsync(artifacts).ConfigureAwait(false);
        var info = await runtime.InspectModelAsync(artifacts).ConfigureAwait(false);
        await using var worker = await runtime.StartWorkerAsync(Model, artifacts, new ModelLoadOptions()).ConfigureAwait(false);

        Assert.IsNotNull(hardware);
        Assert.AreEqual("phi3", info.Architecture);
        Assert.AreEqual(1, inspectCalls, "model descriptor must be read once across the admission.");
        CollectionAssert.AreEqual(
            new[] { "win-x64-cuda13", "win-x64-cuda12" },
            launcher.ProbeAttempts.Select(t => t.Id).ToArray(),
            "EP probes must not be duplicated between ProbeModelHardwareAsync and StartWorkerAsync.");

        // A subsequent admission after a worker launched must re-probe fresh device memory, and
        // advancing past the TTL must re-read the descriptor.
        time.Advance(TimeSpan.FromSeconds(15));
        _ = await runtime.ProbeModelHardwareAsync(artifacts).ConfigureAwait(false);
        Assert.AreEqual(2, inspectCalls);
        Assert.AreEqual(4, launcher.ProbeAttempts.Count);
    }

    // ---- helpers -----------------------------------------------------------------------------

    private static OnnxGenAiWorkerHandshake Ready(IReadOnlyDictionary<string, ulong> memory, bool known) =>
        new(new NoopChannel(), memory, known, Failure: null);

    private static OnnxGenAiWorkerHandshake Fail(string message) =>
        new(null, new Dictionary<string, ulong>(), false, new InferenceError(InferenceErrorKind.ModelLoadFailed, message));

    private static OnnxGenAiRuntime NewRuntime(
        FakeLauncher launcher,
        string root,
        Func<IReadOnlyList<OnnxGenAiPayloadTuple>>? candidates = null,
        Func<string, OnnxGenAiModelDescriptor>? inspectModel = null,
        TimeProvider? timeProvider = null) =>
        new(
            new OnnxGenAiPayloadStore(Http(), root),
            new OnnxGenAiRuntimeOptions(),
            logger: null,
            launcher,
            candidates
                ?? (() =>
                [
                    new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13),
                    new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
                    new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu),
                ]),
            inspectModel,
            timeProvider);

    private static ModelArtifacts Model_(string root, string? provider = null)
    {
        // A minimal ONNX GenAI model directory so InspectModel/StartWorker have a real path. When a
        // provider is given it is declared under session_options.provider_options, exactly as a
        // vendor-compiled model does, so the runtime's provider-family restriction can be exercised.
        var directory = Path.Combine(root, "model");
        Directory.CreateDirectory(directory);

        var session = provider is null
            ? string.Empty
            : $",\"session_options\":{{\"provider_options\":[{{\"{provider}\":{{}}}}]}}";

        File.WriteAllText(
            Path.Combine(directory, "genai_config.json"),
            "{\"model\":{\"context_length\":4096,\"type\":\"phi3\",\"decoder\":{\"filename\":\"model.onnx\","
            + "\"head_size\":96,\"hidden_size\":3072,\"num_hidden_layers\":32,\"num_key_value_heads\":32"
            + session + "}}}");
        File.WriteAllBytes(Path.Combine(directory, "model.onnx"), [0x08, 0x0d, 0, 0]);
        return ModelArtifacts.OnnxGenAiDirectory(directory);
    }

    private static void Install(string root, params OnnxGenAiVariant[] variants)
    {
        var store = new OnnxGenAiPayloadStore(Http(), root);
        foreach (var variant in variants)
        {
            var tuple = new OnnxGenAiPayloadTuple(variant);
            var lib = Path.Combine(store.GetInstallDirectory(tuple), "lib");
            Directory.CreateDirectory(lib);

            // Every library the tuple requires, so the real store's completeness check reports it
            // installed without touching the network.
            foreach (var library in OnnxGenAiPayloadStore.RequiredLibraries(tuple))
            {
                File.WriteAllText(Path.Combine(lib, library), "x");
            }
        }
    }

    private static string Root()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnxgenai-runtime-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        return root;
    }

    private static HttpClient Http()
    {
        var http = new HttpClient();
        http.DefaultRequestHeaders.UserAgent.ParseAdd("rin-test");
        return http;
    }

    private sealed class FakeLauncher : IOnnxGenAiWorkerLauncher
    {
        public List<OnnxGenAiPayloadTuple> ServeAttempts { get; } = [];

        public List<OnnxGenAiPayloadTuple> ProbeAttempts { get; } = [];

        public Func<OnnxGenAiPayloadTuple, OnnxGenAiWorkerHandshake>? Serve { get; set; }

        public Func<OnnxGenAiPayloadTuple, OnnxGenAiProbeOutcome>? Probe { get; set; }

        public ValueTask<OnnxGenAiWorkerHandshake> ServeAsync(
            OnnxGenAiPayload payload,
            string modelDirectory,
            ModelLoadOptions options,
            CancellationToken cancellationToken)
        {
            ServeAttempts.Add(payload.Tuple);
            return ValueTask.FromResult(Serve?.Invoke(payload.Tuple)
                ?? new OnnxGenAiWorkerHandshake(null, new Dictionary<string, ulong>(), false,
                    new InferenceError(InferenceErrorKind.ModelLoadFailed, "no script")));
        }

        public ValueTask<OnnxGenAiProbeOutcome> ProbeAsync(OnnxGenAiPayload payload, CancellationToken cancellationToken)
        {
            ProbeAttempts.Add(payload.Tuple);
            return ValueTask.FromResult(Probe?.Invoke(payload.Tuple)
                // A usable candidate with no measured IR ceiling by default, so a serve-focused test
                // reaches the serve step without the IR gate refusing it.
                ?? new OnnxGenAiProbeOutcome(true, null, null, null));
        }
    }

    private sealed class NoopChannel : IOnnxGenAiWorkerChannel
    {
        public bool HasExited => false;

        public ulong ResidentBytes => 0;

        public ValueTask SendAsync(string line, CancellationToken cancellationToken) => ValueTask.CompletedTask;

        public ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken) => ValueTask.FromResult<string?>(null);

        public Task TerminateAndWaitAsync() => Task.CompletedTask;

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class ManualTimeProvider(DateTimeOffset start) : TimeProvider
    {
        private DateTimeOffset _now = start;

        public void Advance(TimeSpan delta) => _now += delta;

        public override DateTimeOffset GetUtcNow() => _now;
    }
}
