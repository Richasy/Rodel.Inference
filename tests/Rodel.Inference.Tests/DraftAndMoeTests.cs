// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class DraftAndMoeTests
{
    [TestMethod]
    [DataRow(SpeculativeMode.DraftSimple, "draft-simple")]
    [DataRow(SpeculativeMode.DraftEagle3, "draft-eagle3")]
    [DataRow(SpeculativeMode.DraftDflash, "draft-dflash")]
    [DataRow(SpeculativeMode.DraftDflash2, "draft-dflash2")]
    [DataRow(SpeculativeMode.DraftDspark, "draft-dspark")]
    [DataRow(SpeculativeMode.DraftLilicorr, "draft-lilicorr")]
    [DataRow(SpeculativeMode.DraftMtp, "draft-mtp")]
    public void DraftAlgorithms_ReceiveResolvedPathsAndTheirOwnPlacement(SpeculativeMode mode, string algorithm)
    {
        var options = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions
            {
                Mode = mode,
                DraftModel = new ModelId { Name = "hf:org/repo:head", Digest = Digest('a') },
                DraftGpuLayers = 7,
                DraftMinProbability = 0,
            }
        };
        var args = string.Join(' ', LlamaServerArguments.BuildCore("target.gguf", 1234, "key", options, null, "draft.gguf"));
        StringAssert.Contains(args, "--spec-type " + algorithm);
        StringAssert.Contains(args, "--spec-draft-n-max 3");
        StringAssert.Contains(args, "--spec-draft-model draft.gguf");
        StringAssert.Contains(args, "--spec-draft-ngl 7");
        StringAssert.Contains(args, "--spec-draft-p-min 0");
        Assert.IsFalse(SchedulerPolicy.CanReuse(options, options with { Speculation = options.Speculation with { DraftModel = options.Speculation.DraftModel! with { Digest = Digest('b') } } }, out _));
        new SpeculationOptions { Mode = SpeculativeMode.DraftMtp }.Validate();
        Assert.ThrowsExactly<ArgumentException>(() => new SpeculationOptions { Mode = SpeculativeMode.DraftMtp, DraftGpuLayers = 1 }.Validate());
    }

    [TestMethod]
    public void Profiles_ValidateDraftRelationsAndExpertPlacement()
    {
        const string valid = "---\nmodel: hf:org/target:Q4_0\nspeculation: draft-dspark\ndraftModel: hf:org/repo:dspark-Q8_0\ndraftGpuLayers: 2\ndraftMinProbability: 0\nmoeCacheMiB: 512\nmoeCpuLayers: all\nmoeCpuShare: 0.5\n---\n";
        Assert.IsTrue(ProfileDocument.TryParse("fast", valid, out var profile, out var error), error?.Message);
        Assert.AreEqual(SpeculativeMode.DraftDspark, profile.Load.Speculation!.Mode);
        Assert.AreEqual(512, profile.Load.MoeExpertCache!.CacheMiB);
        Assert.IsNull(profile.Load.MoeExpertCache.CpuExpertLayers);
        Assert.IsFalse(ProfileDocument.TryParse("bad", valid.Replace("draft-dspark", "ngram-simple", StringComparison.Ordinal), out _, out _));
        Assert.IsFalse(ProfileDocument.TryParse("bad", valid.Replace("moeCpuShare: 0.5", "moeCpuShare: 1.1", StringComparison.Ordinal), out _, out _));
        Assert.IsFalse(ProfileDocument.TryParse("bad", valid.Replace("draftModel: hf:org/repo:dspark-Q8_0\n", string.Empty, StringComparison.Ordinal), out _, out _));
    }

    [TestMethod]
    public void PublicArgumentBuilder_RefusesAnUnresolvedDraft()
    {
        var options = new ModelLoadOptions
        {
            Speculation = new SpeculationOptions
            {
                Mode = SpeculativeMode.DraftSimple,
                DraftModel = new ModelId { Name = "hf:org/draft:Q4_0" },
            }
        };
        Assert.ThrowsExactly<ArgumentException>(() => LlamaServerArguments.Build("target.gguf", 1234, "key", options));
    }

    [TestMethod]
    public void UnknownPlacement_DoesNotCompareHostWeightsToGpuCapacity()
    {
        var estimate = LlamaCppMemoryEstimator.Estimate(FitFixtures.Model() with { ExpertCount = 8 },
            new ModelLoadOptions { MoeExpertCache = new MoeExpertCacheOptions { CacheMiB = 1024 } }, FitFixtures.Gpu(24 * FitFixtures.Gib));
        using var writer = new StringWriter();
        MemoryView.Write(new ConsoleReporter(writer, interactive: false), estimate, 1, "GPU capacity");
        var text = writer.ToString();
        StringAssert.Contains(text, "total lower bound");
        StringAssert.Contains(text, "CPU/GPU distribution is unknown");
        Assert.IsFalse(text.Contains("GPU capacity", StringComparison.Ordinal));
        Assert.IsFalse(text.Contains("of 1", StringComparison.Ordinal));
    }

    [TestMethod]
    public async Task LocalDraftIdentity_TracksEveryShardWithoutStoreWrites()
    {
        var root = TempRoot();
        try
        {
            var firstPath = Path.Combine(root, "head-Q8_0-00001-of-00002.gguf");
            var secondPath = Path.Combine(root, "head-Q8_0-00002-of-00002.gguf");
            await File.WriteAllBytesAsync(firstPath, [1, 2], TestContext.CancellationToken);
            await File.WriteAllBytesAsync(secondPath, [3, 4], TestContext.CancellationToken);
            var store = new ModelStore(Path.Combine(root, "unused-store"));
            var options = new ModelLoadOptions { Speculation = new SpeculationOptions { Mode = SpeculativeMode.DraftEagle3 } };
            var artifacts = new ModelArtifacts("target.gguf") { Draft = new ModelArtifacts(firstPath) };
            var first = await DraftModelResolver.ResolveAsync(store, artifacts, options, TestContext.CancellationToken);
            await File.WriteAllBytesAsync(secondPath, [5, 6], TestContext.CancellationToken);
            var second = await DraftModelResolver.ResolveAsync(store, artifacts, options, TestContext.CancellationToken);
            Assert.AreNotEqual(first.Options.Speculation!.DraftModel!.Digest, second.Options.Speculation!.DraftModel!.Digest);
            Assert.IsFalse(Directory.Exists(store.Layout.RootPath));
            CollectionAssert.AreEqual(new byte[] { 1, 2 }, await File.ReadAllBytesAsync(firstPath, TestContext.CancellationToken));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [TestMethod]
    public async Task DraftAcquisition_RefusesCacheIdentityChangesAndBadInputOffline()
    {
        var root = TempRoot();
        try
        {
            using var context = await CommandContext.CreateAsync(modelsOverride: Path.Combine(root, "models"),
                runtimesOverride: Path.Combine(root, "runtimes"), cancellationToken: TestContext.CancellationToken);
            var reference = ModelReference.Parse("hf:org/repo:head");
            var manifest = Manifest("head", [Layer("head-Q8_0.gguf", 'a')]);
            WriteBlobs(context.Store, manifest);
            await context.Store.WriteAsync(reference, manifest, TestContext.CancellationToken);
            using var writer = new StringWriter();
            var reporter = new ConsoleReporter(writer, interactive: false);
            Assert.IsNull(await ModelAcquisition.AcquireAsync(context, reporter, reference, "pull", false, TestContext.CancellationToken, "other-head.gguf"));
            StringAssert.Contains(writer.ToString(), "different file");
            Assert.IsNull(await ModelAcquisition.AcquireAsync(context, reporter, reference, "run", false, TestContext.CancellationToken));
            Assert.IsNull(await ModelAcquisition.AcquireAsync(context, reporter, reference, "pull", false, TestContext.CancellationToken, "../head.gguf"));
            var hit = await ModelAcquisition.AcquireAsync(context, reporter, reference, "pull", false, TestContext.CancellationToken, "head-Q8_0.gguf"); // gitleaks:allow -- synthetic GGUF filename
            Assert.IsTrue(hit!.WasAlreadyStored);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [TestMethod]
    public async Task ExactDraftResolution_IncludesAuxiliaryShardsAndRefusesIncompleteSets()
    {
        var first = new ModelFile("heads/eagle3-Q8_0-00001-of-00002.gguf", 16, new string('a', 64));
        var second = new ModelFile("heads/eagle3-Q8_0-00002-of-00002.gguf", 16, new string('b', 64));
        var artifact = new ModelArtifact(ModelSourceId.HuggingFace, "org/draft", "revision", null,
            ModelRelation.None, "apache-2.0", 0, [second, first]);
        Assert.IsFalse(artifact.ModelFiles.Any(), "Auxiliary heads must stay outside ordinary model discovery.");
        var resolver = new ModelResolver([new DraftSource(artifact)]);
        var reference = ModelReference.Parse("hf:org/draft:eagle3-head");
        var result = await resolver.ResolveDraftAsync(reference, first.Path, TestContext.CancellationToken);
        CollectionAssert.AreEqual(new[] { first, second }, result!.Shards.ToArray());
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () => await resolver.ResolveDraftAsync(reference, second.Path, TestContext.CancellationToken));
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () => await resolver.ResolveDraftAsync(reference, "../head.gguf", TestContext.CancellationToken));
        var incomplete = new ModelResolver([new DraftSource(artifact with { Files = [first] })]);
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () => await incomplete.ResolveDraftAsync(reference, first.Path, TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task RealExpertCacheLog_UsesActualAllocationInsteadOfRequestedCapacity()
    {
        var report = new LlamaServerMemoryReport { ExpectMoeCache = true };
        foreach (var line in await File.ReadAllLinesAsync(Path.Combine(AppContext.BaseDirectory, "Fixtures", "LlamaV1", "moe-F16.txt"), TestContext.CancellationToken))
            report.Observe(line);
        await report.VerifyMoeCacheAsync(TestContext.CancellationToken);
        // The requested 1 MiB capacity produced 0.08 MiB of cache in this tiny allocation fixture.
        Assert.AreEqual(26707230UL, report.DeviceMemoryBytes()["CUDA0"]);
    }

    [TestMethod]
    public void ExpertCache_IsABudgetAndUnknownPlacementNeverClaimsFit()
    {
        var target = FitFixtures.Model() with { ExpertCount = 8, DraftWeightsBytes = 123, DraftInfo = FitFixtures.Model(fileSizeBytes: 123) };
        var options = new ModelLoadOptions { ContextLength = 4096, MoeExpertCache = new MoeExpertCacheOptions { CacheMiB = 8192, CpuShare = 0.5f } };
        var estimate = LlamaCppMemoryEstimator.Estimate(target, options, FitFixtures.CpuOnly());
        Assert.IsFalse(estimate.IsComplete);
        Assert.IsFalse(estimate.IsPlacementKnown);
        Assert.IsFalse(estimate.FitsFullyOnDevices);
        var largerBudget = LlamaCppMemoryEstimator.Estimate(target, options with { MoeExpertCache = options.MoeExpertCache with { CacheMiB = 16384 } }, FitFixtures.CpuOnly());
        Assert.AreEqual(estimate.TotalBytes, largerBudget.TotalBytes, "A requested capacity must not become an allocated lower bound.");
        var args = string.Join(' ', LlamaServerArguments.Build("target.gguf", 1234, "key", options));
        StringAssert.Contains(args, "--cpu-moe --moe-cache-mib 8192 --moe-cache-cpu-share 0.5");
        Assert.IsFalse(SchedulerPolicy.CanReuse(options, options with { MoeExpertCache = options.MoeExpertCache with { CpuShare = 0 } }, out _));
        var invalid = Assert.ThrowsExactly<ModelLoadException>(() => SchedulerPolicy.Decide(new EstimatingRuntime(FitFixtures.CpuOnly()),
            new SchedulerSnapshot(FitFixtures.CpuOnly(), []), new ModelId { Name = "dense" }, FitFixtures.Model(), options));
        Assert.AreEqual(InferenceErrorKind.InvalidRequest, invalid.Error.Kind);
    }

    [TestMethod]
    public void SimpleDraft_KvUsesTargetContextAndDoesNotSpendDeviceBudgetTwice()
    {
        var draft = FitFixtures.Model(fileSizeBytes: 123, trainedContext: 32768);
        var model = FitFixtures.Model() with { DraftWeightsBytes = 123, DraftInfo = draft };
        var options = new ModelLoadOptions
        {
            ContextLength = 4096,
            KvCacheType = KvCacheType.F8_E4M3,
            Speculation = new SpeculationOptions { Mode = SpeculativeMode.DraftSimple, DraftModel = new ModelId { Name = "hf:org/draft:Q4_0" } }
        };
        var estimate = LlamaCppMemoryEstimator.Estimate(model, options, FitFixtures.Gpu(64 * FitFixtures.Gib));
        Assert.AreEqual(model.FileSizeBytes + 123, estimate.WeightsBytes);
        var expectedKv = LlamaCppMemoryEstimator.KvCacheBytes(model, options, 4096)
            + LlamaCppMemoryEstimator.KvCacheBytes(draft, options with { KvCacheType = KvCacheType.F16 }, 4096);
        Assert.AreEqual(expectedKv, estimate.KvCacheBytes);
        Assert.IsFalse(estimate.IsPlacementKnown);
    }

    [TestMethod]
    [DataRow("F16", 1199508026UL)]
    [DataRow("F8_E4M3", 1084164666UL)]
    public void RealPairLogs_KeepBothContextsAndModelAllocations(string precision, ulong expected)
    {
        var report = new LlamaServerMemoryReport();
        foreach (var line in File.ReadLines(Path.Combine(AppContext.BaseDirectory, "Fixtures", "LlamaV1", "draft-" + precision + ".txt"))) report.Observe(line);
        Assert.AreEqual(expected, report.DeviceMemoryBytes()["CUDA0"]);
        Assert.AreEqual(29, report.OffloadedLayers);
    }

    [TestMethod]
    public async Task CombinedLog_PreservesSwaFitDraftAndActualExpertCache()
    {
        var report = new LlamaServerMemoryReport { ExpectMoeCache = true };
        const string log = """
            load_tensors: CUDA0 model buffer size = 101.00 MiB
            impl: CUDA0 MoE cache size = 128.00 MiB
            llama_context: constructing llama_context
            load_tensors: CUDA0 model buffer size = 100.00 MiB
            llama_kv_cache_iswa: creating non-SWA KV cache, size = 2048 cells
            llama_kv_cache: CUDA0 KV buffer size = 128.00 MiB
            llama_kv_cache_iswa: creating SWA KV cache, size = 4096 cells
            llama_kv_cache: CUDA0 KV buffer size = 256.00 MiB
            impl: CUDA0 MoE cache size = 32.00 MiB
            sched_reserve: CUDA0 compute buffer size = 10.00 MiB
            load_tensors: offloaded 29/29 layers to GPU
            llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4090) (0000:01:00.0) - 17000 MiB free
            common_speculative_init_result: loading draft model '/models/draft.gguf'
            load_tensors: loading model tensors, this can take a while
            load_tensors: CUDA0 model buffer size = 20.00 MiB
            llama_context: constructing llama_context
            llama_kv_cache: CUDA0 KV buffer size = 64.00 MiB
            sched_reserve: CUDA0 compute buffer size = 3.00 MiB
            load_tensors: offloaded 2/2 layers to GPU
            llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4090) (0000:01:00.0) - 16000 MiB free
            srv server_on_li: listening on http://127.0.0.1:1234
            """;
        foreach (var line in log.Split('\n')) report.Observe(line);
        await report.VerifyMoeCacheAsync(TestContext.CancellationToken);
        Assert.AreEqual(613UL * 1024 * 1024, report.DeviceMemoryBytes()["CUDA0"]);
        Assert.AreEqual(29, report.OffloadedLayers);
        Assert.AreEqual(17000UL * 1024 * 1024, report.FreeAtLoadBytes()["CUDA0"]);
        var disabled = new LlamaServerMemoryReport { ExpectMoeCache = true };
        disabled.Observe("impl: CUDA0 MoE cache size = 128.00 MiB");
        disabled.Observe("llama_context: constructing llama_context");
        disabled.Observe("srv server_on_li: listening on http://127.0.0.1:1234");
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(() => disabled.VerifyMoeCacheAsync(TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task AutoFitMoeCache_EmitsFitFlagAndAcceptsZeroCpuExpertsWhenModelFits()
    {
        var auto = new ModelLoadOptions { MoeExpertCache = new MoeExpertCacheOptions { AutoFit = true } };
        var args = string.Join(' ', LlamaServerArguments.Build("target.gguf", 1234, "key", auto));
        StringAssert.Contains(args, "--moe-cache-fit");
        Assert.IsFalse(args.Contains("--cpu-moe", StringComparison.Ordinal));
        Assert.IsFalse(args.Contains("--moe-cache-mib", StringComparison.Ordinal));

        var overridden = new ModelLoadOptions
        {
            MoeExpertCache = new MoeExpertCacheOptions { AutoFit = true, CacheMiB = 2048, CpuExpertLayers = 8, CpuShare = 0.25f },
        };
        var overrideArgs = string.Join(' ', LlamaServerArguments.Build("target.gguf", 1234, "key", overridden));
        StringAssert.Contains(overrideArgs, "--moe-cache-fit --n-cpu-moe 8 --moe-cache-mib 2048 --moe-cache-cpu-share 0.25");

        var fitsReport = new LlamaServerMemoryReport { ExpectMoeCache = true, AllowZeroMoeCacheWhenFits = true };
        fitsReport.Observe("common_moe_cache_fit: the model fits in the device memory (19000 of 22000 MiB free), no experts are kept in the CPU");
        fitsReport.Observe("srv server_on_li: listening on http://127.0.0.1:1234");
        await fitsReport.VerifyMoeCacheAsync(TestContext.CancellationToken);

        var failedFit = new LlamaServerMemoryReport { ExpectMoeCache = true, AllowZeroMoeCacheWhenFits = true };
        failedFit.Observe("common_moe_cache_fit: the model does not fit in the device memory without its experts either, nothing is changed");
        failedFit.Observe("srv server_on_li: listening on http://127.0.0.1:1234");
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(() => failedFit.VerifyMoeCacheAsync(TestContext.CancellationToken));
    }

    [TestMethod]
    public void ProjectorAndReasoningProfileControls_FlowThroughParserArgsReuseAndNonLlamaRefusal()
    {
        const string doc = "---\nmodel: hf:org/qwen4:IQ4_XS\nmoeCacheMiB: auto\nmoeCpuLayers: all\nprojector: cpu\nreasoningEffort: xhigh\nreasoningBudget: 2048\n---\n";
        Assert.IsTrue(ProfileDocument.TryParse("qwen4", doc, out var profile, out var error), error?.Message);
        Assert.IsTrue(profile.Load.MoeExpertCache!.AutoFit);
        Assert.IsTrue(profile.Load.MoeExpertCache.AllCpuExpertLayers);
        Assert.IsNull(profile.Load.MoeExpertCache.CacheMiB);
        Assert.AreEqual(ProjectorMode.Host, profile.Load.ProjectorMode);
        Assert.AreEqual("xhigh", profile.Sampling!.ReasoningEffort);
        Assert.AreEqual(2048, profile.Sampling.ReasoningBudgetTokens);

        var mergedDefault = ProfileApplication.Merge(profile.Sampling, new SamplingOptions { Temperature = 0.3f });
        Assert.AreEqual("xhigh", mergedDefault!.ReasoningEffort);
        Assert.AreEqual(2048, mergedDefault.ReasoningBudgetTokens);
        var mergedOverride = ProfileApplication.Merge(profile.Sampling, new SamplingOptions { ReasoningEffort = "low", ReasoningBudgetTokens = 0 });
        Assert.AreEqual("low", mergedOverride!.ReasoningEffort);
        Assert.AreEqual(0, mergedOverride.ReasoningBudgetTokens);

        var hostArgs = string.Join(' ', LlamaServerArguments.Build("m.gguf", 1234, "key", profile.Load, "mmproj.gguf"));
        StringAssert.Contains(hostArgs, "--mmproj mmproj.gguf --no-mmproj-offload");
        StringAssert.Contains(hostArgs, "--moe-cache-fit --cpu-moe");

        var disabledLoad = profile.Load with { ProjectorMode = ProjectorMode.Disabled };
        var disabledArgs = string.Join(' ', LlamaServerArguments.Build("m.gguf", 1234, "key", disabledLoad, "mmproj.gguf"));
        Assert.IsFalse(disabledArgs.Contains("--mmproj", StringComparison.Ordinal));
        Assert.IsFalse(SchedulerPolicy.CanReuse(profile.Load, disabledLoad, out _));

        // Verify ONNX and AudioCpp surface unsupported load options through SchedulerPolicy.Decide as InvalidRequest.
        var onnxRoot = TempRoot();
        try
        {
            using var http = new HttpClient();
            var onnxRuntime = new Rodel.Inference.Runtime.Onnx.OnnxGenAiRuntime(
                new Rodel.Inference.Runtime.Onnx.OnnxGenAiPayloadStore(http, onnxRoot),
                new Rodel.Inference.Runtime.Onnx.OnnxGenAiRuntimeOptions());
            var onnxDecision = Assert.ThrowsExactly<ModelLoadException>(() => SchedulerPolicy.Decide(
                onnxRuntime,
                new SchedulerSnapshot(FitFixtures.CpuOnly(), []),
                new ModelId { Name = "onnx" },
                FitFixtures.Model(),
                new ModelLoadOptions { ProjectorMode = ProjectorMode.Disabled }));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, onnxDecision.Error.Kind);

            var audioRuntime = new Rodel.Inference.Runtime.AudioCpp.AudioCppRuntime(
                new Rodel.Inference.Runtime.AudioCpp.AudioCppPayloadStore(http, onnxRoot),
                new Rodel.Inference.Runtime.AudioCpp.AudioCppRuntimeOptions());
            var audioDecision = Assert.ThrowsExactly<ModelLoadException>(() => SchedulerPolicy.Decide(
                audioRuntime,
                new SchedulerSnapshot(FitFixtures.CpuOnly(), []),
                new ModelId { Name = "speech" },
                FitFixtures.Model(),
                new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize, ProjectorMode = ProjectorMode.Host }));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, audioDecision.Error.Kind);
        }
        finally
        {
            Directory.Delete(onnxRoot, recursive: true);
        }
        Assert.IsNotNull(Rodel.Inference.Runtime.Onnx.OnnxGenAiModelInspector.DescribeUnsupported(
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")], new SamplingOptions { ReasoningEffort = "high" })));
        Assert.IsNotNull(Rodel.Inference.Runtime.Onnx.OnnxGenAiModelInspector.DescribeUnsupported(
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")]) { ToolChoice = new ToolChoice.Required() }));

        Assert.IsFalse(new ModelFile("dflash2-qwen4-Q8_0.gguf", 16, null).IsModel);
        Assert.IsFalse(new ModelFile("lilicorr-head-Q8_0.gguf", 16, null).IsModel);
    }

    [TestMethod]
    public async Task DraftOnlyStore_SeparatesChatLookupAndPinsContent()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var reference = ModelReference.Parse("hf:org/repo:eagle3-Q8_0");
            var manifest = Manifest("eagle3-Q8_0", [Layer("eagle3-head.gguf", 'a')]);
            WriteBlobs(store, manifest);
            await store.WriteAsync(reference, manifest, TestContext.CancellationToken);
            Assert.IsNull(await ModelLocator.LocateAsync(store, reference.ToString(), TestContext.CancellationToken));
            Assert.IsNotNull(await ModelLocator.LocateDraftAsync(store, reference.ToString(), TestContext.CancellationToken));
            Assert.AreEqual(1, store.List().Count);
            var options = new ModelLoadOptions
            {
                Speculation = new SpeculationOptions
                {
                    Mode = SpeculativeMode.DraftEagle3,
                    DraftModel = new ModelId { Name = reference.ToString() }
                }
            };
            var binding = await DraftModelResolver.ResolveAsync(store, new ModelArtifacts("target.gguf"), options, TestContext.CancellationToken);
            Assert.AreEqual(Digest('a'), binding.Options.Speculation!.DraftModel!.Digest);
            var pinned = options with { Speculation = options.Speculation with { DraftModel = binding.Options.Speculation.DraftModel } };
            await DraftModelResolver.ResolveAsync(store, new ModelArtifacts("target.gguf"), pinned, TestContext.CancellationToken);
            var updated = manifest with { Layers = [Layer("eagle3-head.gguf", 'b')] };
            WriteBlobs(store, updated);
            await store.WriteAsync(reference, updated, TestContext.CancellationToken);
            await Assert.ThrowsExactlyAsync<ArgumentException>(async () => await DraftModelResolver.ResolveAsync(store, new ModelArtifacts("target.gguf"), pinned, TestContext.CancellationToken));
            StringAssert.Contains(PullCommand.DescribeNextStep(manifest, reference)!, "draftModel");
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [TestMethod]
    public async Task DraftSplit_GarbageCollectionUsesCompletePresentationIdentity()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var first = Manifest("head-a", [Layer("head-Q8_0-00001-of-00002.gguf", 'a'), Layer("head-Q8_0-00002-of-00002.gguf", 'b')]);
            var second = first with { Quantization = "head-b", Layers = [first.Layers[0], Layer("head-Q8_0-00002-of-00002.gguf", 'c')] };
            foreach (var manifest in new[] { first, second })
            {
                WriteBlobs(store, manifest);
                SplitModel.Materialize(store.Layout, store.Blobs, manifest);
                await store.WriteAsync(ModelReference.Parse("hf:org/repo:" + manifest.Quantization), manifest, TestContext.CancellationToken);
            }
            Assert.AreNotEqual(first.ModelDigest, second.ModelDigest);
            var firstDirectory = SplitModel.GetDirectory(store.Layout, first);
            var secondDirectory = SplitModel.GetDirectory(store.Layout, second);
            await store.RemoveAsync(ModelReference.Parse("hf:org/repo:head-a"), TestContext.CancellationToken);
            Assert.IsFalse(Directory.Exists(firstDirectory));
            Assert.IsTrue(Directory.Exists(secondDirectory));
            Assert.IsTrue(store.Blobs.Contains(Digest('a')));
            await store.RemoveAsync(ModelReference.Parse("hf:org/repo:head-b"), TestContext.CancellationToken);
            Assert.IsFalse(Directory.Exists(secondDirectory));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    private static string TempRoot()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-drafts-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        return root;
    }
    private static string Digest(char fill) => "sha256:" + new string(fill, 64);
    private static ModelLayer Layer(string name, char digest) => new(ModelLayerRole.Model, name, Digest(digest), 16);
    private static ModelManifest Manifest(string tag, IReadOnlyList<ModelLayer> layers) => new()
    {
        Source = ModelSourceId.HuggingFace,
        Repository = "org/repo",
        Revision = "abc123",
        Quantization = tag,
        IsDraft = true,
        Layers = layers,
        PulledAt = DateTimeOffset.UnixEpoch,
    };
    private static void WriteBlobs(ModelStore store, ModelManifest manifest)
    {
        Directory.CreateDirectory(store.Layout.BlobsPath);
        foreach (var layer in manifest.Layers) File.WriteAllBytes(store.Layout.GetBlobPath(layer.Digest), new byte[layer.SizeBytes]);
    }
    private sealed class DraftSource(ModelArtifact artifact) : IModelSource
    {
        public ModelSourceId Id => ModelSourceId.HuggingFace;
        public ValueTask<ModelArtifact?> GetArtifactAsync(string repository, CancellationToken cancellationToken = default)
            => ValueTask.FromResult<ModelArtifact?>(artifact);
        public Uri GetDownloadUri(string repository, string revision, string filePath) => throw new NotSupportedException();
        public ValueTask<string?> GetBaseModelAsync(string repository, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public ValueTask<IReadOnlyList<ModelListing>> ListAsync(int limit, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(string query, int limit = 20, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) => throw new NotSupportedException();
    }
    public TestContext TestContext { get; set; } = null!;
}
