// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class OnnxVariantResolutionTests
{
    private sealed class FakeSource(ModelArtifact? artifact, string config = "{}") : IModelSource
    {
        public ModelSourceId Id => ModelSourceId.HuggingFace;

        public ValueTask<ModelArtifact?> GetArtifactAsync(string repository, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(artifact);

        public ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(string query, int limit = 20, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<string?> GetBaseModelAsync(string repository, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<IReadOnlyList<ModelListing>> ListAsync(int limit, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public Uri GetDownloadUri(string repository, string revision, string filePath) =>
            new($"https://example.test/{repository}/resolve/{revision}/{filePath}");

        public ValueTask<string> ReadTextFileAsync(
            string repository,
            string revision,
            string filePath,
            CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(config);

        public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();
    }

    private static ModelFile File(string path, long size = 1024) => new(path, size, null) { Sha1 = new string('a', 40) };

    private static ModelArtifact Artifact(string repo, params ModelFile[] files) => new(
        ModelSourceId.HuggingFace, repo, "abc123", null, ModelRelation.None, "mit", 1000, files);

    private static readonly ModelFile[] TwoVariants =
    [
        File("cuda/cuda-int4-rtn-block-32/genai_config.json"),
        File("cuda/cuda-int4-rtn-block-32/model.onnx", 2048),
        File("cuda/cuda-int4-rtn-block-32/model.onnx.data", 900_000),
        File("cuda/cuda-int4-rtn-block-32/tokenizer.json"),
        File("cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4/genai_config.json"),
        File("cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4/model.onnx", 2048),
        File("LICENSE"),
    ];

    private static ModelResolver Resolver(ModelArtifact artifact) => new([new FakeSource(artifact)]);

    [TestMethod]
    public async Task FindsVariantsAndResolvesTheOneNamedByTheTag()
    {
        var artifact = Artifact("microsoft/Phi-3-mini-4k-instruct-onnx", TwoVariants);

        var resolution = await Resolver(artifact).ResolveAsync(
            ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, resolution.Format);
        Assert.IsNotNull(resolution.Directory);
        Assert.AreEqual("cuda/cuda-int4-rtn-block-32", resolution.Directory.Root);
        Assert.AreEqual("cuda-int4-rtn-block-32", resolution.Directory.Leaf);

        // Every file beneath the selected root, and nothing outside it — the shared LICENSE and the
        // other variant's files are not part of this model.
        CollectionAssert.AreEqual(
            new[]
            {
                "cuda/cuda-int4-rtn-block-32/genai_config.json",
                "cuda/cuda-int4-rtn-block-32/model.onnx",
                "cuda/cuda-int4-rtn-block-32/model.onnx.data",
                "cuda/cuda-int4-rtn-block-32/tokenizer.json",
            },
            resolution.Directory.Files.Select(f => f.Path).ToArray());
    }

    [TestMethod]
    public async Task RefusesWhenSeveralVariantsAndNoTag()
    {
        var artifact = Artifact("microsoft/Phi-3-mini-4k-instruct-onnx", TwoVariants);

        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await Resolver(artifact).ResolveAsync(ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx")));

        // The choice is never made on hardware or popularity: it lists the leaves and stops.
        StringAssert.Contains(error.Message, "cuda-int4-rtn-block-32");
        StringAssert.Contains(error.Message, "cpu-int4-rtn-block-32-acc-level-4");
        StringAssert.Contains(error.Message, "name one");
    }

    [TestMethod]
    public async Task RefusesAndListsAlternativesForAnUnknownTag()
    {
        var artifact = Artifact("microsoft/Phi-3-mini-4k-instruct-onnx", TwoVariants);

        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await Resolver(artifact).ResolveAsync(
                ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:directml-int4")));

        StringAssert.Contains(error.Message, "no ONNX Runtime GenAI variant named 'directml-int4'");
        StringAssert.Contains(error.Message, "cuda-int4-rtn-block-32");
    }

    [TestMethod]
    public async Task RefusesWhenALeafIsAmbiguousAcrossDirectories()
    {
        // Two variants named 'int4' under different parents cannot be told apart by a tag, because a
        // tag carries no slash. The refusal lists the full roots.
        var artifact = Artifact(
            "someone/dual-onnx",
            File("cuda/int4/genai_config.json"),
            File("cuda/int4/model.onnx"),
            File("directml/int4/genai_config.json"),
            File("directml/int4/model.onnx"));

        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await Resolver(artifact).ResolveAsync(ModelReference.Parse("hf:someone/dual-onnx:int4")));

        StringAssert.Contains(error.Message, "ambiguous");
        StringAssert.Contains(error.Message, "cuda/int4");
        StringAssert.Contains(error.Message, "directml/int4");
    }

    [TestMethod]
    public async Task ResolvesASingleRootLevelVariantWithoutATag()
    {
        // A repository whose genai_config.json is at its root is a single unambiguous variant; there
        // is nothing to disambiguate, so no tag is required.
        var artifact = Artifact(
            "someone/single-onnx",
            File("genai_config.json"),
            File("model.onnx", 4096),
            File("tokenizer.json"));

        var resolution = await Resolver(artifact).ResolveAsync(ModelReference.Parse("hf:someone/single-onnx"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, resolution.Format);
        Assert.AreEqual(string.Empty, resolution.Directory!.Root);
        Assert.IsNull(resolution.Directory.Leaf);
        Assert.AreEqual(3, resolution.Directory.Files.Count);
    }

    [TestMethod]
    public async Task GgufResolutionIsUntouchedByTheOnnxPath()
    {
        // A GGUF repository carries no genai_config.json, so the ONNX detection is inert and the
        // existing quantization selection runs exactly as before.
        var artifact = Artifact(
            "unsloth/Qwen3.6-27B-GGUF",
            new ModelFile("Qwen3.6-27B-Q4_K_M.gguf", 1024, new string('a', 64)),
            new ModelFile("Qwen3.6-27B-IQ4_NL.gguf", 1024, new string('a', 64)));

        var resolution = await Resolver(artifact).ResolveAsync(
            ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.Gguf, resolution.Format);
        Assert.IsNull(resolution.Directory);
        Assert.AreEqual("Qwen3.6-27B-IQ4_NL.gguf", resolution.File.Path);
    }

    [TestMethod]
    public async Task MixedRepositoryRoutesOnlyAnExactVariantTagToOnnx()
    {
        var artifact = Artifact(
            "someone/mixed",
            new ModelFile("model-Q4_K_M.gguf", 1024, new string('a', 64)),
            File("cuda/cuda-int4/genai_config.json"),
            File("cuda/cuda-int4/model.onnx"));
        var resolver = Resolver(artifact);

        var gguf = await resolver.ResolveAsync(ModelReference.Parse("hf:someone/mixed:Q4_K_M"));
        var onnx = await resolver.ResolveAsync(ModelReference.Parse("hf:someone/mixed:cuda-int4"));

        Assert.AreEqual(ModelArtifactFormat.Gguf, gguf!.Format);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, onnx!.Format);
    }

    [TestMethod]
    public async Task MixedRepositoryRefusesATagNamingBothFormats()
    {
        var artifact = Artifact(
            "someone/mixed",
            new ModelFile("model-Q4_K_M.gguf", 1024, new string('a', 64)),
            File("onnx/Q4_K_M/genai_config.json"),
            File("onnx/Q4_K_M/model.onnx"));

        var error = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
            async () => await Resolver(artifact)
                .ResolveAsync(ModelReference.Parse("hf:someone/mixed:Q4_K_M")));

        StringAssert.Contains(error.Message, "both an ONNX Runtime GenAI variant", StringComparison.Ordinal);
        StringAssert.Contains(error.Message, "GGUF", StringComparison.Ordinal);
    }

    [TestMethod]
    public void TotalSizeSumsTheVariantFiles()
    {
        var entry = File("cuda/x/genai_config.json", 10);
        var variant = new DirectoryModelResolution(
            "cuda/x",
            "x",
            null,
            [entry, File("cuda/x/model.onnx", 100)],
            entry);

        Assert.AreEqual(110, variant.TotalSizeBytes);
        Assert.AreEqual("cuda/x/genai_config.json", variant.EntryFile.Path);
    }
}
