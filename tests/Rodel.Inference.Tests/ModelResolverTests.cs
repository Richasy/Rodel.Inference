using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelResolverTests
{
    private static ModelArtifact Artifact(params ModelFile[] files) => new(
        ModelSourceId.HuggingFace,
        "unsloth/Qwen3.6-27B-GGUF",
        "abc123",
        "Qwen/Qwen3.6-27B",
        ModelRelation.Quantized,
        "apache-2.0",
        1000,
        files);

    private static ModelFile File(string path, long size = 1024) => new(path, size, new string('a', 64));

    [TestMethod]
    public void SelectFile_HonoursAnExplicitQuantization()
    {
        var artifact = Artifact(
            File("Qwen3.6-27B-Q4_K_M.gguf"),
            File("Qwen3.6-27B-IQ4_NL.gguf"));

        Assert.AreEqual("Qwen3.6-27B-IQ4_NL.gguf", ModelResolver.SelectFile(artifact, "IQ4_NL")!.Path);
    }

    [TestMethod]
    public void SelectFile_PrefersQ4KmWhenNoneIsRequested()
    {
        var artifact = Artifact(
            File("Qwen3.6-27B-Q8_0.gguf"),
            File("Qwen3.6-27B-Q4_K_M.gguf"),
            File("Qwen3.6-27B-Q6_K.gguf"));

        Assert.AreEqual("Qwen3.6-27B-Q4_K_M.gguf", ModelResolver.SelectFile(artifact, null)!.Path);
    }

    [TestMethod]
    public void SelectFile_FallsBackToTheSmallestWhenNoPreferenceMatches()
    {
        var artifact = Artifact(
            File("Qwen3.6-27B-EXOTIC-A.gguf", 5000),
            File("Qwen3.6-27B-EXOTIC-B.gguf", 1000));

        Assert.AreEqual("Qwen3.6-27B-EXOTIC-B.gguf", ModelResolver.SelectFile(artifact, null)!.Path);
    }

    [TestMethod]
    public void SelectFile_PicksTheFirstShardOfAMultiPartModel()
    {
        // Handing back a later shard would give the caller the middle of a model, which fails at
        // load time with an error that points nowhere useful.
        var artifact = Artifact(
            File("Kimi-K2-IQ1_S-00001-of-00006.gguf"),
            File("Kimi-K2-IQ1_S-00002-of-00006.gguf"),
            File("Kimi-K2-IQ1_S-00003-of-00006.gguf"));

        Assert.AreEqual("Kimi-K2-IQ1_S-00001-of-00006.gguf", ModelResolver.SelectFile(artifact, "IQ1_S")!.Path);
    }

    [TestMethod]
    public void SelectFile_IgnoresProjectors()
    {
        var artifact = Artifact(File("mmproj-F16.gguf"), File("Qwen3.6-27B-Q4_K_M.gguf"));

        Assert.AreEqual("Qwen3.6-27B-Q4_K_M.gguf", ModelResolver.SelectFile(artifact, null)!.Path);
    }

    [TestMethod]
    public void SelectFile_ReturnsNullWhenThereIsNoModel()
    {
        Assert.IsNull(ModelResolver.SelectFile(Artifact(File("README.md")), null));
    }

    [TestMethod]
    public void SelectFile_MatchesTheDeclaredQuantizationRatherThanASubstring()
    {
        // A substring match makes Q4_K silently select Q4_K_M, and a caller who asked for one
        // quantization and received another has no way to tell.
        var artifact = Artifact(File("Qwen3.6-27B-Q4_K_M.gguf"), File("Qwen3.6-27B-Q4_K_S.gguf"));

        Assert.IsNull(ModelResolver.SelectFile(artifact, "Q4_K"));
        Assert.AreEqual("Qwen3.6-27B-Q4_K_S.gguf", ModelResolver.SelectFile(artifact, "Q4_K_S")!.Path);
    }

    [TestMethod]
    public void SelectFile_IsCaseInsensitiveAboutTheQuantization()
    {
        var artifact = Artifact(File("Qwen3.6-27B-Q4_K_M.gguf"));

        Assert.AreEqual("Qwen3.6-27B-Q4_K_M.gguf", ModelResolver.SelectFile(artifact, "q4_k_m")!.Path);
    }

    [TestMethod]
    public void ListQuantizations_NamesWhatTheRepositoryActuallyHas()
    {
        var artifact = Artifact(
            File("Qwen3.6-27B-Q4_K_M.gguf"),
            File("Qwen3.6-27B-IQ4_NL-00001-of-00002.gguf"),
            File("Qwen3.6-27B-IQ4_NL-00002-of-00002.gguf"),
            File("mmproj-F16.gguf"));

        CollectionAssert.AreEquivalent(
            new[] { "Q4_K_M", "IQ4_NL" },
            ModelResolver.ListQuantizations(artifact).ToArray());
    }

    [TestMethod]
    public async Task ResolveAsync_RefusesAnAliasTheIndexDoesNotHold()
    {
        // Guessing at a repository from a short name would be exactly the curated-catalogue
        // behaviour ADR 0002 rejects, so it fails with an actionable message instead.
        var resolver = new ModelResolver([]);

        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await resolver.ResolveAsync(ModelReference.Parse("qwen3.6-27b")));

        StringAssert.Contains(error.Message, "rin index refresh");
    }

    [TestMethod]
    public void Expand_RewritesAnAliasIntoTheRepositoryItNames()
    {
        var resolver = new ModelResolver([], Index());

        Assert.AreEqual(
            "hf:unsloth/Qwen3.6-27B-GGUF",
            resolver.Expand(ModelReference.Parse("qwen3.6-27b")).ToString());
    }

    [TestMethod]
    public void Expand_CarriesTheQuantizationThrough()
    {
        // The tag means the same thing on an alias as on a qualified reference, which is why there
        // is no third segment and no separate quantization option.
        var resolver = new ModelResolver([], Index());

        Assert.AreEqual(
            "hf:unsloth/Qwen3.6-27B-GGUF:Q5_K_M",
            resolver.Expand(ModelReference.Parse("qwen3.6-27b:Q5_K_M")).ToString());
    }

    [TestMethod]
    public void Expand_LeavesAQualifiedReferenceAlone()
    {
        // A qualified reference must never depend on the index, so a registry outage cannot stop
        // somebody who named a repository directly.
        var resolver = new ModelResolver([], ModelIndex.Empty);
        var reference = ModelReference.Parse("hf:someone/Whatever-GGUF:Q8_0");

        Assert.AreSame(reference, resolver.Expand(reference));
    }

    [TestMethod]
    public void Expand_SuggestsNearbyAliases()
    {
        var resolver = new ModelResolver([], Index());

        var error = Assert.ThrowsExactly<InvalidOperationException>(() =>
            resolver.Expand(ModelReference.Parse("qwen3.6")));

        StringAssert.Contains(error.Message, "qwen3.6-27b");
    }

    private static ModelIndex Index() => new(
        ModelIndex.CurrentSchemaVersion,
        DateTimeOffset.UtcNow,
        [
            new IndexedModel(
                "qwen3.6-27b",
                "hf",
                "unsloth/Qwen3.6-27B-GGUF",
                "Qwen/Qwen3.6-27B",
                "apache-2.0",
                [new IndexedQuantization("Q4_K_M", "Qwen3.6-27B-Q4_K_M.gguf", 1024)]),
        ]);

    [TestMethod]
    public void SelectShards_ReturnsEveryShardInOrder()
    {
        // Fetching only the first produces a model that downloads and verifies cleanly and then
        // fails at load time — ollama #5245, its most requested import gap at 206 reactions.
        var artifact = Artifact(
            File("Kimi-K2-IQ1_S-00003-of-00003.gguf"),
            File("Kimi-K2-IQ1_S-00001-of-00003.gguf"),
            File("Kimi-K2-IQ1_S-00002-of-00003.gguf"));

        var primary = ModelResolver.SelectFile(artifact, "IQ1_S")!;
        var shards = ModelResolver.SelectShards(artifact, primary);

        CollectionAssert.AreEqual(
            new[]
            {
                "Kimi-K2-IQ1_S-00001-of-00003.gguf",
                "Kimi-K2-IQ1_S-00002-of-00003.gguf",
                "Kimi-K2-IQ1_S-00003-of-00003.gguf",
            },
            shards.Select(s => s.Path).ToArray());
    }

    [TestMethod]
    public void SelectShards_KeepsOtherQuantizationsOut()
    {
        var artifact = Artifact(
            File("Kimi-K2-IQ1_S-00001-of-00002.gguf"),
            File("Kimi-K2-IQ1_S-00002-of-00002.gguf"),
            File("Kimi-K2-Q4_K_M-00001-of-00004.gguf"),
            File("Kimi-K2-Q4_K_M-00002-of-00004.gguf"));

        var primary = ModelResolver.SelectFile(artifact, "IQ1_S")!;

        Assert.AreEqual(2, ModelResolver.SelectShards(artifact, primary).Count);
    }

    [TestMethod]
    public void SelectShards_ReturnsTheOneFileForAnUnsplitModel()
    {
        var artifact = Artifact(File("Qwen3.6-27B-Q4_K_M.gguf"));
        var primary = ModelResolver.SelectFile(artifact, null)!;

        var shards = ModelResolver.SelectShards(artifact, primary);

        Assert.AreEqual(1, shards.Count);
        Assert.AreSame(primary, shards[0]);
    }

    [TestMethod]
    public async Task ResolveAsync_ReturnsNullWhenNoRegistryHasIt()
    {
        var resolver = new ModelResolver([]);

        Assert.IsNull(await resolver.ResolveAsync(ModelReference.Parse("hf:nobody/nothing")));
    }
}
