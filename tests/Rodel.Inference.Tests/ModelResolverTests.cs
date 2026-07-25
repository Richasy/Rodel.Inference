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
    public async Task ResolveAsync_RefusesAnUnqualifiedAliasClearly()
    {
        // Guessing at a repository from a short name would be exactly the curated-catalogue
        // behaviour ADR 0002 rejects, so it fails with an actionable message instead.
        var resolver = new ModelResolver([]);

        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await resolver.ResolveAsync(ModelReference.Parse("qwen3.6:27b")));

        StringAssert.Contains(error.Message, "qualified");
    }

    [TestMethod]
    public async Task ResolveAsync_ReturnsNullWhenNoRegistryHasIt()
    {
        var resolver = new ModelResolver([]);

        Assert.IsNull(await resolver.ResolveAsync(ModelReference.Parse("hf:nobody/nothing")));
    }
}
