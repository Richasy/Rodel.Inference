// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelSourceTests
{
    private static HuggingFaceSource CreateHuggingFace(StubHttpMessageHandler handler) =>
        new(handler.CreateClient(), new Uri("https://huggingface.co/"));

    private static ModelScopeSource CreateModelScope(StubHttpMessageHandler handler) =>
        new(handler.CreateClient(), new Uri("https://modelscope.cn/"));

    private static readonly string[] ExpectedSearchRepositories =
    [
        "unsloth/Qwen3.6-27B-GGUF",
        "lmstudio-community/Qwen3.6-27B-GGUF",
        "bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF",
    ];

    private static readonly string[] ExpectedModelFiles = ["Qwen3.6-27B-IQ4_NL.gguf"];

    [TestMethod]
    public async Task HuggingFace_ReadsQuantizedRelationFromTheTagNotTheCard()
    {
        // cardData carries only the repository; the relation exists solely in the tag, and it is
        // the relation that decides whether a repository may be recommended.
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", RegistryFixtures.HuggingFaceTree)
            .Map("api/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.HuggingFaceQuantizedModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        Assert.IsNotNull(artifact);
        Assert.AreEqual(ModelRelation.Quantized, artifact.Relation);
        Assert.AreEqual("Qwen/Qwen3.6-27B", artifact.BaseModel);
        Assert.AreEqual("35d986509c6f1379e57ac27e9edaf2b10343d080", artifact.Revision);
        Assert.AreEqual("apache-2.0", artifact.License);
    }

    [TestMethod]
    public async Task HuggingFace_SeparatesFineTuneFromQuantization()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", "[]")
            .Map("api/models/someone/Qwen3.6-27B-tuned", RegistryFixtures.HuggingFaceFineTuneModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("someone/Qwen3.6-27B-tuned");

        Assert.IsNotNull(artifact);
        Assert.AreEqual(ModelRelation.FineTune, artifact.Relation);
    }

    [TestMethod]
    public async Task HuggingFace_ReadsAMultiBaseCardAsAMerge()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", "[]")
            .Map("api/models/DavidAU/Qwen3.6-27B-Fable-Fusion-711", RegistryFixtures.HuggingFaceMergeModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("DavidAU/Qwen3.6-27B-Fable-Fusion-711");

        Assert.IsNotNull(artifact);
        Assert.AreEqual(ModelRelation.Merge, artifact.Relation);
    }

    [TestMethod]
    public async Task HuggingFace_TakesSizeAndDigestFromLfsNotTheOuterEntry()
    {
        // For an LFS-backed file the outer size is the pointer file, around 135 bytes. Reading it
        // instead of lfs.size would make every large model appear tiny and break fit estimation.
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", RegistryFixtures.HuggingFaceTree)
            .Map("api/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.HuggingFaceQuantizedModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        var file = artifact!.Files.Single(f => f.Path == "Qwen3.6-27B-IQ4_NL.gguf");
        Assert.AreEqual(RegistryFixtures.Iq4NlSize, file.SizeBytes);
        Assert.AreEqual(RegistryFixtures.Iq4NlSha256, file.Sha256);
    }

    [TestMethod]
    public async Task HuggingFace_NormalizesDigestCase()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", RegistryFixtures.HuggingFaceTree)
            .Map("api/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.HuggingFaceQuantizedModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        var projector = artifact!.Files.Single(f => f.Path == "mmproj-F16.gguf");
        Assert.AreEqual("eacf610d1ee4bd5ed0197a0777dd8f4fceb8eefa27009067c7d496cb68fbde45", projector.Sha256);
    }

    [TestMethod]
    public async Task HuggingFace_ReturnsNullForAMissingRepository()
    {
        using var handler = new StubHttpMessageHandler();

        Assert.IsNull(await CreateHuggingFace(handler).GetArtifactAsync("nobody/nothing"));
    }

    [TestMethod]
    public async Task ModelScope_ReadsTheBaseModelAndRevision()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/repo/files", RegistryFixtures.ModelScopeFiles)
            .Map("api/v1/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.ModelScopeQuantizedModel);

        var artifact = await CreateModelScope(handler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        Assert.IsNotNull(artifact);
        Assert.AreEqual("Qwen/Qwen3.6-27B", artifact.BaseModel);
        Assert.AreEqual(ModelRelation.Quantized, artifact.Relation);
        // The model record carries no revision, so it must come from the file listing.
        Assert.AreEqual("35d986509c6f1379e57ac27e9edaf2b10343d080", artifact.Revision);
    }

    [TestMethod]
    public async Task ModelScope_ReadsAnEmptyBaseModelAsTerminal()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/repo/files", RegistryFixtures.ModelScopeFiles)
            .Map("api/v1/models/Qwen/Qwen3.6-27B", RegistryFixtures.ModelScopeTerminalModel);

        var artifact = await CreateModelScope(handler).GetArtifactAsync("Qwen/Qwen3.6-27B");

        Assert.IsNotNull(artifact);
        Assert.IsTrue(artifact.IsTerminal);
        Assert.AreEqual(ModelRelation.None, artifact.Relation);
    }

    [TestMethod]
    public async Task ModelScope_ReadsAnUndeclaredRelationAsUnknownRatherThanAssumingAQuantization()
    {
        // ModelScope does publish BaseModelRelation, using the same vocabulary Hugging Face puts in
        // its tags, so there is no need to assume. A record that declares a base and no relation is
        // reporting that it does not know, and admission needs evidence rather than an assumption.
        using var handler = new StubHttpMessageHandler()
            .Map("/repo/files", RegistryFixtures.ModelScopeFiles)
            .Map("api/v1/models/someone/Whatever-GGUF", RegistryFixtures.ModelScopeUndeclaredRelation);

        var artifact = await CreateModelScope(handler).GetArtifactAsync("someone/Whatever-GGUF");

        Assert.IsNotNull(artifact);
        Assert.AreEqual("Qwen/Qwen3.6-27B", artifact.BaseModel);
        Assert.AreEqual(ModelRelation.Unknown, artifact.Relation);
    }

    [TestMethod]
    public async Task ModelScope_ReadsABaseModelPublishedAsAnArray()
    {
        // The listing endpoint answers with an array where the single-model endpoint answers with a
        // string, so the shape has to be read rather than declared.
        using var handler = new StubHttpMessageHandler()
            .Map("api/v1/models", RegistryFixtures.ModelScopeListing);

        var listings = await CreateModelScope(handler).ListAsync(10);

        Assert.AreEqual(1, listings.Count);
        Assert.AreEqual("Qwen/Qwen3.6-27B", listings[0].BaseModel);
        Assert.AreEqual(ModelRelation.Quantized, listings[0].Relation);
    }

    [TestMethod]
    public async Task ModelScope_SearchCombinesPathAndName()
    {
        using var handler = new StubHttpMessageHandler().Map("api/v1/models", RegistryFixtures.ModelScopeSearch);

        var results = await CreateModelScope(handler).SearchAsync("Qwen3.6-27B-GGUF");

        CollectionAssert.AreEqual(
            ExpectedSearchRepositories,
            results.Select(r => r.Repository).ToArray());
        Assert.AreEqual(HttpMethod.Put, handler.Requests[0].Method);
    }

    [TestMethod]
    public async Task BothRegistriesAgreeOnDigestAndSize()
    {
        // The property that makes the content-addressed store work across sources: the same GGUF
        // yields the same blob from either registry, so switching source cannot duplicate bytes.
        using var hfHandler = new StubHttpMessageHandler()
            .Map("/tree/", RegistryFixtures.HuggingFaceTree)
            .Map("api/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.HuggingFaceQuantizedModel);
        using var msHandler = new StubHttpMessageHandler()
            .Map("/repo/files", RegistryFixtures.ModelScopeFiles)
            .Map("api/v1/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.ModelScopeQuantizedModel);

        var fromHf = await CreateHuggingFace(hfHandler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");
        var fromMs = await CreateModelScope(msHandler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        var hfFile = fromHf!.ModelFiles.Single();
        var msFile = fromMs!.ModelFiles.Single();

        Assert.AreEqual(hfFile.Sha256, msFile.Sha256);
        Assert.AreEqual(hfFile.SizeBytes, msFile.SizeBytes);
        Assert.AreEqual("Qwen3.6-27B-IQ4_NL.gguf", hfFile.Path);
    }

    [TestMethod]
    public async Task ModelFiles_ExcludesProjectorsAndNonGguf()
    {
        using var handler = new StubHttpMessageHandler()
            .Map("/tree/", RegistryFixtures.HuggingFaceTree)
            .Map("api/models/unsloth/Qwen3.6-27B-GGUF", RegistryFixtures.HuggingFaceQuantizedModel);

        var artifact = await CreateHuggingFace(handler).GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        // A projector loads alongside a text model; treating it as a model would offer the user a
        // "model" that cannot answer anything.
        CollectionAssert.AreEqual(
            ExpectedModelFiles,
            artifact!.ModelFiles.Select(f => f.Path).ToArray());
    }

    [TestMethod]
    public void DownloadUris_PinTheImmutableRevision()
    {
        using var handler = new StubHttpMessageHandler();

        var hf = CreateHuggingFace(handler)
            .GetDownloadUri("unsloth/Qwen3.6-27B-GGUF", "35d9865", "Qwen3.6-27B-IQ4_NL.gguf");
        var ms = CreateModelScope(handler)
            .GetDownloadUri("unsloth/Qwen3.6-27B-GGUF", "35d9865", "Qwen3.6-27B-IQ4_NL.gguf");

        Assert.AreEqual(
            "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/resolve/35d9865/Qwen3.6-27B-IQ4_NL.gguf",
            hf.ToString());
        StringAssert.Contains(ms.ToString(), "Revision=35d9865");
        StringAssert.Contains(ms.ToString(), "FilePath=Qwen3.6-27B-IQ4_NL.gguf");
    }
}
