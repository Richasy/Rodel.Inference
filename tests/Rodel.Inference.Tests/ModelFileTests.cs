// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// A repository publishes more than models. Reading an auxiliary artifact as one is not a cosmetic
/// mistake: it silently replaces a quantization with something that is not the model.
/// </summary>
[TestClass]
public sealed class ModelFileTests
{
    private static ModelFile File(string path) => new(path, 1024, null);

    [TestMethod]
    [DataRow("gemma-4-12b-it-Q4_K_M.gguf")]
    [DataRow("Qwen3.6-27B-IQ4_NL-00001-of-00003.gguf")]
    [DataRow("nested/Qwen3.6-27B-Q8_0.gguf")]
    public void IsModel_AcceptsAModel(string path) => Assert.IsTrue(File(path).IsModel, path);

    [TestMethod]
    [DataRow("mmproj-F16.gguf")]
    [DataRow("gemma-4-12b-it-mmproj-BF16.gguf")]
    [DataRow("MTP/mtp-gemma-4-12b-it-Q8_0.gguf")]
    [DataRow("eagle3-Qwen3-8B-Q8_0.gguf")]
    [DataRow("dflash-Qwen3-8B-Q8_0.gguf")]
    [DataRow("imatrix_unsloth.gguf")]
    public void IsModel_RejectsSomethingPublishedBesideOne(string path)
    {
        // Upstream's list, from gguf_filename_is_model in common/download.cpp. Measured on
        // unsloth/gemma-4-12b-it-GGUF, whose MTP/mtp-...-Q8_0.gguf is 465 MB of draft weights and
        // was read as the repository's Q8_0, hiding the real 13 GB file.
        Assert.IsFalse(File(path).IsModel, path);
    }

    [TestMethod]
    public void IsModel_IgnoresANonGgufFile() => Assert.IsFalse(File("README.md").IsModel);

    [TestMethod]
    public void IsProjector_MatchesAnywhereInTheName()
    {
        // Publishers do not consistently put it first.
        Assert.IsTrue(File("mmproj-F16.gguf").IsProjector);
        Assert.IsTrue(File("gemma-4-12b-it-mmproj-BF16.gguf").IsProjector);
        Assert.IsFalse(File("gemma-4-12b-it-Q4_K_M.gguf").IsProjector);
    }

    [TestMethod]
    public void ModelFiles_ExcludesAuxiliaryArtifactsFromARepository()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "unsloth/gemma-4-12b-it-GGUF",
            "abc",
            "google/gemma-4-12B-it",
            ModelRelation.Quantized,
            "apache-2.0",
            1,
            [
                File("MTP/mtp-gemma-4-12b-it-Q8_0.gguf"),
                File("mmproj-F16.gguf"),
                File("imatrix_unsloth.gguf"),
                File("gemma-4-12b-it-Q8_0.gguf"),
            ]);

        var models = artifact.ModelFiles.ToList();

        Assert.AreEqual(1, models.Count);
        Assert.AreEqual("gemma-4-12b-it-Q8_0.gguf", models[0].Path);
    }

    [TestMethod]
    public void SelectFile_DoesNotHandBackDraftWeightsAsAQuantization()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "unsloth/gemma-4-12b-it-GGUF",
            "abc",
            "google/gemma-4-12B-it",
            ModelRelation.Quantized,
            "apache-2.0",
            1,
            [
                new ModelFile("MTP/mtp-gemma-4-12b-it-Q8_0.gguf", 465_109_248, null),
                new ModelFile("gemma-4-12b-it-Q8_0.gguf", 13_000_000_000, null),
            ]);

        Assert.AreEqual("gemma-4-12b-it-Q8_0.gguf", ModelResolver.SelectFile(artifact, "Q8_0")!.Path);
    }
}
