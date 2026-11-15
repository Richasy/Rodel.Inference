// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Admission is tested against the real repositories and real base chains observed on the hub, so
/// the rules are pinned to the population they have to separate rather than to invented examples.
/// </summary>
[TestClass]
public sealed class ModelAdmissionFilterTests
{
    private static readonly ModelAdmissionFilter Filter = new();

    private static ModelArtifact Artifact(
        string repository,
        string? baseModel,
        ModelRelation relation,
        bool withModelFile = true)
    {
        List<ModelFile> files = withModelFile
            ? [new ModelFile("model-Q4_K_M.gguf", 1024, new string('a', 64))]
            : [new ModelFile("README.md", 10, null)];

        return new ModelArtifact(
            ModelSourceId.HuggingFace,
            repository,
            "abc123",
            baseModel,
            relation,
            "apache-2.0",
            1000,
            files);
    }

    /// <summary>A base that declares nothing of its own.</summary>
    private static string[] Root(string repository) => [repository];

    [TestMethod]
    public void AdmitsAFaithfulQuantizationOfATerminalModel()
    {
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B"));

        Assert.IsTrue(result.IsAdmitted, result.Detail);
    }

    [TestMethod]
    [DataRow("unsloth/Qwen3.6-27B-GGUF")]
    [DataRow("lmstudio-community/Qwen3.6-27B-GGUF")]
    [DataRow("ggml-org/Qwen3.6-27B-GGUF")]
    [DataRow("Jackrong/Qwen3.6-27B-GGUF")]
    public void AdmitsEveryQuantizerOfTheSameModel(string repository)
    {
        // All seventeen quantizations of Qwen/Qwen3.6-27B are equally valid; picking between them
        // is a tie-break, not a safety decision, which is what keeps the maintenance cost low.
        var candidate = Artifact(repository, "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).IsAdmitted);
    }

    [TestMethod]
    [DataRow("unsloth/Qwen3.5-4B-GGUF", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B-Base")]
    [DataRow("unsloth/gemma-4-12b-it-GGUF", "google/gemma-4-12B-it", "google/gemma-4-12B")]
    [DataRow("unsloth/gemma-4-31B-it-GGUF", "google/gemma-4-31B-it", "google/gemma-4-31B")]
    public void AdmitsAPublishersOwnInstructionTuneOfItsOwnBase(
        string repository,
        string declaredBase,
        string root)
    {
        // Measured on the live hub: five of twelve popular bases declare a base of their own, always
        // their own pre-training checkpoint. Requiring the declared base to be terminal would reject
        // exactly the models the index exists to name.
        var candidate = Artifact(repository, declaredBase, ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, [declaredBase, root]);

        Assert.IsTrue(result.IsAdmitted, result.Detail);
    }

    [TestMethod]
    public void AdmitsAChainThatStaysWithOnePublisherForSeveralHops()
    {
        // google/gemma-4-12B-it-qat-q4_0-unquantized reaches its root in three hops, all google.
        var candidate = Artifact(
            "lmstudio-community/gemma-4-12B-it-qat-q4_0-unquantized-GGUF",
            "google/gemma-4-12B-it-qat-q4_0-unquantized",
            ModelRelation.Quantized);

        var result = Filter.Evaluate(
            candidate,
            ["google/gemma-4-12B-it-qat-q4_0-unquantized", "google/gemma-4-12B-it", "google/gemma-4-12B"]);

        Assert.IsTrue(result.IsAdmitted, result.Detail);
    }

    [TestMethod]
    public void RejectsAQuantizationOfSomebodyElsesFineTune()
    {
        // The decisive rule: bottlecapai quantized a derivative, not an upstream original.
        var candidate = Artifact(
            "bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF",
            "bottlecapai/ThinkingCap-Qwen3.6-27B",
            ModelRelation.Quantized);

        var result = Filter.Evaluate(
            candidate,
            ["bottlecapai/ThinkingCap-Qwen3.6-27B", "Qwen/Qwen3.6-27B"]);

        Assert.AreEqual(AdmissionRejection.BaseIsThirdParty, result.Rejection);
    }

    [TestMethod]
    [DataRow("prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v1", "Qwen/Qwen3-VL-8B-Instruct")]
    [DataRow("rinna/llama-3-youko-8b", "meta-llama/Meta-Llama-3-8B")]
    public void RejectsABaseDerivedFromAnotherPublishersModel(string declaredBase, string root)
    {
        // Both chains were read from the live hub. The owner changes at the first hop.
        var result = ModelAdmissionFilter.EvaluateProvenance(
            "mradermacher/whatever-GGUF",
            [declaredBase, root]);

        Assert.AreEqual(AdmissionRejection.BaseIsThirdParty, result.Rejection);
    }

    [TestMethod]
    public void RejectsAThirdPartyRootReachedThroughAFirstPartyHop()
    {
        // One hop is not enough: an organisation's own tune of its own tune of somebody else's
        // model looks first-party until the second hop.
        var result = ModelAdmissionFilter.EvaluateProvenance(
            "someone/whatever-GGUF",
            ["rinna/llama-3-youko-8b-instruct", "rinna/llama-3-youko-8b", "meta-llama/Meta-Llama-3-8B"]);

        Assert.AreEqual(AdmissionRejection.BaseIsThirdParty, result.Rejection);
    }

    [TestMethod]
    public void RejectsAFineTuneOfATerminalModel()
    {
        var candidate = Artifact("someone/Qwen3.6-27B-tuned", "Qwen/Qwen3.6-27B", ModelRelation.FineTune);

        var result = Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B"));

        Assert.AreEqual(AdmissionRejection.NotAQuantization, result.Rejection);
    }

    [TestMethod]
    public void RejectsAMerge()
    {
        var candidate = Artifact("DavidAU/Qwen3.6-27B-Fable-Fusion-711", "Qwen/Qwen3.6-27B", ModelRelation.Merge);

        Assert.AreEqual(AdmissionRejection.NotAQuantization, Filter.Evaluate(candidate, []).Rejection);
    }

    [TestMethod]
    public void RejectsAnAbliteratedModelThatDeclaresATerminalBase()
    {
        // The one case the provenance rule misses: this really does declare Qwen/Qwen3.6-35B-A3B and
        // claims to be a quantization, but the name reveals behavioural modification.
        var candidate = Artifact(
            "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
            "Qwen/Qwen3.6-35B-A3B",
            ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-35B-A3B"));

        Assert.AreEqual(AdmissionRejection.NameNotMinimalExtension, result.Rejection);
        StringAssert.Contains(result.Detail, "Uncensored");
    }

    [TestMethod]
    public void RejectsAnOriginalModel()
    {
        // An original is not a recommendation candidate: it ships no GGUF quantization to run.
        var result = Filter.Evaluate(Artifact("Qwen/Qwen3.6-27B", null, ModelRelation.None), []);

        Assert.AreEqual(AdmissionRejection.NoBaseModel, result.Rejection);
    }

    [TestMethod]
    public void RejectsARepositoryWithoutAGgufModel()
    {
        var candidate = Artifact(
            "someone/Qwen3.6-27B-GGUF",
            "Qwen/Qwen3.6-27B",
            ModelRelation.Quantized,
            withModelFile: false);

        Assert.AreEqual(
            AdmissionRejection.NoModelFile,
            Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    public void TreatsAProjectorOnlyRepositoryAsHavingNoModel()
    {
        var candidate = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "someone/Qwen3.6-27B-GGUF",
            "abc",
            "Qwen/Qwen3.6-27B",
            ModelRelation.Quantized,
            null,
            0,
            [new ModelFile("mmproj-F16.gguf", 1024, null)]);

        Assert.AreEqual(
            AdmissionRejection.NoModelFile,
            Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    [DataRow("unsloth/Qwen3.6-27B-GGUF")]
    [DataRow("unsloth/Qwen3.6-27B-imatrix-GGUF")]
    [DataRow("mradermacher/Qwen3.6-27B-i1-GGUF")]
    [DataRow("unsloth/Qwen3.6-27B-MTP-GGUF")]
    [DataRow("someone/Qwen3.6-27B-Q4_K_M-GGUF")]
    [DataRow("someone/Qwen3.6-27B-IQ4_NL")]
    [DataRow("someone/Qwen3.6-27B-BF16-GGUF")]
    public void AcceptsQuantizationVocabularyInTheName(string repository)
    {
        var candidate = Artifact(repository, "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).IsAdmitted, repository);
    }

    [TestMethod]
    public void AcceptsAFlattenedBasePathInTheName()
    {
        // bartowski publishes {owner}_{model}-GGUF, so the base owner must be allowed as a fragment.
        var candidate = Artifact(
            "bartowski/Ateron_Gemma-4-Novelist-Eclipse-31B-GGUF",
            "Ateron/Gemma-4-Novelist-Eclipse-31B",
            ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Root("Ateron/Gemma-4-Novelist-Eclipse-31B")).IsAdmitted);
    }

    [TestMethod]
    [DataRow("someone/Qwen3.6-27B-uncensored-GGUF", "uncensored")]
    [DataRow("someone/Qwen3.6-27B-abliterated-GGUF", "abliterated")]
    [DataRow("someone/Qwen3.6-27B-heretic-GGUF", "heretic")]
    [DataRow("someone/Qwen3.6-27B-roleplay-GGUF", "roleplay")]
    public void RejectsBehaviouralModifiersInTheName(string repository, string expected)
    {
        var candidate = Artifact(repository, "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B"));

        Assert.AreEqual(AdmissionRejection.NameNotMinimalExtension, result.Rejection);
        StringAssert.Contains(result.Detail, expected);
    }

    [TestMethod]
    public void RejectsANameUnrelatedToItsDeclaredBase()
    {
        var candidate = Artifact("someone/TotallyDifferent-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.AreEqual(
            AdmissionRejection.NameNotMinimalExtension,
            Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    public void HonoursTheExceptionTable()
    {
        var filter = new ModelAdmissionFilter(["unsloth/Qwen3.6-27B-GGUF"]);
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.AreEqual(
            AdmissionRejection.Excluded,
            filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    public void AdmitsWhenTheBaseCannotBeResolved()
    {
        // An unreachable base yields a chain of one, which cannot contradict itself; the remaining
        // rules still apply, so a well-formed candidate is not silently rejected by a network fault.
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Root("Qwen/Qwen3.6-27B")).IsAdmitted);
    }

    [TestMethod]
    public void KeepsWorkingForAModelThatDoesNotExistYet()
    {
        // The property that makes the rules worth having: no entry anywhere mentions Qwen 3.7.
        var candidate = Artifact("unsloth/Qwen3.7-27B-GGUF", "Qwen/Qwen3.7-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Root("Qwen/Qwen3.7-27B")).IsAdmitted);
    }

    [TestMethod]
    [DataRow("Qwen/Qwen3.6-27B", "qwen3.6-27b")]
    [DataRow("google/gemma-4-12B-it", "gemma-4-12b-it")]
    [DataRow("openai/gpt-oss-20b", "gpt-oss-20b")]
    [DataRow("Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3-coder-30b-a3b-instruct")]
    public void DerivesTheAliasFromTheBaseModelsOwnName(string baseModel, string expected) =>
        Assert.AreEqual(expected, ModelAdmissionFilter.DeriveAlias(baseModel));

    [TestMethod]
    public void RefusesAnAliasThatWouldNotSurviveAUrlOrAReference()
    {
        // A slash makes a model id unfetchable from /v1/models/{id} (ollama #13715) and a colon
        // would be read as a tag separator.
        Assert.IsNull(ModelAdmissionFilter.DeriveAlias("owner/name:with:colons"));
    }

    [TestMethod]
    public void PrefersThePublishersOwnGgufRelease()
    {
        var first = ModelAdmissionFilter.RankForAlias(
            "Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF",
            1,
            "Qwen/Qwen3-VL-30B-A3B-Instruct");

        var second = ModelAdmissionFilter.RankForAlias(
            "unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF",
            1_000_000,
            "Qwen/Qwen3-VL-30B-A3B-Instruct");

        Assert.IsTrue(first.CompareTo(second) < 0, "the model's own publisher should win");
    }

    [TestMethod]
    public void PrefersThePlainModelOverAVariantWithMoreDownloads()
    {
        // Measured on the first real crawl: the MTP build had 3,012,575 downloads against 750,162
        // for the plain one, and won. Somebody typing the model's name means the model.
        var plain = ModelAdmissionFilter.RankForAlias("unsloth/Qwen3.6-27B-GGUF", 750_162, "Qwen/Qwen3.6-27B");
        var variant = ModelAdmissionFilter.RankForAlias("unsloth/Qwen3.6-27B-MTP-GGUF", 3_012_575, "Qwen/Qwen3.6-27B");

        Assert.IsTrue(plain.CompareTo(variant) < 0, "the plain repository should win");
    }

    [TestMethod]
    public void RanksByDownloadsWithinTheSameTier()
    {
        var popular = ModelAdmissionFilter.RankForAlias("someone/Qwen3.6-27B-GGUF", 900, "Qwen/Qwen3.6-27B");
        var obscure = ModelAdmissionFilter.RankForAlias("another/Qwen3.6-27B-GGUF", 100, "Qwen/Qwen3.6-27B");

        Assert.IsTrue(popular.CompareTo(obscure) < 0);
    }

    [TestMethod]
    public void OrdersEqualCandidatesByName()
    {
        // A total order, so the published index is reproducible and therefore diffable.
        var a = ModelAdmissionFilter.RankForAlias("aaa/Qwen3.6-27B-GGUF", 100, "Qwen/Qwen3.6-27B");
        var b = ModelAdmissionFilter.RankForAlias("bbb/Qwen3.6-27B-GGUF", 100, "Qwen/Qwen3.6-27B");

        Assert.IsTrue(a.CompareTo(b) < 0);
    }
}
