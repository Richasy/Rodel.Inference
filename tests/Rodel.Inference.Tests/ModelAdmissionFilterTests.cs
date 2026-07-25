using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Admission is tested against the real repositories observed on 2026-07-25, so the rules are
/// pinned to the population they have to separate rather than to invented examples.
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

    private static ModelArtifact Terminal(string repository) =>
        Artifact(repository, null, ModelRelation.None);

    [TestMethod]
    public void AdmitsAFaithfulQuantizationOfATerminalModel()
    {
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B"));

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

        Assert.IsTrue(Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B")).IsAdmitted);
    }

    [TestMethod]
    public void RejectsAQuantizationOfSomebodyElsesFineTune()
    {
        // The decisive rule: bottlecapai quantized a derivative, not an upstream original.
        var candidate = Artifact(
            "bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF",
            "bottlecapai/ThinkingCap-Qwen3.6-27B",
            ModelRelation.Quantized);

        var derivedBase = Artifact(
            "bottlecapai/ThinkingCap-Qwen3.6-27B",
            "Qwen/Qwen3.6-27B",
            ModelRelation.FineTune,
            withModelFile: false);

        var result = Filter.Evaluate(candidate, derivedBase);

        Assert.AreEqual(AdmissionRejection.BaseIsDerived, result.Rejection);
    }

    [TestMethod]
    public void RejectsAFineTuneOfATerminalModel()
    {
        var candidate = Artifact("someone/Qwen3.6-27B-tuned", "Qwen/Qwen3.6-27B", ModelRelation.FineTune);

        var result = Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B"));

        Assert.AreEqual(AdmissionRejection.NotAQuantization, result.Rejection);
    }

    [TestMethod]
    public void RejectsAMerge()
    {
        var candidate = Artifact("DavidAU/Qwen3.6-27B-Fable-Fusion-711", "Qwen/Qwen3.6-27B", ModelRelation.Merge);

        Assert.AreEqual(AdmissionRejection.NotAQuantization, Filter.Evaluate(candidate, null).Rejection);
    }

    [TestMethod]
    public void RejectsAnAbliteratedModelThatDeclaresATerminalBase()
    {
        // The one case the terminal-base rule misses: this really does declare Qwen/Qwen3.6-35B-A3B
        // and claims to be a quantization, but the name reveals behavioural modification.
        var candidate = Artifact(
            "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
            "Qwen/Qwen3.6-35B-A3B",
            ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-35B-A3B"));

        Assert.AreEqual(AdmissionRejection.NameNotMinimalExtension, result.Rejection);
        StringAssert.Contains(result.Detail, "Uncensored");
    }

    [TestMethod]
    public void RejectsAnOriginalModel()
    {
        // An original is not a recommendation candidate: it ships no GGUF quantization to run.
        var result = Filter.Evaluate(Terminal("Qwen/Qwen3.6-27B"), null);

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

        Assert.AreEqual(AdmissionRejection.NoModelFile, Filter.Evaluate(candidate, null).Rejection);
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

        Assert.AreEqual(AdmissionRejection.NoModelFile, Filter.Evaluate(candidate, null).Rejection);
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

        Assert.IsTrue(Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B")).IsAdmitted, repository);
    }

    [TestMethod]
    public void AcceptsAFlattenedBasePathInTheName()
    {
        // bartowski publishes {owner}_{model}-GGUF, so the base owner must be allowed as a fragment.
        var candidate = Artifact(
            "bartowski/Ateron_Gemma-4-Novelist-Eclipse-31B-GGUF",
            "Ateron/Gemma-4-Novelist-Eclipse-31B",
            ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Terminal("Ateron/Gemma-4-Novelist-Eclipse-31B")).IsAdmitted);
    }

    [TestMethod]
    [DataRow("someone/Qwen3.6-27B-uncensored-GGUF", "uncensored")]
    [DataRow("someone/Qwen3.6-27B-abliterated-GGUF", "abliterated")]
    [DataRow("someone/Qwen3.6-27B-heretic-GGUF", "heretic")]
    [DataRow("someone/Qwen3.6-27B-roleplay-GGUF", "roleplay")]
    public void RejectsBehaviouralModifiersInTheName(string repository, string expected)
    {
        var candidate = Artifact(repository, "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        var result = Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B"));

        Assert.AreEqual(AdmissionRejection.NameNotMinimalExtension, result.Rejection);
        StringAssert.Contains(result.Detail, expected);
    }

    [TestMethod]
    public void RejectsANameUnrelatedToItsDeclaredBase()
    {
        var candidate = Artifact("someone/TotallyDifferent-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.AreEqual(
            AdmissionRejection.NameNotMinimalExtension,
            Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    public void HonoursTheExceptionTable()
    {
        var filter = new ModelAdmissionFilter(["unsloth/Qwen3.6-27B-GGUF"]);
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.AreEqual(AdmissionRejection.Excluded, filter.Evaluate(candidate, Terminal("Qwen/Qwen3.6-27B")).Rejection);
    }

    [TestMethod]
    public void AdmitsWhenTheBaseCannotBeResolved()
    {
        // An unreachable base must not silently reject an otherwise well-formed candidate; the
        // remaining rules still apply.
        var candidate = Artifact("unsloth/Qwen3.6-27B-GGUF", "Qwen/Qwen3.6-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, null).IsAdmitted);
    }

    [TestMethod]
    public void KeepsWorkingForAModelThatDoesNotExistYet()
    {
        // The property that makes the rules worth having: no entry anywhere mentions Qwen 3.7.
        var candidate = Artifact("unsloth/Qwen3.7-27B-GGUF", "Qwen/Qwen3.7-27B", ModelRelation.Quantized);

        Assert.IsTrue(Filter.Evaluate(candidate, Terminal("Qwen/Qwen3.7-27B")).IsAdmitted);
    }
}
