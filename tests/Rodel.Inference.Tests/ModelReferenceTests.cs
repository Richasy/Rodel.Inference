// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelReferenceTests
{
    [TestMethod]
    [DataRow("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL", ModelSourceId.HuggingFace, "unsloth/Qwen3.6-27B-GGUF", "IQ4_NL")]
    [DataRow("ms:unsloth/Qwen3.6-27B-GGUF:Q4_K_M", ModelSourceId.ModelScope, "unsloth/Qwen3.6-27B-GGUF", "Q4_K_M")]
    [DataRow("hf:ggml-org/Qwen3.6-27B-GGUF", ModelSourceId.HuggingFace, "ggml-org/Qwen3.6-27B-GGUF", null)]
    [DataRow("unsloth/Qwen3.6-27B-GGUF:IQ4_NL", ModelSourceId.Auto, "unsloth/Qwen3.6-27B-GGUF", "IQ4_NL")]
    [DataRow("qwen3.6:27b", ModelSourceId.Auto, "qwen3.6", "27b")]
    [DataRow("qwen3.6", ModelSourceId.Auto, "qwen3.6", null)]
    public void Parse_ReadsSourceNameAndTag(string input, ModelSourceId source, string name, string? tag)
    {
        var reference = ModelReference.Parse(input);

        Assert.AreEqual(source, reference.Source);
        Assert.AreEqual(name, reference.Name);
        Assert.AreEqual(tag, reference.Tag);
    }

    [TestMethod]
    public void Parse_TreatsADottedAliasAsANameNotASource()
    {
        // "qwen3.6" must not be mistaken for a source prefix just because a colon follows it;
        // only the two known prefixes are sources.
        var reference = ModelReference.Parse("qwen3.6:27b");

        Assert.AreEqual(ModelSourceId.Auto, reference.Source);
        Assert.IsFalse(reference.IsQualified);
    }

    [TestMethod]
    public void IsQualified_DistinguishesARepositoryFromAnAlias()
    {
        Assert.IsTrue(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF").IsQualified);
        Assert.IsFalse(ModelReference.Parse("qwen3.6:27b").IsQualified);
    }

    [TestMethod]
    [DataRow("")]
    [DataRow("   ")]
    [DataRow("hf:owner/repo:quant:extra")]
    [DataRow("hf::quant")]
    [DataRow("owner/repo/extra")]
    [DataRow("hf:owner/repo:")]
    [DataRow("hf:owner/repo:cuda/variant")]
    [DataRow(@"hf:owner/repo:cuda\variant")]
    [DataRow("hf:/bad")]
    [DataRow("hf:bad/")]
    [DataRow("hf:/")]
    [DataRow("hf:./repo")]
    [DataRow("hf:../repo")]
    [DataRow("hf:owner/.")]
    [DataRow("hf:owner/..")]
    [DataRow("hf:owner/repo:.")]
    [DataRow("hf:owner/repo:..")]
    [DataRow(@"hf:owner\repo")]
    [DataRow("hf: owner/repo")]
    [DataRow("hf:owner/repo: quant")]
    [DataRow("hf:owner/repo:bad*tag")]
    public void TryParse_RejectsMalformedReferences(string input)
    {
        Assert.IsFalse(ModelReference.TryParse(input, out _));
        Assert.ThrowsExactly<FormatException>(() => ModelReference.Parse(input));
    }

    [TestMethod]
    [DataRow("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL")]
    [DataRow("ms:unsloth/Qwen3.6-27B-GGUF")]
    [DataRow("qwen3.6:27b")]
    [DataRow("qwen3.6")]
    public void ToString_RoundTrips(string input)
    {
        Assert.AreEqual(input, ModelReference.Parse(input).ToString());
    }

    [TestMethod]
    public void Parse_ThrowsOnMalformedInput()
    {
        Assert.Throws<FormatException>(() => ModelReference.Parse("hf:a:b:c:d"));
    }
}
