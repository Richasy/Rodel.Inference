// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelNotFoundAdviceTests
{
    [TestMethod]
    public void DescribeHowToGet_AdvisesPullingAQualifiedReference()
    {
        Assert.AreEqual(
            "Pull it first with: rin pull hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0",
            ModelLocator.DescribeHowToGet("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0"));
    }

    [TestMethod]
    public void DescribeHowToGet_NeverAdvisesPullingAShortName()
    {
        // The whole point of this helper. Every one of these messages used to interpolate the name
        // the caller sent, so a short name produced `rin pull nope` — a command that now refuses,
        // sending the reader from one failure to another.
        foreach (var name in new[] { "nope", "nope:latest", "qwen3.6-27b", "qwen3.6-27b:Q4_K_M" })
        {
            var advice = ModelLocator.DescribeHowToGet(name);

            Assert.IsFalse(
                advice.Contains("rin pull " + name, StringComparison.Ordinal),
                $"'{name}' was advised as a pullable reference.");
            StringAssert.Contains(advice, "rin search");
        }
    }

    [TestMethod]
    public void DescribeHowToGet_SearchesTheNameWithoutItsQuantization()
    {
        // `rin search nope:latest` would look for a quantization tag inside an alias.
        StringAssert.Contains(ModelLocator.DescribeHowToGet("nope:latest"), "rin search nope");
        Assert.IsFalse(
            ModelLocator.DescribeHowToGet("nope:latest").Contains("rin search nope:latest", StringComparison.Ordinal));
    }

    [TestMethod]
    public void DescribeHowToGet_NamesTheFormForSomethingUnparseable()
    {
        StringAssert.Contains(
            ModelLocator.DescribeHowToGet("this:is:not:a:reference"),
            "rin pull hf:owner/repository:QUANT");
    }
}
