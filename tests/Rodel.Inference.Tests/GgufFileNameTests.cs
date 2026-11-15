// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class GgufFileNameTests
{
    [TestMethod]
    [DataRow("Qwen3.6-27B-Q4_K_M.gguf", "Q4_K_M")]
    [DataRow("Qwen3.6-27B-IQ4_NL.gguf", "IQ4_NL")]
    [DataRow("qwen3.6-27b-q8_0.gguf", "q8_0")]
    [DataRow("model-BF16.gguf", "BF16")]
    [DataRow("Qwen3.6-27B-Q4_K_M-00001-of-00003.gguf", "Q4_K_M")]
    [DataRow("nested/path/Qwen3.6-27B-Q6_K.gguf", "Q6_K")]
    public void ReadQuantization_ReadsTheDeclaredQuantization(string path, string expected) =>
        Assert.AreEqual(expected, GgufFileName.ReadQuantization(path));

    [TestMethod]
    public void ReadQuantization_TakesTheLastCandidate()
    {
        // A model's own name can contain something shaped like a quantization; the quantization is
        // conventionally appended last.
        Assert.AreEqual("Q4_K_M", GgufFileName.ReadQuantization("Q3-Coder-7B-Q4_K_M.gguf"));
    }

    [TestMethod]
    public void ReadQuantization_ReturnsNullWhenTheNameDeclaresNone() =>
        Assert.IsNull(GgufFileName.ReadQuantization("model.gguf"));

    [TestMethod]
    public void ReadShard_ReadsIndexCountAndGroup()
    {
        var shard = GgufFileName.ReadShard("Qwen3.6-27B-Q4_K_M-00002-of-00003.gguf");

        Assert.IsNotNull(shard);
        Assert.AreEqual(2, shard.Value.Index);
        Assert.AreEqual(3, shard.Value.Count);
        Assert.AreEqual("Qwen3.6-27B-Q4_K_M", shard.Value.Group);
    }

    [TestMethod]
    public void ReadShard_ReturnsNullForASingleFileModel() =>
        Assert.IsNull(GgufFileName.ReadShard("Qwen3.6-27B-Q4_K_M.gguf"));

    [TestMethod]
    public void IsTrailingShard_AcceptsTheFirstShardAndRejectsTheRest()
    {
        // Only the first shard carries the metadata; handing back any other gives the caller the
        // middle of a model, which fails deep in the header and reads like corruption.
        Assert.IsFalse(GgufFileName.IsTrailingShard("model-Q4_K_M-00001-of-00003.gguf"));
        Assert.IsTrue(GgufFileName.IsTrailingShard("model-Q4_K_M-00002-of-00003.gguf"));
        Assert.IsTrue(GgufFileName.IsTrailingShard("model-Q4_K_M-00003-of-00003.gguf"));
    }

    [TestMethod]
    public void IsTrailingShard_IsNotFooledByAnUnpaddedNumber()
    {
        // The upstream convention is five digits; anything else is part of the model's name.
        Assert.IsFalse(GgufFileName.IsTrailingShard("model-2-of-3.gguf"));
    }
}
