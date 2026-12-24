// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins how a model's sliding-window layout is read, and what one token then costs.
/// </summary>
/// <remarks>
/// The fixtures here are real headers. <c>gemma-4-12B</c> was dumped from a local file with
/// <c>--log-verbosity 4</c>; <c>gemma-3-4b-it</c> and <c>gemma-2-2b-it</c> were read from the first
/// 16 MB of the published GGUFs. This repository has twice shipped a green test over invented
/// metadata, and the whole point of the table below is that it describes files nobody here wrote.
/// </remarks>
[TestClass]
public sealed class SwaLayoutTests
{
    private static ModelInfo Describe(GgufBuilder builder)
    {
        using var stream = builder.Stream();
        return GgufModelInspector.Describe(GgufMetadata.Read(stream), 1024);
    }

    /// <summary>The header of <c>gemma-4-12B</c>, as a real load reports it.</summary>
    /// <remarks>
    /// The pattern is published as an explicit per-block array, and the head count varies with it:
    /// one KV head on the full-attention blocks, eight on the sliding ones. Reading a single head
    /// count charges the expensive blocks eight times over.
    /// </remarks>
    private static GgufBuilder Gemma4()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "gemma4");
        builder.UInt32Value("general.file_type", 15);
        builder.UInt32Value("gemma4.block_count", 48);
        builder.UInt32Value("gemma4.context_length", 262144);
        builder.UInt32Value("gemma4.embedding_length", 3840);
        builder.UInt32Value("gemma4.attention.head_count", 16);
        builder.UInt32Array(
            "gemma4.attention.head_count_kv",
            [.. Enumerable.Range(0, 48).Select(i => (i + 1) % 6 == 0 ? 1u : 8u)]);
        builder.UInt32Value("gemma4.attention.key_length", 512);
        builder.UInt32Value("gemma4.attention.value_length", 512);
        builder.UInt32Value("gemma4.attention.key_length_swa", 256);
        builder.UInt32Value("gemma4.attention.value_length_swa", 256);
        builder.UInt32Value("gemma4.attention.sliding_window", 1024);
        builder.BoolArray(
            "gemma4.attention.sliding_window_pattern",
            [.. Enumerable.Range(0, 48).Select(i => (i + 1) % 6 != 0)]);
        return builder;
    }

    [TestMethod]
    public void Describe_ReadsAnExplicitPerBlockPattern()
    {
        var info = Describe(Gemma4());

        Assert.AreEqual(48, info.BlockCount);
        Assert.AreEqual(48, info.AttentionLayerCount);
        Assert.AreEqual(40, info.SlidingLayerCount);
        Assert.AreEqual(1024, info.SlidingWindow);
        Assert.IsTrue(info.HasSlidingWindow);
    }

    [TestMethod]
    public void Describe_SumsEachCachePerBlockRatherThanFromASingleHeadCount()
    {
        // The two sums that reproduce the measured buffers exactly:
        //   8 x 1 x (512+512) x 32768 x 2 =  512.00 MiB
        //  40 x 8 x (256+256) x  4608 x 2 = 1440.00 MiB
        var info = Describe(Gemma4());

        Assert.AreEqual(8UL * 1 * (512 + 512), info.KvElementsPerToken);
        Assert.AreEqual(40UL * 8 * (256 + 256), info.SwaKvElementsPerToken);
    }

    [TestMethod]
    public void Describe_UsesTheCompiledPeriodWhenTheFileCarriesNoPattern()
    {
        // Measured on the published `ggml-org/gemma-3-4b-it-GGUF`: it carries
        // `attention.sliding_window = 1024` and **no pattern key at all**, so the layout comes
        // entirely from llama.cpp's `swa_period = 6` (src/models/gemma3.cpp). Reading only what the
        // file states would leave the whole Gemma family over-estimated.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "gemma3");
        builder.UInt32Value("gemma3.block_count", 34);
        builder.UInt32Value("gemma3.context_length", 131072);
        builder.UInt32Value("gemma3.embedding_length", 2560);
        builder.UInt32Value("gemma3.attention.head_count", 8);
        builder.UInt32Value("gemma3.attention.head_count_kv", 4);
        builder.UInt32Value("gemma3.attention.key_length", 256);
        builder.UInt32Value("gemma3.attention.value_length", 256);
        builder.UInt32Value("gemma3.attention.sliding_window", 1024);

        var info = Describe(builder);

        // is_swa[il] = il % 6 < 5, so the full-attention blocks are 5, 11, 17, 23, 29.
        Assert.AreEqual(29, info.SlidingLayerCount);
        Assert.AreEqual(1024, info.SlidingWindow);
        Assert.AreEqual(5UL * 4 * (256 + 256), info.KvElementsPerToken);
        Assert.AreEqual(29UL * 4 * (256 + 256), info.SwaKvElementsPerToken);
    }

    [TestMethod]
    public void Describe_AssumesAWindowForTheArchitecturesWhoseLoaderDoes()
    {
        // gemma2.cpp sets n_swa = 4096 before reading the key as optional. The published
        // `bartowski/gemma-2-2b-it-GGUF` does carry 4096, which is why this matches either way —
        // but a file that omitted it would still slide, and reading zero would not.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "gemma2");
        builder.UInt32Value("gemma2.block_count", 26);
        builder.UInt32Value("gemma2.context_length", 8192);
        builder.UInt32Value("gemma2.embedding_length", 2304);
        builder.UInt32Value("gemma2.attention.head_count", 8);
        builder.UInt32Value("gemma2.attention.head_count_kv", 4);
        builder.UInt32Value("gemma2.attention.key_length", 256);
        builder.UInt32Value("gemma2.attention.value_length", 256);

        var info = Describe(builder);

        // swa_period = 2, so every other block slides.
        Assert.AreEqual(4096, info.SlidingWindow);
        Assert.AreEqual(13, info.SlidingLayerCount);
    }

    [TestMethod]
    public void Describe_TreatsAnArchitectureItDoesNotKnowAsHavingNoSlidingBlocks()
    {
        // The safe direction, and the same answer this project gave before any of this existed: an
        // architecture absent from the table over-estimates rather than under-estimating into an
        // out-of-memory failure. It is the rule ADR 0030 D4 already set for hybrid models.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "some-future-arch");
        builder.UInt32Value("some-future-arch.block_count", 32);
        builder.UInt32Value("some-future-arch.context_length", 8192);
        builder.UInt32Value("some-future-arch.embedding_length", 4096);
        builder.UInt32Value("some-future-arch.attention.head_count", 32);
        builder.UInt32Value("some-future-arch.attention.head_count_kv", 8);
        builder.UInt32Value("some-future-arch.attention.sliding_window", 1024);

        var info = Describe(builder);

        Assert.AreEqual(0, info.SlidingLayerCount);
        Assert.AreEqual(0UL, info.SwaKvElementsPerToken);
        Assert.IsFalse(info.HasSlidingWindow);
    }

    [TestMethod]
    public void Describe_IgnoresASlidingWindowPhiDeclaresButDoesNotUse()
    {
        // phi3.cpp forces swa_type = NONE and n_swa = 0 above a comment saying the conversion
        // scripts populate the key wrongly. Believing the file here would under-estimate a model
        // that really does hold a full cache on every block.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "phi3");
        builder.UInt32Value("phi3.block_count", 32);
        builder.UInt32Value("phi3.context_length", 131072);
        builder.UInt32Value("phi3.embedding_length", 3072);
        builder.UInt32Value("phi3.attention.head_count", 32);
        builder.UInt32Value("phi3.attention.head_count_kv", 32);
        builder.UInt32Value("phi3.attention.sliding_window", 2047);

        var info = Describe(builder);

        Assert.AreEqual(0, info.SlidingLayerCount);
        Assert.IsFalse(info.HasSlidingWindow);
    }

    [TestMethod]
    public void Describe_LeavesAnOrdinaryTransformerUntouched()
    {
        var info = Describe(GgufBuilder.Model("qwen3"));

        Assert.AreEqual(0, info.SlidingLayerCount);
        Assert.AreEqual(0, info.SlidingWindow);
        Assert.AreEqual(0UL, info.SwaKvElementsPerToken);
        Assert.AreEqual(
            (ulong)info.AttentionLayerCount * (ulong)info.HeadCountKv
                * (ulong)(info.KeyLength + info.ValueLength),
            info.KvElementsPerToken);
    }
}
