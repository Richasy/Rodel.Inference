// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class GgufModelInspectorTests
{
    private static ModelInfo Describe(GgufBuilder builder, ProjectorCapabilities projector = default)
    {
        using var stream = builder.Stream();
        return GgufModelInspector.Describe(GgufMetadata.Read(stream), 1024, projector);
    }

    private static ProjectorCapabilities Projector(GgufBuilder builder)
    {
        using var stream = builder.Stream();
        return GgufProjector.Describe(GgufMetadata.Read(stream));
    }

    [TestMethod]
    public void Describe_ReadsTheHyperparametersTheEstimatorNeeds()
    {
        var info = Describe(GgufBuilder.Model("qwen3"));

        Assert.AreEqual("qwen3", info.Architecture);
        Assert.AreEqual(32, info.BlockCount);
        Assert.AreEqual(4096, info.EmbeddingLength);
        Assert.AreEqual(8, info.HeadCountKv);
        Assert.AreEqual(8192, info.TrainedContextLength);
    }

    [TestMethod]
    public void Describe_DerivesHeadWidthsFromTheEmbeddingWhenTheyAreNotDeclared()
    {
        // Most models omit key_length and value_length. Defaulting them to zero would silently
        // predict a KV cache of nothing at all.
        var info = Describe(GgufBuilder.Model());

        Assert.AreEqual(128, info.KeyLength);
        Assert.AreEqual(128, info.ValueLength);
    }

    [TestMethod]
    public void Describe_PrefersDeclaredHeadWidths()
    {
        var builder = GgufBuilder.Model("deepseek2");
        builder.UInt32Value("deepseek2.attention.key_length", 192);
        builder.UInt32Value("deepseek2.attention.value_length", 128);

        var info = Describe(builder);

        Assert.AreEqual(192, info.KeyLength);
        Assert.AreEqual(128, info.ValueLength);
    }

    [TestMethod]
    public void Describe_TreatsAModelWithoutGroupedQueryAsMultiHead()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.UInt32Value("llama.block_count", 32);
        builder.UInt32Value("llama.embedding_length", 4096);
        builder.UInt32Value("llama.context_length", 4096);
        builder.UInt32Value("llama.attention.head_count", 32);

        var info = Describe(builder);

        Assert.AreEqual(32, info.HeadCountKv);
    }

    [TestMethod]
    public void Describe_ChargesEveryBlockAKvCacheForAnOrdinaryTransformer()
    {
        var info = Describe(GgufBuilder.Model("qwen3"));

        Assert.AreEqual(info.BlockCount, info.AttentionLayerCount);
        Assert.AreEqual(0UL, info.RecurrentStateBytes);
        Assert.IsFalse(info.IsHybrid);
    }

    [TestMethod]
    public void Describe_ReadsAFullyRecurrentMambaFromRealMetadata()
    {
        // Every value is from QuantFactory/mamba-130m-hf-GGUF Q4_K_M. Its converter writes
        // head_count = 0 deliberately: there is no attention cache, only a fixed F32 state.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "mamba");
        builder.UInt32Value("general.file_type", 15);
        builder.UInt32Value("mamba.context_length", 1048576);
        builder.UInt32Value("mamba.embedding_length", 768);
        builder.UInt32Value("mamba.attention.head_count", 0);
        builder.UInt32Value("mamba.block_count", 24);
        builder.UInt32Value("mamba.ssm.conv_kernel", 4);
        builder.UInt32Value("mamba.ssm.inner_size", 1536);
        builder.UInt32Value("mamba.ssm.state_size", 16);
        builder.UInt32Value("mamba.ssm.time_step_rank", 48);

        var info = Describe(builder);

        Assert.AreEqual(0, info.AttentionLayerCount);
        Assert.AreEqual(0UL, info.KvElementsPerToken);
        Assert.AreEqual(0, info.HeadCountKv);
        Assert.AreEqual((4608UL + 24576) * 24 * sizeof(float), info.RecurrentStateBytes);
        Assert.IsFalse(info.IsHybrid);
        Assert.AreEqual("24 layers, recurrent state only", MemoryView.Layers(info));
    }

    [TestMethod]
    public void Describe_ReadsAFullyRecurrentRwkvFromRealMetadata()
    {
        // Every value is from Mungert/rwkv7-0.1B-g1-GGUF Q4_0. token_shift_count is absent, so
        // llama.cpp uses its declared default of two when it sizes the R state.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "rwkv7");
        builder.UInt32Value("general.file_type", 2);
        builder.UInt32Value("rwkv7.context_length", 1048576);
        builder.UInt32Value("rwkv7.embedding_length", 768);
        builder.UInt32Value("rwkv7.block_count", 12);
        builder.UInt32Value("rwkv7.wkv.head_size", 64);
        builder.UInt32Value("rwkv7.attention.head_count", 0);

        var info = Describe(builder);

        Assert.AreEqual(0, info.AttentionLayerCount);
        Assert.AreEqual(0UL, info.KvElementsPerToken);
        Assert.AreEqual((1536UL + 49152) * 12 * sizeof(float), info.RecurrentStateBytes);
        Assert.IsFalse(info.IsHybrid);
    }

    [TestMethod]
    [DataRow("mamba")]
    [DataRow("mamba2")]
    [DataRow("rwkv6")]
    [DataRow("rwkv6qwen2")]
    [DataRow("rwkv7")]
    [DataRow("arwkv7")]
    public void Describe_RecognizesEveryArchitectureLlamaCppMarksFullyRecurrent(string architecture)
    {
        var builder = FullyRecurrent(architecture);

        var info = Describe(builder);

        Assert.AreEqual(0, info.AttentionLayerCount);
        Assert.IsGreaterThan(0UL, info.RecurrentStateBytes);
    }

    [TestMethod]
    public void Describe_RejectsAFullyRecurrentModelWithNoStateGeometry()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "mamba");
        builder.UInt32Value("mamba.context_length", 1048576);
        builder.UInt32Value("mamba.embedding_length", 768);
        builder.UInt32Value("mamba.attention.head_count", 0);
        builder.UInt32Value("mamba.block_count", 24);

        var error = Assert.ThrowsExactly<GgufFormatException>(() => Describe(builder));

        StringAssert.Contains(error.Message, "ssm.conv_kernel");
    }

    [TestMethod]
    public void Describe_ReadsTheHybridSplitFromAMeasuredModelsMetadata()
    {
        // Every key here was read out of a real file: unsloth/Qwen3.5-9B-GGUF Q4_K_M, dumped by
        // loading it with llama-server --log-verbosity 4. Inventing the metadata is how this
        // repository has twice written a test that only tested its own fixture.
        var info = Describe(Qwen35());

        Assert.AreEqual(32, info.BlockCount);

        // llama.cpp fills is_recr_impl[i] = (i + 1) % interval != 0 (models/qwen35.cpp), so blocks
        // 3, 7, ... 31 attend: eight of thirty-two.
        Assert.AreEqual(8, info.AttentionLayerCount);
        Assert.IsTrue(info.IsHybrid);
    }

    [TestMethod]
    public void Describe_SizesTheRecurrentStateFromTheSsmHyperparameters()
    {
        // n_embd_r = (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
        //          = 3 * (4096 + 2 * 16 * 128) = 24576
        // n_embd_s = ssm_d_state * ssm_d_inner = 128 * 4096 = 524288
        // and the state is f32 across the 24 blocks that are not attending, for one sequence.
        var info = Describe(Qwen35());

        Assert.AreEqual((24576UL + 524288) * 24 * sizeof(float), info.RecurrentStateBytes);
    }

    [TestMethod]
    public void Describe_PrefersAnExplicitRecurrentLayerBitmapOverTheInterval()
    {
        // llama.cpp reads attention.recurrent_layers first and only falls back to the interval when
        // it is absent (models/qwen35.cpp: get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, ...)),
        // loading it straight into is_recr_impl — so a true entry marks a recurrent block. No
        // published file has been seen carrying it; the tiers below it are what real files use.
        var builder = Qwen35();
        builder.BoolArray(
            "qwen35.attention.recurrent_layers",
            [.. Enumerable.Range(0, 32).Select(i => i % 2 != 0)]);

        var info = Describe(builder);

        Assert.AreEqual(16, info.AttentionLayerCount);
    }

    [TestMethod]
    public void Describe_ReadsZeroKvHeadsInAPerBlockArrayAsRecurrent()
    {
        // How granitehybrid, jamba, nemotron_h, plamo2 and lfm2 spell the same split: a per-block
        // head_count_kv whose zeros are the blocks holding a recurrent state instead of a cache.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "granitehybrid");
        builder.UInt32Value("granitehybrid.block_count", 8);
        builder.UInt32Value("granitehybrid.embedding_length", 4096);
        builder.UInt32Value("granitehybrid.context_length", 8192);
        builder.UInt32Value("granitehybrid.attention.head_count", 32);
        builder.UInt32Array("granitehybrid.attention.head_count_kv", 0, 0, 0, 8, 0, 0, 0, 8);

        var info = Describe(builder);

        Assert.AreEqual(2, info.AttentionLayerCount);

        // And the width still comes from the maximum, because the zeros describe which blocks have
        // a cache and never how wide the ones that do are.
        Assert.AreEqual(8, info.HeadCountKv);

        // Blocks 3 and 7 each have 8 KV heads with key_length=128, value_length=128:
        // 2 * 8 * (128 + 128) = 4096 elements/token -> 4096 * 8192 * 2 (F16) = 64 MiB exact.
        Assert.AreEqual(4096UL, info.KvElementsPerToken);
        Assert.AreEqual(
            64UL * 1024 * 1024,
            LlamaCppMemoryEstimator.KvCacheBytes(info, new ModelLoadOptions(), 8192));
    }

    [TestMethod]
    public void Describe_IntersectsPerBlockHybridMaskWithSlidingWindowLayout()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "granitehybrid");
        builder.UInt32Value("granitehybrid.block_count", 8);
        builder.UInt32Value("granitehybrid.embedding_length", 4096);
        builder.UInt32Value("granitehybrid.context_length", 8192);
        builder.UInt32Value("granitehybrid.attention.head_count", 32);
        builder.UInt32Array("granitehybrid.attention.head_count_kv", 0, 0, 0, 8, 0, 0, 0, 4);
        builder.UInt32Value("granitehybrid.attention.sliding_window", 1024);
        builder.BoolArray("granitehybrid.attention.sliding_window_pattern", true, true, true, true, true, true, true, false);

        var info = Describe(builder);

        // Block 3 attends + slides (8 heads * 256 = 2048); block 7 attends + full (4 heads * 256 = 1024).
        Assert.AreEqual(2, info.AttentionLayerCount);
        Assert.AreEqual(1, info.SlidingLayerCount);
        Assert.AreEqual(1024UL, info.KvElementsPerToken);
        Assert.AreEqual(2048UL, info.SwaKvElementsPerToken);
    }

    [TestMethod]
    public void Describe_RejectsInvalidOrExcessiveBlockCountBeforeAllocatingArrays()
    {
        foreach (var badCount in new long[] { 0, -5, 100_000, (1L << 32) + 1 })
        {
            var builder = new GgufBuilder();
            builder.String("general.architecture", "llama");
            builder.Int64Value("llama.block_count", badCount);
            builder.UInt32Value("llama.embedding_length", 4096);
            builder.UInt32Value("llama.context_length", 8192);
            builder.UInt32Value("llama.attention.head_count", 32);
            builder.UInt32Value("llama.attention.head_count_kv", 8);

            var error = Assert.ThrowsExactly<GgufFormatException>(() => Describe(builder));
            StringAssert.Contains(error.Message, "block_count");
        }
    }

    [TestMethod]
    public void Describe_RejectsOverflowingOrNegativeRecurrentStateArithmetic()
    {
        var overflow = Qwen35();
        overflow.Int64Value("qwen35.ssm.inner_size", 1_000_000_000);
        overflow.Int64Value("qwen35.ssm.state_size", 1_000_000_000);
        var overflowError = Assert.ThrowsExactly<GgufFormatException>(() => Describe(overflow));
        StringAssert.Contains(overflowError.Message, "overflow");

        var negative = Qwen35();
        negative.Int32Value("qwen35.ssm.group_count", -4);
        var negativeError = Assert.ThrowsExactly<GgufFormatException>(() => Describe(negative));
        StringAssert.Contains(negativeError.Message, "negative");
    }

    [TestMethod]
    public void Describe_AssumesTheQwenIntervalWhenTheKeyIsAbsent()
    {
        // Upstream writes `uint32_t full_attn_interval = 4;` and only then reads the key as
        // optional (models/qwen35.cpp), so a qwen35 file that omits it is still hybrid. Reading
        // absence as "ordinary transformer" put such a model back at four times its real cache.
        var info = Describe(Qwen35(interval: null));

        Assert.AreEqual(8, info.AttentionLayerCount);
        Assert.AreEqual(Describe(Qwen35()).AttentionLayerCount, info.AttentionLayerCount);
    }

    [TestMethod]
    public void Describe_TreatsMultiTokenPredictionBlocksAsDenseAttention()
    {
        // A NextN/MTP block is appended past the effective stack and attends: upstream guards the
        // recurrent test with i < n_layer(), where n_layer() is block_count - nextn_predict_layers
        // (llama-hparams.cpp). Counting the appended block by the interval alone loses a whole
        // attention block's cache — a gigabyte on this model at its trained context.
        var info = Describe(Qwen35(blockCount: 33, nextn: 1));

        Assert.AreEqual(33, info.BlockCount);
        Assert.AreEqual(9, info.AttentionLayerCount);
    }

    [TestMethod]
    public void Describe_IgnoresAPerBlockArrayThatDoesNotCoverEveryBlock()
    {
        // An array shorter than the block count says nothing about the blocks it omits, and
        // treating the missing entries as recurrent would invent a cache reduction. Falling back
        // to "every block caches" is what this project predicted before any of this existed.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "granitehybrid");
        builder.UInt32Value("granitehybrid.block_count", 8);
        builder.UInt32Value("granitehybrid.embedding_length", 4096);
        builder.UInt32Value("granitehybrid.context_length", 8192);
        builder.UInt32Value("granitehybrid.attention.head_count", 32);
        builder.UInt32Array("granitehybrid.attention.head_count_kv", 0, 0, 0, 8);

        var info = Describe(builder);

        Assert.AreEqual(8, info.AttentionLayerCount);
        Assert.IsFalse(info.IsHybrid);
    }

    [TestMethod]
    public void Describe_DoesNotInventAFullyRecurrentUnknownArchitecture()
    {
        // Only llama.cpp's closed recurrent-architecture set may legitimately have no attention
        // blocks. A contradictory bitmap on anything else falls back to the previous dense estimate
        // rather than admitting a model with neither a KV cache nor a known recurrent state.
        var builder = GgufBuilder.Model("llama");
        builder.BoolArray("llama.attention.recurrent_layers", [.. Enumerable.Repeat(true, 32)]);

        var info = Describe(builder);

        Assert.AreEqual(info.BlockCount, info.AttentionLayerCount);
        Assert.AreNotEqual(0UL, info.KvElementsPerToken);
    }

    /// <summary>
    /// The header of <c>unsloth/Qwen3.5-9B-GGUF</c> Q4_K_M, as a real load reports it.
    /// </summary>
    /// <param name="interval">
    /// The declared full-attention interval, or null to omit the key as a producer may.
    /// </param>
    /// <param name="blockCount">Blocks, raised above 32 only to append MTP blocks.</param>
    /// <param name="nextn">How many of those blocks are multi-token-prediction blocks.</param>
    private static GgufBuilder Qwen35(int? interval = 4, int blockCount = 32, int nextn = 0)
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "qwen35");
        builder.UInt32Value("general.file_type", 15);
        builder.UInt32Value("qwen35.block_count", (uint)blockCount);
        builder.UInt32Value("qwen35.context_length", 262144);
        builder.UInt32Value("qwen35.embedding_length", 4096);
        builder.UInt32Value("qwen35.attention.head_count", 16);
        builder.UInt32Value("qwen35.attention.head_count_kv", 4);
        builder.UInt32Value("qwen35.attention.key_length", 256);
        builder.UInt32Value("qwen35.attention.value_length", 256);
        builder.UInt32Value("qwen35.ssm.conv_kernel", 4);
        builder.UInt32Value("qwen35.ssm.state_size", 128);
        builder.UInt32Value("qwen35.ssm.group_count", 16);
        builder.UInt32Value("qwen35.ssm.time_step_rank", 32);
        builder.UInt32Value("qwen35.ssm.inner_size", 4096);

        if (interval is { } declared)
        {
            builder.UInt32Value("qwen35.full_attention_interval", (uint)declared);
        }

        if (nextn > 0)
        {
            builder.UInt32Value("qwen35.nextn_predict_layers", (uint)nextn);
        }

        return builder;
    }

    private static GgufBuilder FullyRecurrent(string architecture)
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", architecture);
        builder.UInt32Value($"{architecture}.context_length", 1048576);
        builder.UInt32Value($"{architecture}.embedding_length", 768);
        builder.UInt32Value($"{architecture}.block_count", 12);
        builder.UInt32Value($"{architecture}.attention.head_count", 0);

        if (architecture is "mamba" or "mamba2")
        {
            builder.UInt32Value($"{architecture}.ssm.conv_kernel", 4);
            builder.UInt32Value($"{architecture}.ssm.inner_size", 1536);
            builder.UInt32Value($"{architecture}.ssm.state_size", architecture is "mamba2" ? 128u : 16u);
            builder.UInt32Value($"{architecture}.ssm.time_step_rank", 48);
            if (architecture is "mamba2")
            {
                builder.UInt32Value($"{architecture}.ssm.group_count", 1);
            }
        }
        else
        {
            builder.UInt32Value($"{architecture}.wkv.head_size", 64);
            if (architecture is "rwkv6qwen2" or "arwkv7")
            {
                builder.UInt32Value($"{architecture}.token_shift_count", 1);
            }

            if (architecture is "rwkv6qwen2")
            {
                builder.UInt32Value($"{architecture}.attention.head_count_kv", 8);
            }
        }

        return builder;
    }

    [TestMethod]
    public void Describe_RejectsAHyperparameterThatCannotDescribeAModel()
    {
        // Every one of these is multiplied into a memory prediction, so a zero silently produces a
        // model that appears to need no cache at all.
        var builder = GgufBuilder.Model();
        builder.UInt32Value("llama.attention.head_count_kv", 0);

        var error = Assert.ThrowsExactly<GgufFormatException>(() => Describe(builder));

        StringAssert.Contains(error.Message, "head_count_kv");
    }

    [TestMethod]
    public void Describe_RejectsAModelWithNoTrainedContext()
    {
        // Without it there is no default context to price, and zero would predict an empty cache.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.UInt32Value("llama.block_count", 32);
        builder.UInt32Value("llama.embedding_length", 4096);
        builder.UInt32Value("llama.attention.head_count", 32);

        var error = Assert.ThrowsExactly<GgufFormatException>(() => Describe(builder));

        StringAssert.Contains(error.Message, "context_length");
    }

    [TestMethod]
    public void Describe_NamesTheQuantizationFromTheFileType()
    {
        var info = Describe(GgufBuilder.Model());

        Assert.AreEqual("Q4_K_M", info.Quantization);
    }

    [TestMethod]
    [DataRow(0u, "F32")]
    [DataRow(1u, "F16")]
    [DataRow(7u, "Q8_0")]
    [DataRow(14u, "Q4_K_S")]
    [DataRow(15u, "Q4_K_M")]
    [DataRow(18u, "Q6_K")]
    [DataRow(25u, "IQ4_NL")]
    [DataRow(30u, "IQ4_XS")]
    [DataRow(32u, "BF16")]
    public void Describe_MatchesUpstreamFileTypeNumbering(uint fileType, string expected)
    {
        // This is llama_ftype, whose numbering has gaps where upstream removed schemes. An
        // off-by-one here would report every model's quantization as its neighbour, which the CLI
        // and the docs both display. Pinned the way upstream pins its own
        // (ollama/fs/ggml/type_test.go: TestFileTypeStringMatchesLlamaFType).
        var builder = GgufBuilder.Model();
        builder.UInt32Value("general.file_type", fileType);

        Assert.AreEqual(expected, Describe(builder).Quantization);
    }

    [TestMethod]
    public void Describe_LeavesARemovedFileTypeUnnamed()
    {
        // Values upstream retired must not be reused for their neighbours.
        var builder = GgufBuilder.Model();
        builder.UInt32Value("general.file_type", 4);

        Assert.IsNull(Describe(builder).Quantization);
    }

    [TestMethod]
    public void Describe_FallsBackToTheTensorCountForParameters()
    {
        // Third-party quantizations routinely omit general.parameter_count, and the summed tensor
        // shapes are already known by the time it is needed.
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.attn_q.weight", 0, 4096, 4096);

        var info = Describe(builder);

        Assert.AreEqual(4096L * 4096, info.ParameterCount);
    }

    [TestMethod]
    public void Describe_DetectsChatAndToolsFromTheTemplate()
    {
        var builder = GgufBuilder.Model();
        builder.String("tokenizer.chat_template", "{% if tools %}{{ tool_call }}{% endif %}");

        var info = Describe(builder);

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Chat));
        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Tools));
    }

    [TestMethod]
    public void Describe_DetectsReasoningFromTheTemplate()
    {
        var builder = GgufBuilder.Model();
        builder.String("tokenizer.chat_template", "{{ '<think>' }}...{{ '</think>' }}");

        var info = Describe(builder);

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Reasoning));
    }

    [TestMethod]
    public void Describe_DetectsEmbeddingFromThePoolingType()
    {
        // A pooling type is what makes a model an embedding model. Guessing from the name would
        // misclassify every chat model whose repository mentions embeddings.
        var builder = GgufBuilder.Model("bert");
        builder.UInt32Value("bert.pooling_type", 1);

        var info = Describe(builder);

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Embedding));
        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Chat));
    }

    [TestMethod]
    public void Describe_DetectsRerankingFromTheClassificationHead()
    {
        // A reranker declares no pooling type at all — measured on bge-reranker-v2-m3, whose GGUF
        // carries no *.pooling_type key. What it does carry is the classification head that turns a
        // pooled pair into one score, so the tensor list is the only evidence there is.
        var builder = GgufBuilder.Model("bert");
        builder.Tensor("cls.weight", 0, 1024, 1024);
        builder.Tensor("cls.output.weight", 0, 1024, 1);

        var info = Describe(builder);

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Reranking));
    }

    [TestMethod]
    public void Describe_DoesNotCallAnEmbeddingModelAReranker()
    {
        // The false positive that matters: answering a rerank request with a model that cannot
        // score a pair returns confident nonsense instead of a refusal.
        var builder = GgufBuilder.Model("bert");
        builder.UInt32Value("bert.pooling_type", 1);
        builder.Tensor("token_embd.weight", 0, 1024, 256000);

        var info = Describe(builder);

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Embedding));
        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Reranking));
    }

    [TestMethod]
    public void Describe_DoesNotTreatABarePoolerAsARerankHead()
    {
        // An ordinary BERT encoder carries `cls.weight` from pretraining. Matching it would call
        // every BERT model a reranker; the head that produces the score is `cls.output.weight`.
        var builder = GgufBuilder.Model("bert");
        builder.Tensor("cls.weight", 0, 1024, 1024);
        builder.Tensor("cls.bias", 0, 1024);

        var info = Describe(builder);

        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Reranking));
    }

    [TestMethod]
    public void Describe_ReportsNoModalityForAModelWithNoProjector()
    {
        // The weights never declare an encoder they do not contain. Measured on
        // ggml-org/SmolVLM-256M-Instruct-GGUF: its model file carries no vision key of any kind,
        // while its projector carries clip.has_vision_encoder and clip.vision.block_count.
        var info = Describe(GgufBuilder.Model("llama"));

        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Vision));
        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Audio));
    }

    [TestMethod]
    public void Describe_IgnoresAVisionKeyOnTheWeightsThemselves()
    {
        // Pins the rule this replaced. A capability read from the main model was a flag nothing
        // could raise for a real multimodal model, and the test that covered it invented a key no
        // published model writes there.
        var builder = GgufBuilder.Model("gemma3");
        builder.UInt32Value("gemma3.vision.block_count", 27);
        builder.UInt32Value("gemma3.audio.block_count", 12);

        var info = Describe(builder);

        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Vision));
        Assert.IsFalse(info.Capabilities.HasFlag(ModelCapabilities.Audio));
    }

    [TestMethod]
    public void Describe_TakesTheModalitiesFromTheProjector()
    {
        var info = Describe(GgufBuilder.Model("llama"), new ProjectorCapabilities(Vision: true, Audio: true));

        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Vision));
        Assert.IsTrue(info.Capabilities.HasFlag(ModelCapabilities.Audio));
    }

    [TestMethod]
    public void Projector_ReadsTheEncodersItDeclares()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "clip");
        builder.BoolValue("clip.has_vision_encoder", true);
        builder.BoolValue("clip.has_audio_encoder", true);

        var caps = Projector(builder);

        Assert.IsTrue(caps.Vision);
        Assert.IsTrue(caps.Audio);
    }

    [TestMethod]
    public void Projector_ReadsADeclaredFalseAsAnAnswer()
    {
        // A vision-only projector writes clip.has_audio_encoder as false rather than omitting it,
        // so presence alone would report it as able to hear.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "clip");
        builder.BoolValue("clip.has_vision_encoder", true);
        builder.BoolValue("clip.has_audio_encoder", false);

        var caps = Projector(builder);

        Assert.IsTrue(caps.Vision);
        Assert.IsFalse(caps.Audio);
    }

    [TestMethod]
    public void Projector_ReportsNothingWhenThereIsNoProjector()
    {
        var caps = GgufProjector.Read(null);

        Assert.IsFalse(caps.Vision);
        Assert.IsFalse(caps.Audio);
    }

    [TestMethod]
    public void Describe_RejectsAModelMissingItsBlockCount()
    {
        // Without it there is no KV cache to predict, so failing loudly beats predicting zero.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.UInt32Value("llama.embedding_length", 4096);

        var error = Assert.ThrowsExactly<GgufFormatException>(() => Describe(builder));

        StringAssert.Contains(error.Message, "block_count");
    }

    [TestMethod]
    public void Inspect_RejectsAShardThatIsNotTheFirst()
    {
        // Only the first shard carries the metadata; the rest hold tensor data. Parsing one of them
        // fails deep inside the header with a message about corruption, which sends the reader
        // hunting in the wrong place.
        var directory = Directory.CreateTempSubdirectory("rin-shard");
        try
        {
            var path = Path.Combine(directory.FullName, "model-00003-of-00005.gguf");
            File.WriteAllBytes(path, GgufBuilder.Model().Build());

            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufModelInspector.Inspect(new ModelArtifacts(path)));

            StringAssert.Contains(error.Message, "shard 3");
            StringAssert.Contains(error.Message, "-00001-of-00005.gguf");
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [TestMethod]
    public void Inspect_SumsEveryShardOfASplitModel()
    {
        // Charging only the first shard under-counts a split model by most of its weight, which is
        // the whole quantity the estimate turns on.
        var directory = Directory.CreateTempSubdirectory("rin-shard");
        try
        {
            var builder = GgufBuilder.Model();
            builder.UInt32Value("split.count", 3);
            var head = builder.Build();

            var first = Path.Combine(directory.FullName, "model-00001-of-00003.gguf");
            File.WriteAllBytes(first, head);
            File.WriteAllBytes(Path.Combine(directory.FullName, "model-00002-of-00003.gguf"), new byte[5000]);
            File.WriteAllBytes(Path.Combine(directory.FullName, "model-00003-of-00003.gguf"), new byte[7000]);

            var info = GgufModelInspector.Inspect(new ModelArtifacts(first));

            Assert.AreEqual((ulong)head.Length + 5000 + 7000, info.FileSizeBytes);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [TestMethod]
    public void Inspect_ReportsAMissingShardRatherThanUnderCounting()
    {
        var directory = Directory.CreateTempSubdirectory("rin-shard");
        try
        {
            var builder = GgufBuilder.Model();
            builder.UInt32Value("split.count", 3);

            var first = Path.Combine(directory.FullName, "model-00001-of-00003.gguf");
            File.WriteAllBytes(first, builder.Build());
            File.WriteAllBytes(Path.Combine(directory.FullName, "model-00002-of-00003.gguf"), new byte[10]);

            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufModelInspector.Inspect(new ModelArtifacts(first)));

            StringAssert.Contains(error.Message, "model-00003-of-00003.gguf");
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [TestMethod]
    public void Inspect_TakesAnUnsplitFileAtItsOwnSize()
    {
        var directory = Directory.CreateTempSubdirectory("rin-shard");
        try
        {
            var bytes = GgufBuilder.Model().Build();
            var path = Path.Combine(directory.FullName, "model.gguf");
            File.WriteAllBytes(path, bytes);

            var info = GgufModelInspector.Inspect(new ModelArtifacts(path));

            Assert.AreEqual((ulong)bytes.Length, info.FileSizeBytes);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [TestMethod]
    public void Inspect_RejectsInconsistentSplitMetadataAndFilenames()
    {
        var directory = Directory.CreateTempSubdirectory("rin-split-consistency");
        try
        {
            // 1. split.count > 1 on an unsplit filename.
            var unsplitName = Path.Combine(directory.FullName, "model.gguf");
            File.WriteAllBytes(unsplitName, GgufBuilder.Model().UInt32Value("split.count", 3).Build());
            var missingSuffix = Assert.ThrowsExactly<GgufFormatException>(() =>
                GgufModelInspector.Inspect(new ModelArtifacts(unsplitName)));
            StringAssert.Contains(missingSuffix.Message, "split.count=3");

            // 2. split.count disagrees with filename shard total.
            var mismatchName = Path.Combine(directory.FullName, "mismatch-00001-of-00003.gguf");
            File.WriteAllBytes(mismatchName, GgufBuilder.Model().UInt32Value("split.count", 2).Build());
            var mismatch = Assert.ThrowsExactly<GgufFormatException>(() =>
                GgufModelInspector.Inspect(new ModelArtifacts(mismatchName)));
            StringAssert.Contains(mismatch.Message, "disagrees");

            // 3. Split filename claiming 3 shards without split.count metadata.
            var missingCountName = Path.Combine(directory.FullName, "nocount-00001-of-00003.gguf");
            File.WriteAllBytes(missingCountName, GgufBuilder.Model().Build());
            var missingCount = Assert.ThrowsExactly<GgufFormatException>(() =>
                GgufModelInspector.Inspect(new ModelArtifacts(missingCountName)));
            StringAssert.Contains(missingCount.Message, "split.count");

            // 4. split.no != 0 on a file named as shard 1.
            var badSplitNoName = Path.Combine(directory.FullName, "badno-00001-of-00002.gguf");
            File.WriteAllBytes(badSplitNoName, GgufBuilder.Model()
                .UInt32Value("split.count", 2)
                .UInt32Value("split.no", 1)
                .Build());
            var badSplitNo = Assert.ThrowsExactly<GgufFormatException>(() =>
                GgufModelInspector.Inspect(new ModelArtifacts(badSplitNoName)));
            StringAssert.Contains(badSplitNo.Message, "split.no=1");

            // 5. Invalid split.count = 0.
            var zeroCountName = Path.Combine(directory.FullName, "zero.gguf");
            File.WriteAllBytes(zeroCountName, GgufBuilder.Model().UInt32Value("split.count", 0).Build());
            var zeroCount = Assert.ThrowsExactly<GgufFormatException>(() =>
                GgufModelInspector.Inspect(new ModelArtifacts(zeroCountName)));
            StringAssert.Contains(zeroCount.Message, "split.count");
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
