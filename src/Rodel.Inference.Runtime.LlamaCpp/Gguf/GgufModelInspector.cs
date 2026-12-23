// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text.RegularExpressions;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Turns a GGUF artifact on disk into the backend-neutral facts the scheduler plans against.
/// </summary>
/// <remarks>
/// Separated from <see cref="GgufMetadata"/> because the two answer different questions: the reader
/// knows the file format, this knows which keys a transformer declares and how a model that was
/// split across files is put back together.
/// </remarks>
public static partial class GgufModelInspector
{
    internal const int MaxBlockCount = 65_536;
    private const int MaxShardCount = 99_999;
    /// <summary>
    /// Reads a model's metadata without loading its weights.
    /// </summary>
    /// <param name="artifacts">The files the model consists of.</param>
    /// <returns>The model's static facts.</returns>
    /// <exception cref="GgufFormatException">
    /// The file is not a readable GGUF artifact, or is a shard other than the first.
    /// </exception>
    /// <remarks>
    /// The projector is read too, because it is the only artifact that says anything about a
    /// vision or audio encoder, and because its bytes are loaded alongside the weights and have to
    /// be paid for in the memory plan.
    /// </remarks>
    public static ModelInfo Inspect(ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentException.ThrowIfNullOrWhiteSpace(artifacts.ModelPath);

        var modelPath = artifacts.ModelPath;

        RejectTrailingShard(modelPath);

        using var stream = new FileStream(
            modelPath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 64 * 1024,
            FileOptions.SequentialScan);

        var metadata = GgufMetadata.Read(stream);
        var projector = GgufProjector.Read(artifacts.ProjectorPath);

        var size = MeasureShards(modelPath, metadata);
        var lazyBytes = metadata.LazyWeightsBytes;
        if (lazyBytes == 0
            && (metadata.GetInt64("split.count") ?? 0) > 1
            && GgufMetadata.SupportsLazyPerLayerEmbedding(metadata.Architecture)
            && (metadata.Contains("ple.layers") || metadata.Contains("embedding_length_per_layer_input")))
        {
            lazyBytes = MeasureTrailingShardLazyWeights(modelPath, metadata);
        }

        var projectorSize = 0UL;
        if (artifacts.ProjectorPath is { Length: > 0 } projectorPath)
        {
            // Charged to the model. The projector is loaded with the weights and, unless offload is
            // turned off, onto the same device — so leaving it out would under-predict every
            // multimodal load by the size of its encoder.
            projectorSize = (ulong)new FileInfo(projectorPath).Length;
            size += projectorSize;
        }

        var info = Describe(metadata, size, projector) with
        {
            LazyWeightsBytes = lazyBytes,
            ProjectorWeightsBytes = projectorSize,
        };
        if (artifacts.Draft is { } draft)
        {
            if (draft.Format != ModelArtifactFormat.Gguf || draft.HasProjector || draft.Draft is not null)
                throw new ArgumentException("Draft artifacts must be standalone GGUF weights or heads.", nameof(artifacts));
            RejectTrailingShard(draft.ModelPath);
            using var draftStream = File.OpenRead(draft.ModelPath);
            var draftMetadata = GgufMetadata.Read(draftStream);
            var draftSize = MeasureShards(draft.ModelPath, draftMetadata);
            ModelInfo? draftInfo = null;
            try { draftInfo = Describe(draftMetadata, draftSize); }
            catch (GgufFormatException) { /* Specialized heads need not declare full target geometry. */ }

            info = info with { DraftWeightsBytes = draftSize, DraftInfo = draftInfo };
        }

        return info;
    }

    /// <summary>
    /// Builds the model description from already-read metadata.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="fileSizeBytes">Total on-disk size of every shard, and of the projector.</param>
    /// <param name="projector">What the projector adds, or none when the model has none.</param>
    /// <returns>The model's static facts.</returns>
    /// <exception cref="GgufFormatException">A hyperparameter needed to plan a load is missing.</exception>
    public static ModelInfo Describe(
        GgufMetadata metadata,
        ulong fileSizeBytes,
        ProjectorCapabilities projector = default)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        // Validate block_count and embedding_length BEFORE allocating any per-block arrays so a
        // corrupt or hostile header cannot trigger unbounded allocations or silent integer wrap.
        var blockCount = Required(metadata, "block_count");
        Positive(metadata, "block_count", blockCount);
        if (blockCount > MaxBlockCount)
        {
            throw new GgufFormatException(
                $"The model declares '{metadata.Architecture}.block_count' as {blockCount}, which "
                + $"exceeds the maximum supported block count of {MaxBlockCount}.");
        }

        var embeddingLength = Required(metadata, "embedding_length");
        Positive(metadata, "embedding_length", embeddingLength);

        var (isAttention, attentionLayers) = BuildAttentionMask(metadata, (int)blockCount);

        // The query head count only appears here as the divisor upstream uses when a model omits the
        // explicit key and value widths.
        var headCount = metadata.GetInt64OrMax("attention.head_count") ?? 0;
        var defaultHeadDimension = headCount > 0 ? embeddingLength / headCount : 0;

        // Grouped-query attention makes this smaller than the query head count, and it is the one
        // that sizes the KV cache. A model that omits it is multi-head, so it equals head_count.
        var headCountKv = metadata.GetInt64OrMax("attention.head_count_kv") ?? headCount;

        var keyLength = metadata.GetInt64("attention.key_length") ?? defaultHeadDimension;
        var valueLength = metadata.GetInt64("attention.value_length") ?? defaultHeadDimension;

        if (attentionLayers > 0)
        {
            Positive(metadata, "attention.head_count_kv", headCountKv);
            Positive(metadata, "attention.key_length", keyLength);
            Positive(metadata, "attention.value_length", valueLength);
        }

        var trainedContext = metadata.GetInt64("context_length") ?? 0;
        Positive(metadata, "context_length", trainedContext);

        var recurrentState = RecurrentStateBytes(
            metadata,
            (int)embeddingLength,
            (int)blockCount - attentionLayers);
        var cache = KvGeometry.Read(metadata, (int)blockCount, isAttention, keyLength, valueLength);

        var parameterCount = metadata.GetInt64("general.parameter_count")
            ?? (metadata.TensorElementCount <= long.MaxValue ? (long)metadata.TensorElementCount : null);

        var quantization = metadata.GetInt64("general.file_type") is { } fileType
            ? GgmlTypeInfo.FileTypeName(fileType)
            : null;

        return new ModelInfo(
            metadata.Architecture,
            quantization,
            parameterCount,
            (int)trainedContext,
            ReadCapabilities(metadata, projector),
            fileSizeBytes,
            (int)blockCount,
            (int)embeddingLength,
            cache.KvElementsPerToken,
            cache.SwaKvElementsPerToken,
            cache.Window,
            (int)keyLength,
            (int)valueLength,
            cache.HeadCountKv,
            attentionLayers,
            cache.SlidingLayerCount,
            recurrentState)
        {
            ExpertCount = (int)Math.Clamp(metadata.GetInt64("expert_count") ?? 0, 0, int.MaxValue),
            LazyWeightsBytes = metadata.LazyWeightsBytes,
        };
    }

    /// <summary>
    /// Counts the blocks that hold a KV cache.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="blockCount">The model's block count.</param>
    /// <returns>How many blocks allocate a KV cache.</returns>
    /// <remarks>
    /// <para>
    /// A hybrid model interleaves full-attention blocks with blocks holding a fixed recurrent state,
    /// and only the former allocate a cache that grows with the context. There is no single upstream
    /// rule for telling them apart — llama.cpp decides it per architecture — so this follows its
    /// precedence, most explicit first:
    /// </para>
    /// <list type="number">
    /// <item><description>
    /// <c>attention.recurrent_layers</c>, a per-block flag, read directly
    /// (<c>llama-arch.cpp</c>: <c>LLM_KV_ATTENTION_RECURRENT_LAYERS</c>).
    /// </description></item>
    /// <item><description>
    /// <c>full_attention_interval</c>, where block <c>i</c> attends when <c>(i + 1) % interval</c> is
    /// zero — <c>models/qwen35.cpp</c>, shared verbatim by <c>qwen35moe</c> and <c>qwen3next</c>.
    /// </description></item>
    /// <item><description>
    /// zeros in the per-block <c>attention.head_count_kv</c> array, which is how
    /// <c>granitehybrid</c>, <c>jamba</c>, <c>nemotron_h</c>, <c>plamo2</c> and <c>lfm2</c> spell it.
    /// </description></item>
    /// </list>
    /// <para>
    /// A model matching none of them is read as an ordinary transformer where every block caches.
    /// That is deliberately the same answer this project gave before any of this existed, so an
    /// architecture whose rule is not implemented here over-estimates as it always did rather than
    /// newly under-estimating — the direction that turns a refusal into an out-of-memory failure.
    /// </para>
    /// </remarks>
    private static (bool[] IsAttention, int AttentionCount) BuildAttentionMask(GgufMetadata metadata, int blockCount)
    {
        var mask = new bool[blockCount];

        // llama.cpp initializes every block of these architectures as recurrent. Their converters
        // deliberately write attention.head_count = 0 because there is no attention geometry to
        // describe; treating that zero as malformed rejects a model the worker can load.
        if (IsFullyRecurrentArchitecture(metadata.Architecture))
        {
            return (mask, 0);
        }

        // An array shorter than the block count says nothing about the blocks it omits. Upstream
        // requires the exact length; falling through is the same judgement without the assertion.
        if (metadata.GetInt64Array("attention.recurrent_layers") is { } recurrent
            && recurrent.Count >= blockCount)
        {
            var matched = 0;
            for (var i = 0; i < blockCount; i++)
            {
                if (recurrent[i] == 0)
                {
                    mask[i] = true;
                    matched++;
                }
            }

            return ApplySanityFallback(mask, matched);
        }

        var declared = metadata.GetInt64("full_attention_interval");
        if (declared is > 0 || IsQwenHybrid(metadata.Architecture))
        {
            // Upstream initializes the interval to four and then reads the key as optional, so a
            // qwen35 file that omits it is still hybrid. Reading absence as "ordinary transformer"
            // put such a model back at four times its real cache.
            var interval = declared is { } value and > 0 ? value : QwenFullAttentionInterval;

            // Multi-token-prediction blocks are appended past the effective stack and are dense
            // attention: upstream's loop guards the recurrent test with i < n_layer(), where
            // n_layer() is block_count minus nextn_predict_layers.
            var effective = blockCount - (int)Math.Clamp(
                metadata.GetInt64("nextn_predict_layers") ?? 0, 0, blockCount);

            var matched = 0;
            for (var i = 0; i < blockCount; i++)
            {
                if (i >= effective || ((i + 1) % interval) == 0)
                {
                    mask[i] = true;
                    matched++;
                }
            }

            return ApplySanityFallback(mask, matched);
        }

        if (metadata.GetInt64Array("attention.head_count_kv") is { } heads && heads.Count >= blockCount)
        {
            var matched = 0;
            for (var i = 0; i < blockCount; i++)
            {
                if (heads[i] > 0)
                {
                    mask[i] = true;
                    matched++;
                }
            }

            return ApplySanityFallback(mask, matched);
        }

        Array.Fill(mask, true);
        return (mask, blockCount);
    }

    /// <summary>
    /// The interval <c>llama-server</c> assumes for a Qwen hybrid that declares none.
    /// </summary>
    /// <remarks>
    /// Not a guess: <c>models/qwen35.cpp</c> writes <c>uint32_t full_attn_interval = 4;</c> before
    /// reading the key as optional, and <c>qwen35moe.cpp</c> and <c>qwen3next.cpp</c> repeat it.
    /// </remarks>
    private const int QwenFullAttentionInterval = 4;

    /// <summary>Architectures whose hybrid split is an interval rather than a per-block array.</summary>
    private static bool IsQwenHybrid(string architecture) =>
        architecture is "qwen35" or "qwen35moe" or "qwen3next";

    /// <summary>
    /// Refuses a mask with zero attending blocks on a non-recurrent architecture, falling back to
    /// an ordinary transformer so contradictory metadata stays in the over-estimating direction.
    /// </summary>
    private static (bool[] IsAttention, int AttentionCount) ApplySanityFallback(bool[] mask, int attending)
    {
        if (attending > 0)
        {
            return (mask, attending);
        }

        Array.Fill(mask, true);
        return (mask, mask.Length);
    }

    private static bool IsFullyRecurrentArchitecture(string architecture) =>
        architecture is "mamba" or "mamba2" or "rwkv6" or "rwkv6qwen2" or "rwkv7" or "arwkv7";

    private static bool IsRwkvArchitecture(string architecture) =>
        architecture is "rwkv6" or "rwkv6qwen2" or "rwkv7" or "arwkv7";

    /// <summary>
    /// Sizes the state the non-attention blocks hold, for one sequence.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="embeddingLength">The model embedding width.</param>
    /// <param name="recurrentLayers">How many blocks hold a recurrent state.</param>
    /// <returns>Bytes for one sequence across those blocks.</returns>
    /// <remarks>
    /// <para>
    /// The widths are llama.cpp's <c>n_embd_r</c> and <c>n_embd_s</c> (<c>llama-hparams.cpp</c>), and
    /// the state is stored as f32 regardless of the KV cache type — it is not a cache and the
    /// <c>-ctk</c>/<c>-ctv</c> settings do not reach it. It is charged per sequence rather than per
    /// token, which is why a hybrid model's footprint stops growing with context.
    /// </para>
    /// <para>
    /// RWKV uses a different pair of widths: <c>token_shift_count * n_embd</c> and
    /// <c>n_embd * wkv_head_size</c>. Both forms are copied from
    /// <c>llama_hparams::{n_embd_r,n_embd_s}</c> and have been checked against real GGUF headers.
    /// LFM2's short convolution and Kimi Linear's KDA state remain deferred until a real artifact
    /// can pin their complete metadata shape.
    /// </para>
    /// </remarks>
    private static ulong RecurrentStateBytes(
        GgufMetadata metadata,
        int embeddingLength,
        int recurrentLayers)
    {
        if (recurrentLayers <= 0)
        {
            return 0;
        }

        try
        {
            if (IsRwkvArchitecture(metadata.Architecture))
            {
                var headSize = Required(metadata, "wkv.head_size");
                var tokenShiftCount = metadata.GetInt64("token_shift_count") ?? 2;
                Positive(metadata, "wkv.head_size", headSize);
                Positive(metadata, "token_shift_count", tokenShiftCount);

                checked
                {
                    var recurrent = (ulong)tokenShiftCount * (ulong)embeddingLength;
                    var rwkvState = (ulong)embeddingLength * (ulong)headSize;
                    return (recurrent + rwkvState) * (ulong)recurrentLayers * sizeof(float);
                }
            }

            var convKernel = metadata.GetInt64("ssm.conv_kernel") ?? 0;
            var innerSize = metadata.GetInt64("ssm.inner_size") ?? 0;
            var stateSize = metadata.GetInt64("ssm.state_size") ?? 0;
            var groupCount = metadata.GetInt64("ssm.group_count") ?? 0;

            if (metadata.Architecture is "mamba" or "mamba2")
            {
                Positive(metadata, "ssm.conv_kernel", convKernel);
                Positive(metadata, "ssm.inner_size", innerSize);
                Positive(metadata, "ssm.state_size", stateSize);
                if (metadata.Architecture is "mamba2")
                {
                    Positive(metadata, "ssm.group_count", groupCount);
                }
            }
            else
            {
                if (convKernel < 0 || innerSize < 0 || stateSize < 0 || groupCount < 0)
                {
                    throw new GgufFormatException(
                        $"The model declares negative SSM recurrent-state geometry for '{metadata.Architecture}'.");
                }

                if (innerSize == 0 || stateSize == 0)
                {
                    return 0;
                }
            }

            checked
            {
                var convolution = convKernel > 0
                    ? ((ulong)convKernel - 1UL) * ((ulong)innerSize + (2UL * (ulong)groupCount * (ulong)stateSize))
                    : 0UL;

                var state = (ulong)stateSize * (ulong)innerSize;

                return (convolution + state) * (ulong)recurrentLayers * sizeof(float);
            }
        }
        catch (OverflowException exception)
        {
            throw new GgufFormatException(
                $"The model's recurrent state geometry for '{metadata.Architecture}' overflows.",
                exception);
        }
    }

    /// <summary>
    /// Sums the on-disk size of every shard belonging to a split model.
    /// </summary>
    /// <param name="modelPath">Path to the first shard, or to an unsplit model.</param>
    /// <param name="metadata">The first shard's metadata.</param>
    /// <returns>Total bytes across all shards.</returns>
    /// <exception cref="GgufFormatException">A shard the metadata promises is not on disk.</exception>
    /// <remarks>
    /// A split model's later shards hold tensor data and almost no metadata, so their size is taken
    /// from the filesystem rather than by parsing them. Charging only the first shard would
    /// under-count a large model by most of its weight.
    /// </remarks>
    public static ulong MeasureShards(string modelPath, GgufMetadata metadata)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(metadata);

        var first = new FileInfo(modelPath);
        var shardCount = ResolveAndValidateSplitCount(first.Name, metadata, out var match);

        if (shardCount <= 1 || match is null)
        {
            return (ulong)first.Length;
        }

        var directory = first.DirectoryName ?? ".";
        var stem = first.Name[..match.Index];
        var total = 0UL;

        for (var shard = 1; shard <= shardCount; shard++)
        {
            var name = string.Create(
                CultureInfo.InvariantCulture,
                $"{stem}-{shard:00000}-of-{shardCount:00000}.gguf");

            var path = Path.Combine(directory, name);
            if (!File.Exists(path))
            {
                throw new GgufFormatException(
                    $"'{first.Name}' declares {shardCount} shards but '{name}' is missing.");
            }

            total = checked(total + (ulong)new FileInfo(path).Length);
        }

        return total;
    }

    private static int ResolveAndValidateSplitCount(string fileName, GgufMetadata metadata, out Match? match)
    {
        if (metadata.GetInt64("split.no") is { } splitNo && splitNo != 0)
        {
            throw new GgufFormatException(
                $"'{fileName}' declares split.no={splitNo}; only the first shard (split.no=0) carries model metadata.");
        }

        var declaredSplitCount = metadata.GetInt64("split.count");
        if (declaredSplitCount is { } rawCount && (rawCount <= 0 || rawCount > MaxShardCount))
        {
            throw new GgufFormatException(
                $"'{fileName}' declares an invalid split.count of {rawCount}.");
        }

        var candidate = ShardSuffix().Match(fileName);
        if (!candidate.Success)
        {
            match = null;
            if (declaredSplitCount is > 1)
            {
                throw new GgufFormatException(
                    $"'{fileName}' declares split.count={declaredSplitCount}, but its filename does not "
                    + $"follow the '-00001-of-{declaredSplitCount:00000}.gguf' split naming convention.");
            }

            return 1;
        }

        var fileIndex = int.Parse(candidate.Groups[1].ValueSpan, CultureInfo.InvariantCulture);
        var fileTotal = int.Parse(candidate.Groups[2].ValueSpan, CultureInfo.InvariantCulture);
        if (fileTotal <= 0 || fileIndex <= 0 || fileIndex > fileTotal)
        {
            throw new GgufFormatException(
                $"'{fileName}' has an invalid split shard suffix ({fileIndex} of {fileTotal}).");
        }

        if (fileIndex != 1)
        {
            throw new GgufFormatException(
                $"'{fileName}' is shard {fileIndex} of a split model. Only the first shard "
                + $"carries the metadata; open the '-00001-of-{candidate.Groups[2].Value}.gguf' shard instead.");
        }

        if (declaredSplitCount is { } metaCount)
        {
            if (metaCount != fileTotal)
            {
                throw new GgufFormatException(
                    $"'{fileName}' declares split.count={metaCount}, which disagrees with the filename "
                    + $"claiming {fileTotal} shards.");
            }
        }
        else if (fileTotal > 1)
        {
            throw new GgufFormatException(
                $"'{fileName}' is named as shard 1 of {fileTotal}, but declares no 'split.count' metadata.");
        }

        match = candidate;
        return fileTotal;
    }

    private static ulong MeasureTrailingShardLazyWeights(string modelPath, GgufMetadata metadata)
    {
        var first = new FileInfo(modelPath);
        var shardCount = ResolveAndValidateSplitCount(first.Name, metadata, out var match);
        if (shardCount <= 1 || match is null)
        {
            return 0;
        }

        var directory = first.DirectoryName ?? ".";
        var stem = first.Name[..match.Index];
        var lazy = 0UL;

        for (var shard = 2; shard <= shardCount; shard++)
        {
            var name = string.Create(
                CultureInfo.InvariantCulture,
                $"{stem}-{shard:00000}-of-{shardCount:00000}.gguf");
            var path = Path.Combine(directory, name);
            using var shardStream = new FileStream(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                bufferSize: 64 * 1024,
                FileOptions.SequentialScan);
            lazy = checked(lazy + GgufMetadata.ReadLazyWeightsBytes(shardStream));
        }

        return lazy;
    }

    private static void RejectTrailingShard(string modelPath)
    {
        var fileName = Path.GetFileName(modelPath);
        var match = ShardSuffix().Match(fileName);
        if (!match.Success)
        {
            return;
        }

        var index = int.Parse(match.Groups[1].ValueSpan, CultureInfo.InvariantCulture);
        var total = int.Parse(match.Groups[2].ValueSpan, CultureInfo.InvariantCulture);
        if (total <= 0 || index <= 0 || index > total)
        {
            throw new GgufFormatException(
                $"'{fileName}' has an invalid split shard suffix ({index} of {total}).");
        }

        if (index == 1)
        {
            return;
        }

        var totalText = match.Groups[2].Value;
        throw new GgufFormatException(
            $"'{fileName}' is shard {index} of a split model. Only the first shard "
            + $"carries the metadata; open the '-00001-of-{totalText}.gguf' shard instead.");
    }

    /// <summary>
    /// Reads what a model file says about itself.
    /// </summary>
    /// <param name="artifacts">Where the model and any projector are.</param>
    /// <returns>The file's own account of the model.</returns>
    /// <exception cref="GgufFormatException">The file is not a GGUF this reader can parse.</exception>
    /// <remarks>
    /// A second read of the same header rather than an addition to <see cref="ModelInfo"/>: the
    /// scheduler's view is a stable contract whose every field feeds an arithmetic decision, and a
    /// tokenizer's token ids are not that. The cost is one header parse, on a command whose whole
    /// job is to perform it.
    /// </remarks>
    public static GgufDescription ReadDescription(ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(artifacts);

        var modelPath = artifacts.ModelPath;
        RejectTrailingShard(modelPath);

        using var stream = new FileStream(
            modelPath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 64 * 1024,
            FileOptions.SequentialScan);

        var metadata = GgufMetadata.Read(stream);
        var projector = GgufProjector.Read(artifacts.ProjectorPath);

        return DescribeFile(metadata, projector);
    }

    /// <summary>
    /// Builds the file's own account from already-read metadata.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="projector">What the projector adds, or none when the model has none.</param>
    /// <returns>The description.</returns>
    public static GgufDescription DescribeFile(GgufMetadata metadata, ProjectorCapabilities projector = default)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        var parameterCount = metadata.GetInt64("general.parameter_count")
            ?? (metadata.TensorElementCount <= long.MaxValue ? (long)metadata.TensorElementCount : null);

        return new GgufDescription(
            metadata.GetString("general.name"),
            metadata.Architecture,
            metadata.GetString("general.size_label"),
            metadata.GetString("general.finetune"),
            metadata.GetInt64("general.file_type") is { } fileType
                ? GgmlTypeInfo.FileTypeName(fileType)
                : null,
            parameterCount,
            (int)(metadata.GetInt64("context_length") ?? 0),
            ReadRope(metadata),
            ReadTokenizer(metadata),
            ReadTemplates(metadata),
            ReadCapabilities(metadata, projector));
    }

    /// <summary>
    /// Reads how a model's context was extended, when it was.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <returns>The scaling, or null when the model declares none.</returns>
    /// <remarks>
    /// Worth its own block because "trained for 8K and extended to 128K" and "trained for 128K" are
    /// different facts about the same number, and only one of them explains why quality falls off
    /// past a point the context length does not mention.
    /// </remarks>
    private static RopeScaling? ReadRope(GgufMetadata metadata)
    {
        if (metadata.GetString("rope.scaling.type") is not { Length: > 0 } type || type == "none")
        {
            return null;
        }

        return new RopeScaling(
            type,
            metadata.GetDouble("rope.scaling.factor"),
            metadata.GetInt64("rope.scaling.original_context_length") is { } original
                ? (int)original
                : null);
    }

    /// <summary>
    /// Reads the tokens that frame a turn.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <returns>The tokenizer's facts.</returns>
    /// <remarks>
    /// These are the first diagnostic step for generation that never stops: a model whose declared
    /// end-of-sequence token is not the one its template emits runs until the token budget does
    /// (ollama <see href="https://github.com/ollama/ollama/issues/16892">#16892</see>), and nothing
    /// else on screen distinguishes that from a verbose model.
    /// </remarks>
    private static TokenizerFacts ReadTokenizer(GgufMetadata metadata) => new(
        metadata.GetString("tokenizer.ggml.model"),
        metadata.GetInt64("tokenizer.ggml.bos_token_id"),
        metadata.GetInt64("tokenizer.ggml.eos_token_id"),
        metadata.GetInt64("tokenizer.ggml.eot_token_id"),
        metadata.GetBool("tokenizer.ggml.add_bos_token"),
        metadata.GetArrayLength("tokenizer.ggml.tokens"));

    /// <summary>
    /// Reads every chat template the file carries, the plain one first.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <returns>The templates, or an empty list for a model that carries none.</returns>
    /// <remarks>
    /// <para>
    /// A model may publish several. Upstream reads the plain <c>tokenizer.chat_template</c> and,
    /// separately, <c>tokenizer.chat_template.tool_use</c> — <c>common_chat_templates_init</c> calls
    /// <c>llama_model_chat_template(model, "tool_use")</c> and applies that one instead whenever a
    /// request carries tools.
    /// </para>
    /// <para>
    /// Reading only the plain one is what made tool calling silently return nothing in ollama
    /// <see href="https://github.com/ollama/ollama/issues/11621">#11621</see> (79 reactions):
    /// Qwen3-Coder put its tool-call syntax in the named template, and a control plane that never
    /// looked there concluded the model had no tools.
    /// </para>
    /// <para>
    /// Any other name is reported and marked as unused, because nothing upstream asks for it. That
    /// is a fact about the file worth seeing rather than one worth hiding.
    /// </para>
    /// </remarks>
    internal static IReadOnlyList<ChatTemplate> ReadTemplates(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        var templates = new List<ChatTemplate>();

        if (metadata.GetString("tokenizer.chat_template") is { Length: > 0 } plain)
        {
            templates.Add(new ChatTemplate(GgufDescription.DefaultTemplateName, plain, IsUsed: true));
        }

        const string Prefix = "tokenizer.chat_template.";
        foreach (var key in metadata.KeysStartingWith(Prefix))
        {
            var name = key[Prefix.Length..];
            if (name.Length == 0 || metadata.GetString(key) is not { Length: > 0 } body)
            {
                continue;
            }

            templates.Add(new ChatTemplate(
                name,
                body,
                IsUsed: name == GgufDescription.ToolUseTemplateName));
        }

        return templates;
    }

    private static ModelCapabilities ReadCapabilities(GgufMetadata metadata, ProjectorCapabilities projector)
    {
        var capabilities = ModelCapabilities.Completion;

        // A pooling type is what makes a model an embedding model; upstream treats its presence as
        // decisive rather than inferring from the architecture name.
        if (metadata.Contains("pooling_type"))
        {
            capabilities |= ModelCapabilities.Embedding;
        }

        // A classification output head is what makes a model a reranker, and it is visible only in
        // the tensor names. A reranker is a cross-encoder: it scores a query and a document read
        // together, which is a different job from producing a vector, so this is not implied by
        // Embedding and does not imply it.
        if (metadata.HasRerankHead)
        {
            capabilities |= ModelCapabilities.Reranking;
        }

        // Read from the projector, never from the weights. The weights declare nothing about an
        // encoder they do not contain — measured on ggml-org/SmolVLM-256M-Instruct-GGUF, whose
        // model file has no vision key at all — so the rule this replaced could not fire for any
        // model that has one. See GgufProjector.
        if (projector.Vision)
        {
            capabilities |= ModelCapabilities.Vision;
        }

        if (projector.Audio)
        {
            capabilities |= ModelCapabilities.Audio;
        }

        var templates = ReadTemplates(metadata);
        if (templates.Count == 0)
        {
            return capabilities;
        }

        capabilities |= ModelCapabilities.Chat | ModelCapabilities.StructuredOutput;

        // Every template the backend can apply, not only the plain one. A model whose tool syntax
        // lives in `tokenizer.chat_template.tool_use` is a model with tools — upstream selects that
        // template when a request carries them — and reading only the default reports it as having
        // none. That is ollama#11621, where the same omission made tool calling return nothing.
        foreach (var template in templates.Where(candidate => candidate.IsUsed))
        {
            if (template.Body.Contains("tool", StringComparison.OrdinalIgnoreCase))
            {
                capabilities |= ModelCapabilities.Tools;
            }

            if (template.Body.Contains("<think>", StringComparison.Ordinal)
                || template.Body.Contains("</think>", StringComparison.Ordinal))
            {
                capabilities |= ModelCapabilities.Reasoning;
            }
        }

        return capabilities;
    }

    private static long Required(GgufMetadata metadata, string key) =>
        metadata.GetInt64(key)
        ?? throw new GgufFormatException(
            $"The model declares no '{metadata.Architecture}.{key}', so its memory cost cannot be predicted.");

    private static void Positive(GgufMetadata metadata, string key, long value)
    {
        if (value <= 0 || value > int.MaxValue)
        {
            throw new GgufFormatException(
                $"The model declares '{metadata.Architecture}.{key}' as {value}, which cannot describe "
                + "a loadable model.");
        }
    }

    [GeneratedRegex(@"-(\d{5})-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase)]
    private static partial Regex ShardSuffix();
}
