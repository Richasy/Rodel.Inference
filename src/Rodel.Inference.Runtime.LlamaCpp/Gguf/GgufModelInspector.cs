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
    /// <summary>
    /// Reads a model's metadata without loading its weights.
    /// </summary>
    /// <param name="modelPath">Path to the model file, or to the first shard of a split model.</param>
    /// <returns>The model's static facts.</returns>
    /// <exception cref="GgufFormatException">
    /// The file is not a readable GGUF artifact, or is a shard other than the first.
    /// </exception>
    public static ModelInfo Inspect(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        RejectTrailingShard(modelPath);

        using var stream = new FileStream(
            modelPath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 64 * 1024,
            FileOptions.SequentialScan);

        var metadata = GgufMetadata.Read(stream);
        return Describe(metadata, MeasureShards(modelPath, metadata));
    }

    /// <summary>
    /// Builds the model description from already-read metadata.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="fileSizeBytes">Total on-disk size of every shard.</param>
    /// <returns>The model's static facts.</returns>
    /// <exception cref="GgufFormatException">A hyperparameter needed to plan a load is missing.</exception>
    public static ModelInfo Describe(GgufMetadata metadata, ulong fileSizeBytes)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        var blockCount = Required(metadata, "block_count");
        var embeddingLength = Required(metadata, "embedding_length");

        // The query head count only appears here as the divisor upstream uses when a model omits the
        // explicit key and value widths.
        var headCount = metadata.GetInt64OrMax("attention.head_count") ?? 0;
        var defaultHeadDimension = headCount > 0 ? embeddingLength / headCount : 0;

        // Grouped-query attention makes this smaller than the query head count, and it is the one
        // that sizes the KV cache. A model that omits it is multi-head, so it equals head_count.
        var headCountKv = metadata.GetInt64OrMax("attention.head_count_kv") ?? headCount;

        var keyLength = metadata.GetInt64("attention.key_length") ?? defaultHeadDimension;
        var valueLength = metadata.GetInt64("attention.value_length") ?? defaultHeadDimension;

        // Every quantity below is multiplied into a memory prediction, so a zero, a negative or a
        // value too large for the contract silently produces a nonsense estimate rather than an
        // error. Rejecting here is the only place that can tell the difference.
        Positive(metadata, "block_count", blockCount);
        Positive(metadata, "embedding_length", embeddingLength);
        Positive(metadata, "attention.head_count_kv", headCountKv);
        Positive(metadata, "attention.key_length", keyLength);
        Positive(metadata, "attention.value_length", valueLength);

        var trainedContext = metadata.GetInt64("context_length") ?? 0;
        Positive(metadata, "context_length", trainedContext);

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
            ReadCapabilities(metadata),
            fileSizeBytes,
            (int)blockCount,
            (int)embeddingLength,
            (int)headCountKv,
            (int)keyLength,
            (int)valueLength);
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
        var shardCount = metadata.GetInt64("split.count") ?? 0;
        var match = ShardSuffix().Match(first.Name);

        if (shardCount <= 1 || !match.Success)
        {
            return (ulong)first.Length;
        }

        var directory = first.DirectoryName ?? ".";
        var stem = first.Name[..match.Index];
        var total = 0UL;

        for (var shard = 1L; shard <= shardCount; shard++)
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

            total += (ulong)new FileInfo(path).Length;
        }

        return total;
    }

    private static void RejectTrailingShard(string modelPath)
    {
        var match = ShardSuffix().Match(Path.GetFileName(modelPath));
        if (!match.Success)
        {
            return;
        }

        var index = int.Parse(match.Groups[1].ValueSpan, CultureInfo.InvariantCulture);
        if (index == 1)
        {
            return;
        }

        var total = match.Groups[2].Value;
        throw new GgufFormatException(
            $"'{Path.GetFileName(modelPath)}' is shard {index} of a split model. Only the first shard "
            + $"carries the metadata; open the '-00001-of-{total}.gguf' shard instead.");
    }

    private static ModelCapabilities ReadCapabilities(GgufMetadata metadata)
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

        if (metadata.Contains("vision.block_count"))
        {
            capabilities |= ModelCapabilities.Vision;
        }

        if (metadata.Contains("audio.block_count"))
        {
            capabilities |= ModelCapabilities.Audio;
        }

        if (metadata.GetString("tokenizer.chat_template") is { Length: > 0 } template)
        {
            capabilities |= ModelCapabilities.Chat | ModelCapabilities.StructuredOutput;

            if (template.Contains("tool", StringComparison.OrdinalIgnoreCase))
            {
                capabilities |= ModelCapabilities.Tools;
            }

            if (template.Contains("<think>", StringComparison.Ordinal)
                || template.Contains("</think>", StringComparison.Ordinal))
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
