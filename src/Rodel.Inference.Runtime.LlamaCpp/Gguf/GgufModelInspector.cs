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
        if (artifacts.ProjectorPath is { Length: > 0 } projectorPath)
        {
            // Charged to the model. The projector is loaded with the weights and, unless offload is
            // turned off, onto the same device — so leaving it out would under-predict every
            // multimodal load by the size of its encoder.
            size += (ulong)new FileInfo(projectorPath).Length;
        }

        return Describe(metadata, size, projector);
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
            ReadCapabilities(metadata, projector),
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
            metadata.GetInt64("rope.scaling.factor"),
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
