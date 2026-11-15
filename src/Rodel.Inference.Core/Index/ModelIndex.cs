// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Core;

/// <summary>One quantization of an indexed model.</summary>
/// <param name="Tag">
/// The quantization name, as it appears in the file and as a caller writes it after a colon.
/// </param>
/// <param name="File">Path within the repository.</param>
/// <param name="SizeBytes">Total size of the artifact, including every shard of a split model.</param>
public sealed record IndexedQuantization(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("file")] string File,
    [property: JsonPropertyName("sizeBytes")] long SizeBytes);

/// <summary>
/// The static facts about a model that decide what it costs to load.
/// </summary>
/// <remarks>
/// <para>
/// These are properties of the model, not of a quantization, so one block serves every quantization
/// in the entry — only the file size differs, and that is already recorded per quantization. That is
/// also why a crawl reads one GGUF header per model rather than one per file.
/// </para>
/// <para>
/// Carried in the index so a machine can be told what it can run <em>before</em> anything is
/// downloaded. Predicting a load needs the block count, the embedding width and the key/value head
/// geometry, and none of that is in a registry's metadata — it is in the GGUF header.
/// </para>
/// </remarks>
/// <param name="Architecture">The architecture identifier from the header.</param>
/// <param name="BlockCount">Number of transformer blocks.</param>
/// <param name="EmbeddingLength">Embedding width.</param>
/// <param name="HeadCountKv">Key/value head count, which is what sizes the cache.</param>
/// <param name="KeyLength">Per-head key width.</param>
/// <param name="ValueLength">Per-head value width.</param>
/// <param name="TrainedContextLength">The context length the model was trained for.</param>
/// <param name="AttentionLayerCount">
/// How many blocks hold a KV cache, for a hybrid model whose remaining blocks hold a recurrent
/// state. Null means an index written before this was recorded, which is read as "every block" —
/// the assumption that build made anyway. It is nullable rather than zero-defaulted because zero is
/// a statement (no cache at all) and absence is not.
/// </param>
/// <param name="RecurrentStateBytes">
/// The state those remaining blocks hold, for one sequence. Zero for an ordinary transformer, and
/// also for an index written before this was recorded — in both cases there is none to charge.
/// </param>
/// <param name="KvElementsPerToken">
/// Key and value elements one token costs across the full-context blocks, summed. Null means an
/// older index, and the reader falls back to the scalar geometry above — which is what that build
/// used and therefore reproduces its answer rather than inventing a new one.
/// </param>
/// <param name="SwaKvElementsPerToken">The same, over sliding-window blocks.</param>
/// <param name="SlidingWindow">Tokens a sliding block attends over, or zero when none does.</param>
/// <param name="SlidingLayerCount">How many cached blocks slide.</param>
public sealed record IndexedFit(
    [property: JsonPropertyName("architecture")] string Architecture,
    [property: JsonPropertyName("blockCount")] int BlockCount,
    [property: JsonPropertyName("embeddingLength")] int EmbeddingLength,
    [property: JsonPropertyName("headCountKv")] int HeadCountKv,
    [property: JsonPropertyName("keyLength")] int KeyLength,
    [property: JsonPropertyName("valueLength")] int ValueLength,
    [property: JsonPropertyName("trainedContextLength")] int TrainedContextLength,
    [property: JsonPropertyName("attentionLayerCount")] int? AttentionLayerCount = null,
    [property: JsonPropertyName("recurrentStateBytes")] ulong RecurrentStateBytes = 0,
    [property: JsonPropertyName("kvElementsPerToken")] ulong? KvElementsPerToken = null,
    [property: JsonPropertyName("swaKvElementsPerToken")] ulong SwaKvElementsPerToken = 0,
    [property: JsonPropertyName("slidingWindow")] int SlidingWindow = 0,
    [property: JsonPropertyName("slidingLayerCount")] int SlidingLayerCount = 0);

/// <summary>A model the index knows a short name for.</summary>
/// <param name="Alias">
/// The short name a caller types. Derived from the base model's own name, so it names the model
/// rather than whoever quantized it.
/// </param>
/// <param name="Source">Registry prefix, <c>hf</c> or <c>ms</c>.</param>
/// <param name="Repository">The repository the alias resolves to, as <c>owner/name</c>.</param>
/// <param name="BaseModel">The model this is a quantization of.</param>
/// <param name="License">Declared licence identifier, when the registry exposes one.</param>
/// <param name="Quantizations">Available quantizations, in the order the registry listed them.</param>
/// <param name="Fit">
/// What the model costs to load, when the crawl could read its header. Absent means unknown, which
/// is reported as unknown rather than guessed.
/// </param>
public sealed record IndexedModel(
    [property: JsonPropertyName("alias")] string Alias,
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("repository")] string Repository,
    [property: JsonPropertyName("baseModel")] string BaseModel,
    [property: JsonPropertyName("license")] string? License,
    [property: JsonPropertyName("quantizations")] IReadOnlyList<IndexedQuantization> Quantizations,
    [property: JsonPropertyName("fit")] IndexedFit? Fit = null);

/// <summary>
/// The published set of short names, and what each one resolves to.
/// </summary>
/// <remarks>
/// <para>
/// The index optimises discovery and is never a prerequisite for running a model: a qualified
/// reference such as <c>hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M</c> resolves against the registry
/// directly and never consults it. That separation is what stops the index from becoming a single
/// point of failure — ollama <see href="https://github.com/ollama/ollama/issues/8873">#8873</see>
/// (78 reactions) is a registry returning <c>500</c> and users being unable to run models they had
/// <em>already downloaded</em>, because the client re-validates against the network on every run.
/// </para>
/// <para>
/// <see cref="SchemaVersion"/> is carried so a client can recognise a document written by a newer
/// build. Unknown fields are ignored rather than rejected, so adding a field does not strand
/// installed clients.
/// </para>
/// </remarks>
/// <param name="SchemaVersion">The layout this document was written in.</param>
/// <param name="GeneratedAt">When the crawl that produced it ran.</param>
/// <param name="Models">The indexed models, ordered by alias.</param>
public sealed record ModelIndex(
    [property: JsonPropertyName("schemaVersion")] int SchemaVersion,
    [property: JsonPropertyName("generatedAt")] DateTimeOffset GeneratedAt,
    [property: JsonPropertyName("models")] IReadOnlyList<IndexedModel> Models)
{
    /// <summary>The layout this build writes.</summary>
    public const int CurrentSchemaVersion = 1;

    /// <summary>An index with nothing in it, used when no snapshot is available at all.</summary>
    public static ModelIndex Empty { get; } =
        new(CurrentSchemaVersion, DateTimeOffset.UnixEpoch, []);

    /// <summary>
    /// Finds a model by alias.
    /// </summary>
    /// <remarks>
    /// Case-insensitive. ollama
    /// <see href="https://github.com/ollama/ollama/issues/10121">#10121</see> is a model that
    /// appears in <c>list</c> and is then reported as not found when run, because the name was
    /// compared one way and stored another.
    /// </remarks>
    /// <param name="alias">The short name.</param>
    /// <returns>The model, or null when no alias matches.</returns>
    public IndexedModel? Find(string alias)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(alias);

        return Models.FirstOrDefault(
            m => string.Equals(m.Alias, alias, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// Finds models whose alias contains the given text.
    /// </summary>
    /// <param name="query">Text to look for.</param>
    /// <returns>Matching models, ordered by alias.</returns>
    public IReadOnlyList<IndexedModel> Search(string query)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(query);

        return [.. Models
            .Where(m => m.Alias.Contains(query, StringComparison.OrdinalIgnoreCase)
                || m.BaseModel.Contains(query, StringComparison.OrdinalIgnoreCase))
            .OrderBy(m => m.Alias, StringComparer.Ordinal)];
    }
}

/// <summary>Serialization for the index document.</summary>
/// <remarks>
/// Internal, like every other <see cref="JsonSerializerContext"/> in this repository. A context is
/// serialization plumbing, and the twenty-four members the generator hangs off it are not an API a
/// consumer of the package should see or be prevented from breaking. What crosses the assembly
/// boundary is <see cref="ModelIndexJson.Write"/>, which is a <see cref="JsonTypeInfo{T}"/> and
/// says nothing about how it was produced.
/// </remarks>
[JsonSourceGenerationOptions(
    WriteIndented = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ModelIndex))]
internal sealed partial class ModelIndexJsonContext : JsonSerializerContext;

/// <summary>
/// The options the index is written with.
/// </summary>
/// <remarks>
/// Declared apart from <see cref="ModelIndexJsonContext"/>: a static member reading
/// <c>Default.Options</c> from inside the context's own partial initializes before the generated
/// <c>Default</c> does, and fails as a <see cref="TypeInitializationException"/> wrapping a null
/// reference, which reads like a serializer fault rather than an ordering mistake.
/// </remarks>
public static class ModelIndexJson
{
    /// <summary>
    /// Type information for writing the index.
    /// </summary>
    /// <remarks>
    /// A source-generated context constructed over explicit options, rather than
    /// <c>JsonSerializer.Serialize(value, options)</c>, which is reflection-based and which the AOT
    /// gate rejects at build time with <c>IL2026</c>/<c>IL3050</c>.
    /// <para>
    /// The relaxed encoder matters because this artifact is meant to be reviewed: the default
    /// escapes every non-ASCII character as <c>\uXXXX</c>, which turns a diff of model names into
    /// something nobody can read.
    /// </para>
    /// </remarks>
    public static JsonTypeInfo<ModelIndex> Write { get; } =
        new ModelIndexJsonContext(new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }).ModelIndex;
}
