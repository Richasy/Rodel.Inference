// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.IO.Pipelines;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Server;

/// <summary>An incoming OpenAI embeddings request.</summary>
internal sealed class EmbeddingsRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    /// <summary>A string or an array of strings.</summary>
    [JsonPropertyName("input")]
    public JsonElement? Input { get; set; }

    /// <summary><c>float</c> or <c>base64</c>.</summary>
    [JsonPropertyName("encoding_format")]
    public string? EncodingFormat { get; set; }
}

internal sealed class EmbeddingsResponseDto
{
    [JsonPropertyName("object")]
    public string Object { get; set; } = "list";

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("data")]
    public List<EmbeddingItemDto> Data { get; set; } = [];

    [JsonPropertyName("usage")]
    public EmbeddingUsageDto Usage { get; set; } = new();
}

internal readonly record struct EmbeddingVector(
    ReadOnlyMemory<float> Values,
    OpenAiEmbeddingsTranslator.Encoding Format);

internal sealed class EmbeddingVectorConverter : JsonConverter<EmbeddingVector>
{
    public override EmbeddingVector Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        => throw new NotSupportedException("Deserializing embedding response vectors is not supported.");

    public override void Write(Utf8JsonWriter writer, EmbeddingVector value, JsonSerializerOptions options)
    {
        ArgumentNullException.ThrowIfNull(writer);
        OpenAiEmbeddingsTranslator.WriteVector(writer, value.Values.Span, value.Format);
    }
}

internal sealed class EmbeddingItemDto
{
    [JsonPropertyName("object")]
    public string Object { get; set; } = "embedding";

    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>Either an array of numbers or a base64 string, per the request.</summary>
    [JsonPropertyName("embedding")]
    public EmbeddingVector Embedding { get; set; }
}

internal sealed class EmbeddingUsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    Converters = [typeof(EmbeddingVectorConverter)])]
[JsonSerializable(typeof(EmbeddingsRequestDto))]
[JsonSerializable(typeof(EmbeddingsResponseDto))]
internal sealed partial class EmbeddingsJsonContext : JsonSerializerContext;

/// <summary>Metadata for the embeddings surface, written with the relaxed encoder.</summary>
internal static class EmbeddingsJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for an incoming request.</summary>
    public static JsonTypeInfo<EmbeddingsRequestDto> Request { get; } = Info<EmbeddingsRequestDto>();

    /// <summary>Metadata for a response.</summary>
    public static JsonTypeInfo<EmbeddingsResponseDto> Response { get; } = Info<EmbeddingsResponseDto>();

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(EmbeddingsJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }

    private static JsonTypeInfo<T> Info<T>() => (JsonTypeInfo<T>)RelaxedOptions.GetTypeInfo(typeof(T));
}

/// <summary>
/// Translates between the OpenAI embeddings shape and this project's own.
/// </summary>
/// <remarks>
/// Pure on both sides, for the same reason the chat translator is: the compatibility that matters is
/// the bytes, and asserting them needs no socket.
/// </remarks>
internal static class OpenAiEmbeddingsTranslator
{
    /// <summary>The encoding a caller asked the vectors to be returned in.</summary>
    public enum Encoding
    {
        /// <summary>An array of JSON numbers.</summary>
        Float,

        /// <summary>Little-endian IEEE 754 float32 bytes, base64 encoded.</summary>
        Base64,
    }

    /// <summary>
    /// Reads an OpenAI embeddings request.
    /// </summary>
    /// <param name="request">The parsed body.</param>
    /// <returns>The canonical request and encoding, or the reason it was rejected.</returns>
    public static (EmbeddingRequest? Request, Encoding Format, string? Rejection) Read(
        EmbeddingsRequestDto request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var format = request.EncodingFormat switch
        {
            null or "" or "float" => Encoding.Float,
            "base64" => Encoding.Base64,
            _ => (Encoding?)null,
        };

        if (format is not { } encoding)
        {
            return (null, Encoding.Float, $"'{request.EncodingFormat}' is not a supported encoding_format.");
        }

        var inputs = request.Input switch
        {
            { ValueKind: JsonValueKind.String } single => [single.GetString() ?? string.Empty],
            { ValueKind: JsonValueKind.Array } many => ReadArray(many),
            _ => null,
        };

        if (inputs is null)
        {
            return (null, encoding, "'input' must be a string or an array of strings.");
        }

        if (inputs.Count == 0)
        {
            return (null, encoding, "'input' must not be empty.");
        }

        return (new EmbeddingRequest(inputs), encoding, null);
    }

    /// <summary>
    /// Renders vectors in the shape the caller asked for.
    /// </summary>
    /// <param name="result">The vectors the worker produced.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="format">The encoding the caller asked for.</param>
    /// <returns>The response.</returns>
    public static EmbeddingsResponseDto Write(EmbeddingResult result, string model, Encoding format)
    {
        ArgumentNullException.ThrowIfNull(result);

        var response = new EmbeddingsResponseDto
        {
            Model = model,
            Usage = new EmbeddingUsageDto
            {
                PromptTokens = result.Usage.PromptTokens,
                TotalTokens = result.Usage.PromptTokens,
            },
        };

        for (var index = 0; index < result.Vectors.Count; index++)
        {
            response.Data.Add(new EmbeddingItemDto
            {
                Index = index,
                Embedding = new EmbeddingVector(result.Vectors[index], format),
            });
        }

        return response;
    }

    /// <summary>
    /// Writes the embeddings response JSON directly to a <see cref="PipeWriter"/> without
    /// intermediate <see cref="MemoryStream"/>, <see cref="JsonDocument"/>, or DTO allocations.
    /// </summary>
    public static async Task WriteResponseAsync(
        PipeWriter output,
        EmbeddingResult result,
        string model,
        Encoding format,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(result);

        cancellationToken.ThrowIfCancellationRequested();

        const int FlushThreshold = 32 * 1024;
        using var writer = new Utf8JsonWriter(output, JsonShape.RelaxedWriterOptions);

        writer.WriteStartObject();
        writer.WriteString("object"u8, "list"u8);
        writer.WriteString("model"u8, model);
        writer.WriteStartArray("data"u8);

        for (var index = 0; index < result.Vectors.Count; index++)
        {
            writer.WriteStartObject();
            writer.WriteString("object"u8, "embedding"u8);
            writer.WriteNumber("index"u8, index);
            writer.WritePropertyName("embedding"u8);
            WriteVector(writer, result.Vectors[index].Span, format);
            writer.WriteEndObject();

            if (writer.BytesPending >= FlushThreshold)
            {
                writer.Flush();
                var pending = await output.FlushAsync(cancellationToken).ConfigureAwait(false);
                if (pending.IsCanceled)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                }
            }
        }

        writer.WriteEndArray();
        writer.WriteStartObject("usage"u8);
        writer.WriteNumber("prompt_tokens"u8, result.Usage.PromptTokens);
        writer.WriteNumber("total_tokens"u8, result.Usage.PromptTokens);
        writer.WriteEndObject();
        writer.WriteEndObject();
        writer.Flush();

        var finalFlush = await output.FlushAsync(cancellationToken).ConfigureAwait(false);
        if (finalFlush.IsCanceled)
        {
            cancellationToken.ThrowIfCancellationRequested();
        }
    }

    /// <summary>
    /// Writes a single vector directly as JSON numbers or little-endian float32 base64.
    /// </summary>
    /// <remarks>
    /// Base64 is mandatory for .NET clients: the official <c>OpenAI</c> package's
    /// <c>EmbeddingClient</c> sets <c>encoding_format = base64</c> on <em>every</em> request, in all
    /// three of its input overloads, and older releases threw outright on an array of numbers
    /// (ollama <see href="https://github.com/ollama/ollama/issues/6934">#6934</see>).
    /// </remarks>
    internal static void WriteVector(Utf8JsonWriter writer, ReadOnlySpan<float> vector, Encoding format)
    {
        if (format is Encoding.Base64)
        {
            if (BitConverter.IsLittleEndian)
            {
                writer.WriteBase64StringValue(MemoryMarshal.AsBytes(vector));
                return;
            }

            var byteLength = checked(vector.Length * sizeof(float));
            var rented = ArrayPool<byte>.Shared.Rent(byteLength);
            try
            {
                for (var index = 0; index < vector.Length; index++)
                {
                    BinaryPrimitives.WriteSingleLittleEndian(rented.AsSpan(index * sizeof(float)), vector[index]);
                }

                writer.WriteBase64StringValue(rented.AsSpan(0, byteLength));
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(rented);
            }

            return;
        }

        writer.WriteStartArray();
        for (var index = 0; index < vector.Length; index++)
        {
            writer.WriteNumberValue(vector[index]);
        }

        writer.WriteEndArray();
    }

    private static List<string>? ReadArray(JsonElement array)
    {
        var inputs = new List<string>();
        foreach (var item in array.EnumerateArray())
        {
            if (item.ValueKind is not JsonValueKind.String)
            {
                // Token-array input is part of the specification and is not supported here, so it
                // is refused rather than silently embedding the wrong thing.
                return null;
            }

            inputs.Add(item.GetString() ?? string.Empty);
        }

        return inputs;
    }
}
