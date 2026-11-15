// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;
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

internal sealed class EmbeddingItemDto
{
    [JsonPropertyName("object")]
    public string Object { get; set; } = "embedding";

    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>Either an array of numbers or a base64 string, per the request.</summary>
    [JsonPropertyName("embedding")]
    public JsonElement Embedding { get; set; }
}

internal sealed class EmbeddingUsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.Never)]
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
                Embedding = format is Encoding.Base64
                    ? ToBase64Element(result.Vectors[index].Span)
                    : ToNumbers(result.Vectors[index].Span),
            });
        }

        return response;
    }

    /// <summary>
    /// Packs a vector as base64 of little-endian float32, which is what OpenAI returns.
    /// </summary>
    /// <remarks>
    /// Not an optional nicety for a .NET-first project: the official <c>OpenAI</c> package's
    /// <c>EmbeddingClient</c> sets <c>encoding_format = base64</c> on <em>every</em> request, in all
    /// three of its input overloads, and older releases threw outright on an array of numbers.
    /// Ignoring the parameter is ollama
    /// <see href="https://github.com/ollama/ollama/issues/6934">#6934</see>.
    /// </remarks>
    private static JsonElement ToBase64Element(ReadOnlySpan<float> vector)
    {
        var bytes = new byte[vector.Length * sizeof(float)];
        for (var index = 0; index < vector.Length; index++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(index * sizeof(float)), vector[index]);
        }

        return Element(writer => writer.WriteStringValue(Convert.ToBase64String(bytes)));
    }

    private static JsonElement ToNumbers(ReadOnlySpan<float> vector)
    {
        // Copied out because a span cannot be captured by the writer callback.
        var values = vector.ToArray();

        return Element(writer =>
        {
            writer.WriteStartArray();
            foreach (var value in values)
            {
                writer.WriteNumberValue(value);
            }

            writer.WriteEndArray();
        });
    }

    // Written rather than serialized: JsonSerializer.SerializeToElement is reflection-based and the
    // executable publishes with NativeAOT, which rejects it at build time.
    private static JsonElement Element(Action<Utf8JsonWriter> write)
    {
        var buffer = new System.IO.MemoryStream();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            write(writer);
        }

        using var document = JsonDocument.Parse(buffer.ToArray());
        return document.RootElement.Clone();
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
