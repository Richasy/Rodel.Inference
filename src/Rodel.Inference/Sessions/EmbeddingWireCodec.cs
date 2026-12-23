// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Encodes embedding requests and enforces strict O(n) validation on embedding responses without
/// sorting or intermediate lists.
/// </summary>
internal static class EmbeddingWireCodec
{
    public static WireEmbeddingsRequest ToWire(string model, EmbeddingRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Inputs);

        return new WireEmbeddingsRequest
        {
            Model = model,
            Input = [.. request.Inputs],
        };
    }

    public static async ValueTask<EmbeddingResult> ReadResponseAsync(
        Stream stream,
        int expectedCount,
        CancellationToken cancellationToken)
    {
        WireEmbeddingsResponse? parsed;
        try
        {
            parsed = await JsonSerializer
                .DeserializeAsync(stream, ClientWireContext.Default.WireEmbeddingsResponse, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            throw DaemonErrorMapper.InvalidEmbeddings(
                $"The service returned invalid embeddings JSON: {failure.Message}");
        }

        return Parse(parsed, expectedCount);
    }

    public static EmbeddingResult Parse(WireEmbeddingsResponse? parsed, int expectedCount)
    {
        if (parsed?.Data is not { } data)
        {
            throw DaemonErrorMapper.InvalidEmbeddings("The service returned no embeddings.");
        }

        if (data.Count != expectedCount)
        {
            throw DaemonErrorMapper.InvalidEmbeddings(
                $"The service returned {data.Count} embeddings for a batch of {expectedCount} inputs.");
        }

        var usage = new InferenceUsage(parsed.Usage?.PromptTokens ?? 0, 0);
        if (expectedCount == 0)
        {
            return new EmbeddingResult([], usage);
        }

        var vectors = new ReadOnlyMemory<float>[expectedCount];
        var seen = new bool[expectedCount];
        var expectedDimension = -1;

        foreach (var item in data)
        {
            if (item is null)
            {
                throw DaemonErrorMapper.InvalidEmbeddings("The service returned a null embedding entry.");
            }

            if (item.Index < 0 || item.Index >= expectedCount)
            {
                throw DaemonErrorMapper.InvalidEmbeddings(
                    $"The service reported embedding index {item.Index} for a batch of {expectedCount}.");
            }

            if (seen[item.Index])
            {
                throw DaemonErrorMapper.InvalidEmbeddings(
                    $"The service reported duplicate embedding index {item.Index}.");
            }

            if (item.Embedding is null)
            {
                throw DaemonErrorMapper.InvalidEmbeddings(
                    $"The service returned a null embedding vector at index {item.Index}.");
            }

            if (item.Embedding.Length == 0)
            {
                throw DaemonErrorMapper.InvalidEmbeddings(
                    $"The service returned an empty embedding vector at index {item.Index}.");
            }

            if (expectedDimension < 0)
            {
                expectedDimension = item.Embedding.Length;
            }
            else if (item.Embedding.Length != expectedDimension)
            {
                throw DaemonErrorMapper.InvalidEmbeddings(
                    $"The service returned inconsistent embedding dimensions ({item.Embedding.Length} vs {expectedDimension}) at index {item.Index}.");
            }

            seen[item.Index] = true;
            vectors[item.Index] = item.Embedding;
        }

        return new EmbeddingResult(vectors, usage);
    }
}
