// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>What a worker is built to do.</summary>
/// <remarks>
/// Not a hint. `llama-server` is launched with <c>--embeddings</c> to serve embeddings, and that
/// flag <em>restricts</em> the process to the embedding endpoints - the flag's own help text is
/// "restrict to only support embedding use case". A worker therefore does one job or the other, so
/// a model asked for both is two residents, and the reuse comparison has to be able to tell them
/// apart.
/// </remarks>
public enum WorkerPurpose
{
    /// <summary>Text generation: chat and completion.</summary>
    Generate,

    /// <summary>Embedding vectors only.</summary>
    Embed,

    /// <summary>
    /// Cross-encoder relevance scoring only.
    /// </summary>
    /// <remarks>
    /// A third purpose rather than a mode of <see cref="Embed"/>, because the backend cannot serve
    /// both from one process: <c>--reranking</c> means <c>--embedding --pooling rank</c>, and that
    /// pooling mode replaces the one an ordinary embedding model needs. llama-server refuses a
    /// rerank request outright unless it was launched that way — "This server does not support
    /// reranking. Start it with `--reranking`".
    /// </remarks>
    Rerank,

    /// <summary>Text-to-speech generation only.</summary>
    Synthesize,
}

/// <summary>One reranking request, independent of the wire protocol it arrived on.</summary>
/// <remarks>
/// <para>
/// Reranking is what a vector search cannot do. An embedding model encodes the query and each
/// document <em>separately</em>, so a document's vector can be computed once and stored; the price
/// is that the two are never read together. A cross-encoder reads the query and one document as a
/// single input and returns one number, which is far more accurate and cannot be precomputed — so it
/// is used to reorder the handful of candidates a vector search already narrowed to.
/// </para>
/// <para>
/// The documents are a list for the same reason embedding inputs are: the whole point is to score a
/// batch of candidates in one round trip.
/// </para>
/// </remarks>
/// <param name="Query">What the documents are being scored against.</param>
/// <param name="Documents">The candidates, in the caller's order.</param>
public sealed record RerankRequest(string Query, IReadOnlyList<string> Documents);

/// <summary>One document's score.</summary>
/// <remarks>
/// The index is into the request's document list, and it is the only way a caller can pair a score
/// with its text: the backend does not echo documents, and neither does this.
/// </remarks>
/// <param name="Index">Position of the document in the request.</param>
/// <param name="Score">
/// The model's relevance score, as the model produced it.
/// </param>
public readonly record struct RerankedDocument(int Index, double Score);

/// <summary>The scores a reranker produced.</summary>
/// <param name="Documents">Every document scored, in descending order of score.</param>
/// <param name="Usage">Token accounting for the whole batch.</param>
public sealed record RerankResult(
    IReadOnlyList<RerankedDocument> Documents,
    InferenceUsage Usage);

/// <summary>One embedding request, independent of the wire protocol it arrived on.</summary>
/// <remarks>
/// Inputs are a list because embedding a corpus one HTTP round trip at a time is the difference
/// between indexing a document in seconds and in minutes, and because every client sends batches.
/// </remarks>
/// <param name="Inputs">The texts to embed, in order.</param>
public sealed record EmbeddingRequest(IReadOnlyList<string> Inputs);

/// <summary>The vectors a model produced, in the order they were asked for.</summary>
/// <param name="Vectors">One vector per input.</param>
/// <param name="Usage">Token accounting for the whole batch.</param>
public sealed record EmbeddingResult(
    IReadOnlyList<ReadOnlyMemory<float>> Vectors,
    InferenceUsage Usage);
