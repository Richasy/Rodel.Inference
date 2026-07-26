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
}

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
