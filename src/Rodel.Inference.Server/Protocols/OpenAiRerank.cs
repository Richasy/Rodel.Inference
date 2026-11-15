// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Server;

// The rerank wire shape, which OpenAI does not define. Jina published it, Cohere's v2 agrees on the
// fields that matter, and llama-server implements the same envelope — so it is the closest thing to
// a standard there is, and it is what LangChain's and LlamaIndex's rerank clients already read.

/// <summary>An incoming rerank request.</summary>
/// <remarks>
/// Two dialects arrive at this shape, and which one is in use is decided by the body rather than by
/// the route — the same rule llama-server applies. A request carrying <c>texts</c> is the Text
/// Embeddings Inference dialect and is answered with a bare array whose score field is named
/// <c>score</c>; a request carrying <c>documents</c> is the Jina dialect and is answered with the
/// envelope. Both are in real use: ragflow's HuggingFace provider and LlamaIndex's TEI
/// postprocessor speak the first, everything else speaks the second.
/// </remarks>
internal sealed class RerankRequestDto
{
    [JsonPropertyName("model")]
    public string? Model { get; set; }

    [JsonPropertyName("query")]
    public string? Query { get; set; }

    [JsonPropertyName("documents")]
    public List<string>? Documents { get; set; }

    /// <summary>The Text Embeddings Inference spelling of <see cref="Documents"/>.</summary>
    [JsonPropertyName("texts")]
    public List<string>? Texts { get; set; }

    /// <summary>How many of the top results to return; all of them when absent.</summary>
    [JsonPropertyName("top_n")]
    public int? TopN { get; set; }

    /// <summary>
    /// Whether to echo each document beside its score.
    /// </summary>
    /// <remarks>
    /// Honoured here and absent from llama-server, which returns indices only. It is not optional:
    /// Dify's Cohere provider sends <c>return_documents=True</c> and then reads
    /// <c>result.document.text</c> with no fallback, so a server that ignores the parameter fails
    /// that integration with an attribute error rather than a bad ranking.
    /// <para>
    /// Defaults to false even though Jina's own API defaults it to true. Every client measured that
    /// does not need the echo maps back through <c>index</c> into the list it already has —
    /// LangChain, LlamaIndex, RAGFlow and Open WebUI all do — and Dify's Jina provider and Jina's own
    /// demo client both send <c>false</c> explicitly. Echoing by default would double the response
    /// for everybody to serve the callers who ask.
    /// </para>
    /// </remarks>
    [JsonPropertyName("return_documents")]
    public bool ReturnDocuments { get; set; }

    /// <summary>The Text Embeddings Inference spelling of <see cref="ReturnDocuments"/>.</summary>
    /// <remarks>
    /// A separate field rather than an alias because it is separately load-bearing: Dify's
    /// HuggingFace TEI provider sends <c>{"query", "texts", "return_text": true}</c> and then reads
    /// <c>result["text"]</c> unconditionally, so reading only the Jina spelling answers that client
    /// with a <c>KeyError</c>. Accepted on both dialects — a caller that asked for the text under
    /// either name meant the same thing.
    /// </remarks>
    [JsonPropertyName("return_text")]
    public bool ReturnText { get; set; }

    /// <summary>Whether this request is in the Text Embeddings Inference dialect.</summary>
    [JsonIgnore]
    public bool IsTextEmbeddingsInference => Texts is not null;

    /// <summary>Whether the caller asked for the documents to be echoed, under either spelling.</summary>
    [JsonIgnore]
    public bool EchoesDocuments => ReturnDocuments || ReturnText;

    /// <summary>The documents to score, whichever spelling they arrived under.</summary>
    [JsonIgnore]
    public List<string>? Candidates => Texts ?? Documents;
}

internal sealed class RerankResponseDto
{
    [JsonPropertyName("object")]
    public string Object { get; set; } = "list";

    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    [JsonPropertyName("results")]
    public List<RerankResultDto> Results { get; set; } = [];

    [JsonPropertyName("usage")]
    public RerankUsageDto Usage { get; set; } = new();
}

internal sealed class RerankResultDto
{
    /// <summary>The document's position in the request, which is how a caller pairs it with text.</summary>
    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>
    /// The model's score, passed through unchanged.
    /// </summary>
    /// <remarks>
    /// Not normalised. A BERT cross-encoder emits a raw logit — routinely negative, unbounded — and
    /// a Qwen3 reranker emits a softmax output in [0, 1], because llama.cpp applies
    /// <c>ggml_soft_max</c> for that architecture and no other. Squashing both into one range would
    /// erase a difference the models intend, and a caller's threshold has to be tuned per model
    /// either way.
    /// </remarks>
    [JsonPropertyName("relevance_score")]
    public double RelevanceScore { get; set; }

    [JsonPropertyName("document")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RerankDocumentDto? Document { get; set; }
}

/// <summary>An echoed document.</summary>
/// <remarks>
/// An object with a <c>text</c> field rather than a bare string, which is the shape Jina returns and
/// the one LangChain's reranker clients read.
/// </remarks>
internal sealed class RerankDocumentDto
{
    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;
}

internal sealed class RerankUsageDto
{
    [JsonPropertyName("prompt_tokens")]
    public int PromptTokens { get; set; }

    [JsonPropertyName("total_tokens")]
    public int TotalTokens { get; set; }
}

/// <summary>One score in the Text Embeddings Inference dialect.</summary>
/// <remarks>
/// A different field name for the same number, and a bare array instead of an envelope. Not a shape
/// worth inventing, but it is the one two named clients send, and answering them with 400 would be
/// a compatibility gap nobody could diagnose from the error.
/// </remarks>
internal sealed class TeiRerankResultDto
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("score")]
    public double Score { get; set; }

    [JsonPropertyName("text")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Text { get; set; }
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.Never)]
[JsonSerializable(typeof(RerankRequestDto))]
[JsonSerializable(typeof(RerankResponseDto))]
[JsonSerializable(typeof(List<TeiRerankResultDto>))]
internal sealed partial class RerankJsonContext : JsonSerializerContext;

/// <summary>Metadata for the rerank surface, written with the relaxed encoder.</summary>
internal static class RerankJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for an incoming request.</summary>
    public static JsonTypeInfo<RerankRequestDto> Request { get; } = Info<RerankRequestDto>();

    /// <summary>Metadata for a response.</summary>
    public static JsonTypeInfo<RerankResponseDto> Response { get; } = Info<RerankResponseDto>();

    /// <summary>Metadata for a Text Embeddings Inference response, which is a bare array.</summary>
    public static JsonTypeInfo<List<TeiRerankResultDto>> TeiResponse { get; }
        = Info<List<TeiRerankResultDto>>();

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(RerankJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }

    private static JsonTypeInfo<T> Info<T>() => (JsonTypeInfo<T>)RelaxedOptions.GetTypeInfo(typeof(T));
}

/// <summary>
/// Translates between the rerank wire shape and this project's own.
/// </summary>
/// <remarks>
/// Pure on both sides, like every other surface here: the compatibility that matters is the bytes,
/// and asserting them needs no socket.
/// </remarks>
internal static class RerankTranslator
{
    /// <summary>Reads a request into the canonical shape.</summary>
    /// <param name="request">The parsed request body.</param>
    /// <returns>The canonical request, or the reason it was rejected.</returns>
    public static (RerankRequest? Request, string? Rejection) Read(RerankRequestDto request)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.Query is not { Length: > 0 } query)
        {
            return (null, "'query' is required.");
        }

        if (request.Candidates is not { Count: > 0 } documents)
        {
            return (null, "'documents' is required and must not be empty.");
        }

        if (documents.Any(document => document is null))
        {
            return (null, "'documents' must not contain nulls.");
        }

        // Rejected rather than clamped. A caller asking for the top zero of anything has made a
        // mistake, and answering with an empty list would look like "nothing was relevant".
        if (request.TopN is { } topN && topN <= 0)
        {
            return (null, "'top_n' must be greater than zero.");
        }

        return (new RerankRequest(query, documents), null);
    }

    /// <summary>Writes a canonical result as the response a client reads.</summary>
    /// <param name="result">What the worker scored.</param>
    /// <param name="request">The request, for the documents and the options it carried.</param>
    /// <param name="model">The model name to echo.</param>
    /// <returns>The response body.</returns>
    public static RerankResponseDto Write(RerankResult result, RerankRequestDto request, string model)
    {
        ArgumentNullException.ThrowIfNull(result);
        ArgumentNullException.ThrowIfNull(request);

        var documents = request.Candidates ?? [];
        var response = new RerankResponseDto
        {
            Model = model,
            Usage = new RerankUsageDto
            {
                PromptTokens = result.Usage.PromptTokens,
                TotalTokens = result.Usage.TotalTokens,
            },
        };

        foreach (var document in Ranked(result, request))
        {
            response.Results.Add(new RerankResultDto
            {
                Index = document.Index,
                RelevanceScore = document.Score,
                Document = request.EchoesDocuments && document.Index < documents.Count
                    ? new RerankDocumentDto { Text = documents[document.Index] }
                    : null,
            });
        }

        return response;
    }

    /// <summary>Writes a canonical result in the Text Embeddings Inference dialect.</summary>
    /// <param name="result">What the worker scored.</param>
    /// <param name="request">The request, for the documents and the options it carried.</param>
    /// <returns>The bare array that dialect expects.</returns>
    /// <remarks>
    /// Nothing is truncated unless the caller asked. LlamaIndex's TEI postprocessor asserts that it
    /// received exactly as many scores as it sent documents, so returning fewer crashes it — and it
    /// does not send <c>top_n</c>, so there is never a reason to.
    /// </remarks>
    public static List<TeiRerankResultDto> WriteTei(RerankResult result, RerankRequestDto request)
    {
        ArgumentNullException.ThrowIfNull(result);
        ArgumentNullException.ThrowIfNull(request);

        var documents = request.Candidates ?? [];

        return
        [
            .. Ranked(result, request).Select(document => new TeiRerankResultDto
            {
                Index = document.Index,
                Score = document.Score,
                Text = request.EchoesDocuments && document.Index < documents.Count
                    ? documents[document.Index]
                    : null,
            }),
        ];
    }

    /// <summary>
    /// Orders the scores and applies the caller's limit.
    /// </summary>
    /// <remarks>
    /// Sorted here as well as by the backend: the order is what the endpoint is for, and a caller
    /// that takes the first result must not depend on a detail of the worker's batching. Truncation
    /// happens here rather than in the request to the backend because every document has to be
    /// scored to know which the best few are — asking for fewer would save nothing and would make
    /// the canonical result depend on a presentation choice.
    /// </remarks>
    private static IEnumerable<RerankedDocument> Ranked(RerankResult result, RerankRequestDto request)
        => result.Documents
            .OrderByDescending(document => document.Score)
            .Take(request.TopN ?? result.Documents.Count);
}
