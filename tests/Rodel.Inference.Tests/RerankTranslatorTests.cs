// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Text.Json;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class RerankTranslatorTests
{
    private static RerankResult Scores(params (int Index, double Score)[] documents)
        => new([.. documents.Select(document => new RerankedDocument(document.Index, document.Score))],
            new InferenceUsage(68, 0));

    private static string WriteJson(RerankResponseDto response)
        => JsonSerializer.Serialize(response, RerankJson.Response);

    [TestMethod]
    public void Read_RejectsAMissingQuery()
    {
        var (request, rejection) = RerankTranslator.Read(new RerankRequestDto
        {
            Documents = ["a"],
        });

        Assert.IsNull(request);
        Assert.AreEqual("'query' is required.", rejection);
    }

    [TestMethod]
    public void Read_RejectsAnEmptyDocumentList()
    {
        var (request, rejection) = RerankTranslator.Read(new RerankRequestDto
        {
            Query = "q",
            Documents = [],
        });

        Assert.IsNull(request);
        Assert.AreEqual("'documents' is required and must not be empty.", rejection);
    }

    [TestMethod]
    public void Read_RejectsATopNThatIsNotPositive()
    {
        // Clamping to one would answer a request nobody made; answering with an empty list would
        // read as "nothing was relevant", which is a different and worse lie.
        var (request, rejection) = RerankTranslator.Read(new RerankRequestDto
        {
            Query = "q",
            Documents = ["a"],
            TopN = 0,
        });

        Assert.IsNull(request);
        Assert.AreEqual("'top_n' must be greater than zero.", rejection);
    }

    [TestMethod]
    public void Read_AcceptsTheTextEmbeddingsInferenceSpelling()
    {
        var body = new RerankRequestDto
        {
            Query = "q",
            Texts = ["a", "b"],
        };

        var (request, rejection) = RerankTranslator.Read(body);

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
        Assert.AreEqual(2, request.Documents.Count);
        Assert.IsTrue(body.IsTextEmbeddingsInference);
    }

    [TestMethod]
    public void Read_TreatsADocumentsBodyAsTheJinaDialect()
    {
        var body = new RerankRequestDto
        {
            Query = "q",
            Documents = ["a"],
        };

        _ = RerankTranslator.Read(body);

        Assert.IsFalse(body.IsTextEmbeddingsInference);
    }

    [TestMethod]
    public void Write_OrdersByScoreDescending()
    {
        // The order is what the endpoint is for. A caller that takes the first result must not
        // depend on the order the worker's slots happened to finish in.
        var response = RerankTranslator.Write(
            Scores((0, -11.0), (1, 3.58), (2, -10.9)),
            new RerankRequestDto { Query = "q", Documents = ["a", "b", "c"] },
            "reranker");

        CollectionAssert.AreEqual(
            new[] { 1, 2, 0 },
            response.Results.Select(result => result.Index).ToArray());
    }

    [TestMethod]
    public void Write_PassesNegativeScoresThroughUnchanged()
    {
        // Measured on bge-reranker-v2-m3: a relevant document scores +3.59 and an irrelevant one
        // about -11. Normalising to [0, 1] would erase the difference between a BERT cross-encoder's
        // raw logit and a Qwen3 reranker's softmax output, which llama.cpp produces for that
        // architecture and no other.
        var response = RerankTranslator.Write(
            Scores((0, -10.9852)),
            new RerankRequestDto { Query = "q", Documents = ["a"] },
            "reranker");

        Assert.AreEqual(-10.9852, response.Results[0].RelevanceScore, 1e-9);
    }

    [TestMethod]
    public void Write_AppliesTopN()
    {
        var response = RerankTranslator.Write(
            Scores((0, 1.0), (1, 2.0), (2, 3.0)),
            new RerankRequestDto { Query = "q", Documents = ["a", "b", "c"], TopN = 2 },
            "reranker");

        Assert.AreEqual(2, response.Results.Count);
        Assert.AreEqual(2, response.Results[0].Index);
    }

    [TestMethod]
    public void Write_OmitsTheDocumentUnlessItWasAskedFor()
    {
        var response = RerankTranslator.Write(
            Scores((0, 1.0)),
            new RerankRequestDto { Query = "q", Documents = ["a"] },
            "reranker");

        Assert.IsNull(response.Results[0].Document);
        Assert.IsFalse(WriteJson(response).Contains("\"document\"", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Write_EchoesTheDocumentAsAnObjectWithText()
    {
        // An object rather than a bare string, which is the shape Jina returns and what Dify's Cohere
        // provider reads as `result.document.text` with no fallback.
        var response = RerankTranslator.Write(
            Scores((1, 3.0)),
            new RerankRequestDto
            {
                Query = "q",
                Documents = ["first", "second"],
                ReturnDocuments = true,
            },
            "reranker");

        Assert.AreEqual("second", response.Results[0].Document?.Text);
        Assert.IsTrue(WriteJson(response)
            .Contains("\"document\":{\"text\":\"second\"}", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Write_EchoesTheModelAndTheUsage()
    {
        var response = RerankTranslator.Write(
            Scores((0, 1.0)),
            new RerankRequestDto { Query = "q", Documents = ["a"] },
            "hf:gpustack/bge-reranker-v2-m3-GGUF:Q4_K_M");

        Assert.AreEqual("list", response.Object);
        Assert.AreEqual("hf:gpustack/bge-reranker-v2-m3-GGUF:Q4_K_M", response.Model);
        Assert.AreEqual(68, response.Usage.PromptTokens);
        Assert.AreEqual(68, response.Usage.TotalTokens);
    }

    [TestMethod]
    public void WriteTei_IsABareArrayWhoseScoreFieldIsNamedScore()
    {
        // The whole difference between the dialects, and the reason the response shape is decided by
        // the body rather than by the route.
        var results = RerankTranslator.WriteTei(
            Scores((0, -1.0), (1, 2.0)),
            new RerankRequestDto { Query = "q", Texts = ["a", "b"] });

        var json = JsonSerializer.Serialize(results, RerankJson.TeiResponse);

        Assert.AreEqual("[{\"index\":1,\"score\":2},{\"index\":0,\"score\":-1}]", json);
    }

    [TestMethod]
    public void WriteTei_ReturnsEveryDocumentWhenNoLimitWasAsked()
    {
        // LlamaIndex's TEI postprocessor asserts it received exactly as many scores as it sent
        // documents, so returning fewer raises inside the client rather than degrading the ranking.
        var results = RerankTranslator.WriteTei(
            Scores((0, 1.0), (1, 2.0), (2, 3.0)),
            new RerankRequestDto { Query = "q", Texts = ["a", "b", "c"] });

        Assert.AreEqual(3, results.Count);
    }

    [TestMethod]
    public void WriteTei_EchoesTextAsABareStringWhenAsked()
    {
        var results = RerankTranslator.WriteTei(
            Scores((0, 1.0)),
            new RerankRequestDto { Query = "q", Texts = ["only"], ReturnDocuments = true });

        Assert.AreEqual("only", results[0].Text);
    }

    [TestMethod]
    public void WriteTei_AnswersTheExactRequestDifysTeiProviderSends()
    {
        // {"query", "texts", "return_text": true}, and then `result["text"]` is read with no
        // fallback. Reading only the Jina spelling of the flag answers that client with a KeyError,
        // which is a compatibility failure no error message would explain.
        var body = JsonSerializer.Deserialize(
            """{"query":"q","texts":["alpha","beta"],"return_text":true}""",
            RerankJson.Request);

        Assert.IsNotNull(body);
        Assert.IsTrue(body.IsTextEmbeddingsInference);
        Assert.IsTrue(body.EchoesDocuments);

        var results = RerankTranslator.WriteTei(Scores((0, 1.0), (1, 2.0)), body);

        Assert.AreEqual(2, results.Count);
        Assert.AreEqual("beta", results[0].Text);
        Assert.AreEqual("alpha", results[1].Text);
    }

    [TestMethod]
    public void Write_OmitsTheEchoByDefaultEvenThoughJinaWouldNot()
    {
        // Jina's own API defaults return_documents to true. Not followed: every client measured that
        // does not need the echo maps back through `index` into the list it already holds, and Dify's
        // Jina provider and Jina's own demo client both send false explicitly. The callers that need
        // it ask for it.
        var body = JsonSerializer.Deserialize(
            """{"query":"q","documents":["alpha"]}""",
            RerankJson.Request);

        Assert.IsNotNull(body);
        Assert.IsFalse(body.EchoesDocuments);
        Assert.IsNull(RerankTranslator.Write(Scores((0, 1.0)), body, "m").Results[0].Document);
    }

    [TestMethod]
    public void Write_SurvivesAWorkerThatReportsAnIndexBeyondTheRequest()
    {
        // The worker's indices are validated on the way in, but the echo must not be the thing that
        // throws if that ever changes: an out-of-range index loses the text, not the score.
        var response = RerankTranslator.Write(
            Scores((7, 1.0)),
            new RerankRequestDto { Query = "q", Documents = ["a"], ReturnDocuments = true },
            "reranker");

        Assert.AreEqual(7, response.Results[0].Index);
        Assert.IsNull(response.Results[0].Document);
    }

    // ---- The worker a rerank request needs ----------------------------------------------------

    [TestMethod]
    public void Build_PassesTheRerankingFlagOnlyForARerankWorker()
    {
        // --reranking implies --embedding --pooling rank, and rank pooling replaces the pooling an
        // ordinary embedding model needs. Without the flag llama-server answers 501, "This server
        // does not support reranking".
        var embed = LlamaServerArguments.Build(
            "m.gguf",
            1,
            "k",
            new ModelLoadOptions { Purpose = WorkerPurpose.Embed });
        var rerank = LlamaServerArguments.Build(
            "m.gguf",
            1,
            "k",
            new ModelLoadOptions { Purpose = WorkerPurpose.Rerank });

        Assert.DoesNotContain("--reranking", embed);
        Assert.Contains("--reranking", rerank);
    }

    [TestMethod]
    public void CanReuse_RefusesToRerankWithAnEmbeddingWorker()
    {
        // The closest of the three purposes, and still a different process: rank pooling and mean
        // pooling are the same knob at different settings, so one worker cannot hold both.
        Assert.IsFalse(Core.SchedulerPolicy.CanReuse(
            new ModelLoadOptions { Purpose = WorkerPurpose.Embed },
            new ModelLoadOptions { Purpose = WorkerPurpose.Rerank },
            out var reason));

        StringAssert.Contains(reason, "purpose");
    }

    [TestMethod]
    public void CanReuse_AcceptsARerankWorkerForARerankRequest()
    {
        Assert.IsTrue(Core.SchedulerPolicy.CanReuse(
            new ModelLoadOptions { Purpose = WorkerPurpose.Rerank },
            new ModelLoadOptions { Purpose = WorkerPurpose.Rerank },
            out _));
    }
}
