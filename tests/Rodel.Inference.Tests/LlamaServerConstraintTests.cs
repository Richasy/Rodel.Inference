// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Diagnostics;
using System.Text.Json;
using ChatMessage = Rodel.Inference.ChatMessage;
using ChatRole = Rodel.Inference.ChatRole;

namespace Rodel.Inference.Tests;

/// <summary>
/// What a constraint turns into on the way to the worker, and what a worker's refusal turns into
/// on the way back.
/// </summary>
/// <remarks>
/// Both directions of one round trip. A constraint the reader accepts and the worker never
/// receives is unconstrained output nobody asked for; a refusal the worker states clearly and this
/// process garbles is a caller left to guess which of its own fields was wrong.
/// </remarks>
[TestClass]
public sealed class LlamaServerConstraintTests
{
    private static string Serialize(InferenceRequest request)
    {
        var dto = LlamaServerWorker.BuildRequest(request);
        return JsonSerializer.Serialize(dto, LlamaServerRequestContext.Default.ChatRequestDto);
    }

    [TestMethod]
    public void BuildRequest_SendsAGrammarAsTheWorkersOwnField()
    {
        // The field llama-server reads on this route. Asserting the serialized bytes rather than
        // the DTO is the point: a property that is set and never serialized is the defect being
        // pinned. The value is read back rather than matched literally because this context uses
        // the default encoder, which spells a quotation mark \u0022.
        const string Gbnf = "root ::= \"yes\" | \"no\"";

        var json = Serialize(new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "hello")],
            Constraint: new OutputConstraint.Grammar(Gbnf)));

        StringAssert.Contains(json, "\"grammar\":");

        using var parsed = JsonDocument.Parse(json);
        Assert.AreEqual(Gbnf, parsed.RootElement.GetProperty("grammar").GetString());
    }

    [TestMethod]
    public void BuildRequest_OmitsAGrammarWhenThereIsNone()
    {
        var json = Serialize(new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hello")]));

        Assert.IsFalse(json.Contains("\"grammar\"", StringComparison.Ordinal));
    }

    [TestMethod]
    public void DescribeFailure_ReducesTheWorkersEnvelopeToItsSentence()
    {
        // Measured against a real worker: a grammar that will not parse is answered with exactly
        // this shape. Passing it through whole lands a second JSON document inside the message of
        // the one this daemon renders.
        var described = LlamaServerWorker.DescribeFailure(
            """{"error":{"code":400,"message":"Failed to initialize samplers: failed to parse grammar","type":"invalid_request_error"}}""");

        Assert.AreEqual("Failed to initialize samplers: failed to parse grammar", described);
    }

    [TestMethod]
    public void DescribeFailure_KeepsABodyThatIsNotAnEnvelope()
    {
        // A worker that died mid-answer can write anything at all, and the body is still the most
        // informative thing available.
        Assert.AreEqual("terminate called after throwing", LlamaServerWorker.DescribeFailure("terminate called after throwing"));
        Assert.AreEqual("{\"unexpected\":true}", LlamaServerWorker.DescribeFailure("{\"unexpected\":true}"));
        Assert.AreEqual(string.Empty, LlamaServerWorker.DescribeFailure(string.Empty));
    }

    [TestMethod]
    public void BuildRequest_SerializesPlainJsonConstraintAsJsonObjectResponseFormat()
    {
        var json = Serialize(new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "return json")],
            Constraint: new OutputConstraint.Json()));

        using var parsed = JsonDocument.Parse(json);
        Assert.IsTrue(parsed.RootElement.TryGetProperty("response_format", out var format));
        Assert.AreEqual("json_object", format.GetProperty("type").GetString());
        Assert.IsFalse(parsed.RootElement.TryGetProperty("json_schema", out _));
        Assert.IsFalse(parsed.RootElement.TryGetProperty("grammar", out _));
    }

    [TestMethod]
    public void BuildRequest_MapsBadJsonInSchemaAndToolParametersToArgumentException()
    {
        var badSchema = new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "hello")],
            Constraint: new OutputConstraint.JsonSchema("{ not valid json"));

        var schemaError = Assert.ThrowsExactly<ArgumentException>(() => LlamaServerWorker.BuildRequest(badSchema));
        StringAssert.Contains(schemaError.Message, "Invalid JSON");

        var badTool = new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "hello")],
            Tools: [new ToolDefinition("lookup", "desc", "{ broken")]);

        var toolError = Assert.ThrowsExactly<ArgumentException>(() => LlamaServerWorker.BuildRequest(badTool));
        StringAssert.Contains(toolError.Message, "Invalid JSON");
    }

    [TestMethod]
    public void ParseEmbeddings_EnforcesStrictCountIndexNullEmptyAndDimensionValidation()
    {
        // Out-of-order valid batch is reordered by index.
        var valid = LlamaServerWorker.ParseEmbeddings(
            new EmbeddingResponseDto
            {
                Data =
                [
                    new EmbeddingDataDto { Index = 1, Embedding = [3f, 4f] },
                    new EmbeddingDataDto { Index = 0, Embedding = [1f, 2f] },
                ],
            },
            expectedCount: 2);

        CollectionAssert.AreEqual(new[] { 1f, 2f }, valid[0].ToArray());
        CollectionAssert.AreEqual(new[] { 3f, 4f }, valid[1].ToArray());

        // Count mismatch.
        Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto { Data = [new EmbeddingDataDto { Index = 0, Embedding = [1f] }] },
                expectedCount: 2));

        // Duplicate index.
        Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto
                {
                    Data =
                    [
                        new EmbeddingDataDto { Index = 0, Embedding = [1f, 2f] },
                        new EmbeddingDataDto { Index = 0, Embedding = [3f, 4f] },
                    ],
                },
                expectedCount: 2));

        // Out-of-range index.
        Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto
                {
                    Data = [new EmbeddingDataDto { Index = 1, Embedding = [1f] }],
                },
                expectedCount: 1));

        // Null vector.
        Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto
                {
                    Data = [new EmbeddingDataDto { Index = 0, Embedding = null }],
                },
                expectedCount: 1));

        // Empty vector.
        Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto
                {
                    Data = [new EmbeddingDataDto { Index = 0, Embedding = [] }],
                },
                expectedCount: 1));

        // Inconsistent dimensions across vectors in the same batch.
        var dimError = Assert.ThrowsExactly<InvalidOperationException>(() =>
            LlamaServerWorker.ParseEmbeddings(
                new EmbeddingResponseDto
                {
                    Data =
                    [
                        new EmbeddingDataDto { Index = 0, Embedding = [1f, 2f, 3f] },
                        new EmbeddingDataDto { Index = 1, Embedding = [4f, 5f] },
                    ],
                },
                expectedCount: 2));
        StringAssert.Contains(dimError.Message, "dimension");
    }

    [TestMethod]
    public async Task InferAsync_MapsInvalidSchemaJsonToInvalidRequestAndDisposeAwaitsChildExit()
    {
        var startInfo = OperatingSystem.IsWindows()
            ? new ProcessStartInfo("pwsh", "-NoProfile -Command \"Start-Sleep -Seconds 60\"") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true }
            : new ProcessStartInfo("/bin/sh", "-c \"sleep 60\"") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };

        var process = SupervisedChildProcess.Start(
            startInfo,
            new SupervisedChildProcessOptions { DrainStandardOutput = true, DrainStandardError = true });

        using var http = new HttpClient(new ThrowingHandler());
        var worker = new LlamaServerWorker(
            new ModelId { Name = "test" },
            new ModelLoadOptions(),
            process,
            http,
            new Uri("http://127.0.0.1:1/"),
            new LlamaServerMemoryReport());

        try
        {
            var badSchemaEvents = new List<InferenceEvent>();
            await foreach (var evt in worker.InferAsync(new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "hi")],
                Constraint: new OutputConstraint.JsonSchema("{ broken"))))
            {
                badSchemaEvents.Add(evt);
            }

            var invalidFailure = badSchemaEvents.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, invalidFailure.Error.Kind);

            var transportEvents = new List<InferenceEvent>();
            await foreach (var evt in worker.InferAsync(new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "hi")])))
            {
                transportEvents.Add(evt);
            }

            var transportFailure = transportEvents.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.WorkerCrashed, transportFailure.Error.Kind);
        }
        finally
        {
            await worker.DisposeAsync();
        }

        Assert.IsTrue(process.HasExited, "Worker disposal must terminate and await the supervised child process.");
        Assert.IsFalse(worker.IsHealthy);
    }

    private sealed class ThrowingHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            throw new IOException("simulated transport break");
    }
}
