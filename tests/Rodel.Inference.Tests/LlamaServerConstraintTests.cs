// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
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
}
