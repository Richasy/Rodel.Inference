// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;

using Rodel.Inference.Core;

using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference.Tests;

/// <summary>A session that replays a scripted canonical stream, with no worker and no service.</summary>
internal sealed class ScriptedSession : IInferenceSession
{
    private readonly IReadOnlyList<InferenceEvent> _events;

    public ScriptedSession(params InferenceEvent[] events) => _events = events;

    public Uri? Endpoint { get; init; }

    /// <summary>Every model name this session was asked to serve, in order.</summary>
    public List<string> Requested { get; } = [];

    /// <summary>The requests it received, so translation can be asserted from the other side.</summary>
    public List<InferenceRequest> Received { get; } = [];

    public List<SpeechSynthesisRequest> ReceivedSpeech { get; } = [];

    public bool Available { get; init; } = true;

    public ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default)
        => ValueTask.FromResult<IReadOnlyList<string>>(Available ? ["hf:owner/repo:Q4_0"] : []);

    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Requested.Add(model);
        Received.Add(request);

        foreach (var evt in _events)
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return evt;
            await Task.Yield();
        }
    }

    public ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        Requested.Add(model);

        ReadOnlyMemory<float>[] vectors = [.. request.Inputs.Select((_, index) => new ReadOnlyMemory<float>([index, 0.5f]))];
        return ValueTask.FromResult(new EmbeddingResult(vectors, new InferenceUsage(6, 0)));
    }

    public ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        string model,
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default)
    {
        Requested.Add(model);
        ReceivedSpeech.Add(request);
        return ValueTask.FromResult(new SpeechSynthesisResult(
            "RIFF\0\0\0\0WAVE"u8.ToArray(),
            "audio/wav",
            TimeSpan.FromSeconds(2),
            TimeSpan.FromSeconds(1)));
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

/// <summary>
/// What <c>Microsoft.Extensions.AI</c> requires of an implementation, asserted directly.
/// </summary>
/// <remarks>
/// These are the behaviours its own conformance suite checks and that its middleware relies on. Each
/// one is cheap to get subtly wrong and invisible until a consumer's tool never runs or their token
/// counts are empty.
/// </remarks>
[TestClass]
public sealed class InferenceChatClientTests
{
    private const string Model = "hf:owner/repo:Q4_0";

    private static InferenceEvent.Started Started()
        => new("chatcmpl-1", new ModelId { Name = Model }, DateTimeOffset.FromUnixTimeSeconds(1_785_000_000));

    private static IChatClient Client(ScriptedSession session) => new InferenceChatClient(session, Model);

    [TestMethod]
    public void MatchesAvailableModel_TreatsAnOmittedTagAsLatest()
    {
        Assert.IsTrue(InferenceEngine.MatchesAvailableModel(
            "hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base:latest"));
        Assert.IsFalse(InferenceEngine.MatchesAvailableModel(
            "hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base:Q8_0"));
    }

    private static async Task<List<ChatResponseUpdate>> CollectAsync(IChatClient client, string prompt = "hi")
    {
        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in client.GetStreamingResponseAsync(prompt))
        {
            updates.Add(update);
        }

        return updates;
    }

    /// <summary>
    /// The library starts a new message whenever the role, author or message id changes, so updates
    /// that disagree fold into several assistant messages. This is what the conformance suite's
    /// <c>GetStreamingResponseAsync_AppendToHistory</c> asserts.
    /// </summary>
    [TestMethod]
    public async Task Streaming_FoldsIntoExactlyOneAssistantMessage()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.TextDelta("Hello"),
            new InferenceEvent.TextDelta(", world"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(4, 2)));

        var response = (await CollectAsync(Client(session))).ToChatResponse();

        Assert.AreEqual(1, response.Messages.Count);
        Assert.AreEqual(MeaiChatRole.Assistant, response.Messages[0].Role);
        Assert.AreEqual("Hello, world", response.Text);
    }

    [TestMethod]
    public async Task Streaming_RepeatsOneResponseAndMessageIdOnEveryUpdate()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.TextDelta("a"),
            new InferenceEvent.TextDelta("b"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        var updates = await CollectAsync(Client(session));

        Assert.IsTrue(updates.Count > 1);
        Assert.IsTrue(updates.TrueForAll(u => u.ResponseId == "chatcmpl-1"));
        Assert.IsTrue(updates.TrueForAll(u => u.MessageId == "chatcmpl-1"));
        Assert.IsTrue(updates.TrueForAll(u => u.ModelId == Model));
    }

    /// <summary>
    /// There is no usage property on an update; the counts travel as content. A consumer that never
    /// receives a <see cref="UsageContent"/> has no token accounting at all.
    /// </summary>
    [TestMethod]
    public async Task Streaming_ReportsUsageAsContent()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(11, 4)));

        var updates = await CollectAsync(Client(session));
        var usage = updates.SelectMany(u => u.Contents).OfType<UsageContent>().Single();

        Assert.AreEqual(11, usage.Details.InputTokenCount);
        Assert.AreEqual(4, usage.Details.OutputTokenCount);
        Assert.AreEqual(15, usage.Details.TotalTokenCount);
    }

    /// <summary>
    /// The library expects one complete call, not the fragments the wire carries.
    /// <c>FunctionInvokingChatClient</c> will not run anything less.
    /// </summary>
    [TestMethod]
    public async Task Streaming_EmitsOneCompleteFunctionCall()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"city\""),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", ":\"Paris\"}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null));

        var updates = await CollectAsync(Client(session));
        var calls = updates.SelectMany(u => u.Contents).OfType<FunctionCallContent>().ToList();

        Assert.AreEqual(1, calls.Count);
        Assert.AreEqual("call_1", calls[0].CallId);
        Assert.AreEqual("get_weather", calls[0].Name);
        Assert.AreEqual("Paris", calls[0].Arguments!["city"]?.ToString());
    }

    [TestMethod]
    public async Task Streaming_KeepsParallelCallsApart()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"x\":1}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"y\":2}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null));

        var calls = (await CollectAsync(Client(session)))
            .SelectMany(u => u.Contents).OfType<FunctionCallContent>().ToList();

        Assert.AreEqual(2, calls.Count);
        Assert.AreEqual("first", calls[0].Name);
        Assert.AreEqual("second", calls[1].Name);
        Assert.AreEqual("1", calls[0].Arguments!["x"]?.ToString());
        Assert.AreEqual("2", calls[1].Arguments!["y"]?.ToString());
    }

    /// <summary>
    /// Clients branch on the finish reason to decide whether to run a tool, so a turn that produced
    /// a call reports <c>ToolCalls</c> whatever stopped generation.
    /// </summary>
    [TestMethod]
    public async Task Streaming_ReportsToolCallsAsTheFinishReasonWhenevorACallWasMade()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.ToolCallStarted("call_1", 0, "search"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        var updates = await CollectAsync(Client(session));

        Assert.AreEqual(ChatFinishReason.ToolCalls, updates[^1].FinishReason);
    }

    [TestMethod]
    public async Task Streaming_ReportsLength()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.TextDelta("cut"),
            new InferenceEvent.Completed(InferenceFinishReason.Length, null));

        Assert.AreEqual(ChatFinishReason.Length, (await CollectAsync(Client(session)))[^1].FinishReason);
    }

    [TestMethod]
    public async Task Streaming_SeparatesReasoningFromTheAnswer()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.ReasoningDelta("weighing it up"),
            new InferenceEvent.TextDelta("the answer"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        var response = (await CollectAsync(Client(session))).ToChatResponse();

        Assert.AreEqual("the answer", response.Text);
        Assert.AreEqual(
            "weighing it up",
            response.Messages[0].Contents.OfType<TextReasoningContent>().Single().Text);
    }

    /// <summary>
    /// The complete and streaming shapes are answered from one path, so they cannot disagree about
    /// the finish reason, the usage or which contents ended up in the message.
    /// </summary>
    [TestMethod]
    public async Task GetResponseAsync_MatchesTheStreamedResult()
    {
        InferenceEvent[] events =
        [
            Started(),
            new InferenceEvent.TextDelta("one "),
            new InferenceEvent.TextDelta("two"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(3, 2)),
        ];

        var streamed = (await CollectAsync(Client(new ScriptedSession(events)))).ToChatResponse();
        var complete = await Client(new ScriptedSession(events)).GetResponseAsync("hi");

        Assert.AreEqual(streamed.Text, complete.Text);
        Assert.AreEqual(streamed.FinishReason, complete.FinishReason);
        Assert.AreEqual(3, complete.Usage!.InputTokenCount);
        Assert.AreEqual(5, complete.Usage.TotalTokenCount);
    }

    [TestMethod]
    public async Task Streaming_ThrowsWhenTheStreamFails()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "the worker exited")));

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(() => CollectAsync(Client(session)));

        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, failure.Error.Kind);
    }

    /// <summary>
    /// An async iterator does not observe its own cancellation token, so a translator that only
    /// forwards it keeps producing updates for a consumer that has gone away.
    /// </summary>
    [TestMethod]
    public async Task Streaming_StopsWhenTheConsumerCancels()
    {
        var session = new ScriptedSession(
            Started(),
            new InferenceEvent.TextDelta("a"),
            new InferenceEvent.TextDelta("b"),
            new InferenceEvent.TextDelta("c"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        using var cancellation = new CancellationTokenSource();
        var seen = 0;

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var update in Client(session)
                .GetStreamingResponseAsync("hi", cancellationToken: cancellation.Token))
            {
                seen++;
                await cancellation.CancelAsync();
            }
        });

        Assert.AreEqual(1, seen);
    }

    // ---- The GetService contract --------------------------------------------------------------

    [TestMethod]
    public void GetService_ReturnsItself()
    {
        var client = Client(new ScriptedSession());

        Assert.AreSame(client, client.GetService(typeof(IChatClient)));
    }

    [TestMethod]
    public void GetService_ReturnsMetadataNamingTheProviderAndModel()
    {
        var endpoint = new Uri("http://127.0.0.1:11922");
        var client = Client(new ScriptedSession { Endpoint = endpoint });

        var metadata = (ChatClientMetadata)client.GetService(typeof(ChatClientMetadata))!;

        Assert.AreEqual("rodel.inference", metadata.ProviderName);
        Assert.AreEqual(endpoint, metadata.ProviderUri);
        Assert.AreEqual(Model, metadata.DefaultModelId);
    }

    /// <summary>An engine hosting the control plane has no endpoint to report, and says so.</summary>
    [TestMethod]
    public void GetService_ReportsNoEndpointWhenTheEngineIsEmbedded()
    {
        var metadata = (ChatClientMetadata)Client(new ScriptedSession())
            .GetService(typeof(ChatClientMetadata))!;

        Assert.IsNull(metadata.ProviderUri);
    }

    [TestMethod]
    public void GetService_ReturnsNothingForAKeyItNeverRegistered()
    {
        var client = Client(new ScriptedSession());

        Assert.IsNull(client.GetService(typeof(IChatClient), "some-key"));
    }

    [TestMethod]
    public void GetService_RejectsANullType() =>
        Assert.ThrowsExactly<ArgumentNullException>(() => Client(new ScriptedSession()).GetService(null!));

    // ---- Request translation -------------------------------------------------------------------

    [TestMethod]
    public async Task Streaming_HonoursThePerRequestModelOverride()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        await CollectAsync(Client(session));
        await foreach (var _ in Client(session).GetStreamingResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "hi")],
            new ChatOptions { ModelId = "other:model" }))
        {
        }

        CollectionAssert.AreEqual(new[] { Model, "other:model" }, session.Requested);
    }

    [TestMethod]
    public async Task Request_CarriesSamplingSettings()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        await foreach (var _ in Client(session).GetStreamingResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "hi")],
            new ChatOptions
            {
                Temperature = 0.4f,
                TopP = 0.8f,
                TopK = 20,
                MaxOutputTokens = 128,
                StopSequences = ["END"],
            }))
        {
        }

        var sampling = session.Received[0].Sampling!;
        Assert.AreEqual(0.4f, sampling.Temperature);
        Assert.AreEqual(0.8f, sampling.TopP);
        Assert.AreEqual(20, sampling.TopK);
        Assert.AreEqual(128, sampling.MaxTokens);
        CollectionAssert.AreEqual(new[] { "END" }, sampling.StopSequences.ToArray());
    }

    /// <summary>
    /// A conversation replays both halves of a tool exchange. Keeping only the result stops every
    /// tool conversation after the first call.
    /// </summary>
    [TestMethod]
    public async Task Request_CarriesBothHalvesOfAToolExchange()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        var assistant = new MeaiChatMessage(MeaiChatRole.Assistant, [
            new FunctionCallContent("call_1", "get_weather", new Dictionary<string, object?> { ["city"] = "Paris" })]);

        var tool = new MeaiChatMessage(MeaiChatRole.Tool, [new FunctionResultContent("call_1", "17C")]);

        await foreach (var _ in Client(session).GetStreamingResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "weather?"), assistant, tool]))
        {
        }

        var messages = session.Received[0].Messages;

        Assert.AreEqual(Rodel.Inference.ChatRole.User, messages[0].Role);
        Assert.AreEqual(Rodel.Inference.ChatRole.Assistant, messages[1].Role);
        Assert.AreEqual("call_1", messages[1].ToolCalls![0].Id);
        Assert.AreEqual("get_weather", messages[1].ToolCalls![0].ToolName);
        StringAssert.Contains(messages[1].ToolCalls![0].ArgumentsJson, "Paris");

        Assert.AreEqual(Rodel.Inference.ChatRole.Tool, messages[2].Role);
        Assert.AreEqual("call_1", messages[2].ToolCallId);
        Assert.AreEqual("17C", ((ContentPart.Text)messages[2].Content[0]).Value);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task Request_SendsToolDefinitionsWithTheirSchema(bool explicitAuto)
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        var tool = AIFunctionFactory.Create(
            (string city) => $"sunny in {city}",
            "get_weather",
            "Looks up the weather.");

        await foreach (var _ in Client(session).GetStreamingResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "hi")],
            new ChatOptions { Tools = [tool], ToolMode = explicitAuto ? ChatToolMode.Auto : null }))
        {
        }

        var definition = session.Received[0].Tools!.Single();

        Assert.AreEqual("get_weather", definition.Name);
        Assert.AreEqual("Looks up the weather.", definition.Description);
        StringAssert.Contains(definition.ParametersSchema, "city");
    }

    [TestMethod]
    public async Task Request_ToolModeNoneWithholdsToolsButRetainsTheCompletedExchange()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        var assistant = new MeaiChatMessage(MeaiChatRole.Assistant,
            [new FunctionCallContent("call_1", "get_weather", new Dictionary<string, object?> { ["city"] = "Paris" })]);
        var result = new MeaiChatMessage(MeaiChatRole.Tool, [new FunctionResultContent("call_1", "17C")]);

        await Client(session).GetResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "weather?"), assistant, result],
            new ChatOptions
            {
                Tools = [AIFunctionFactory.Create((string city) => city, "get_weather")],
                ToolMode = ChatToolMode.None,
            });

        var request = session.Received.Single();
        Assert.IsNull(request.Tools);
        Assert.AreEqual("get_weather", request.Messages[1].ToolCalls!.Single().ToolName);
        Assert.AreEqual("call_1", request.Messages[2].ToolCallId);
        Assert.AreEqual("17C", ((ContentPart.Text)request.Messages[2].Content[0]).Value);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task Request_TranslatesRequiredToolModesWhenToolsAreOffered(bool specific)
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        var options = new ChatOptions
        {
            ToolMode = specific ? ChatToolMode.RequireSpecific("get_weather") : ChatToolMode.RequireAny,
            Tools = [AIFunctionFactory.Create((string city) => city, "get_weather")],
        };

        await Client(session).GetResponseAsync([new MeaiChatMessage(MeaiChatRole.User, "hello")], options);

        var received = session.Received.Single();
        Assert.AreEqual(1, received.Tools!.Count);
        Assert.AreEqual(
            specific ? new ToolChoice.Named("get_weather") : (ToolChoice)new ToolChoice.Required(),
            received.ToolChoice);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task Request_RefusesRequiredToolModesWithoutMatchingTools(bool specific)
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        var options = new ChatOptions
        {
            ToolMode = specific ? ChatToolMode.RequireSpecific("get_weather") : ChatToolMode.RequireAny,
            Tools = null,
        };

        await Assert.ThrowsExactlyAsync<ArgumentException>(async () =>
            await Client(session).GetResponseAsync([new MeaiChatMessage(MeaiChatRole.User, "hello")], options));

        await Assert.ThrowsExactlyAsync<ArgumentException>(async () =>
            await Client(session).GetResponseAsync(
                [new MeaiChatMessage(MeaiChatRole.User, "hello")],
                new ChatOptions
                {
                    ToolMode = ChatToolMode.RequireAny,
                    Tools =
                    [
                        AIFunctionFactory.Create((string city) => city, "lookup"),
                        AIFunctionFactory.Create((string city) => city, "lookup"),
                    ],
                }));

        Assert.IsEmpty(session.Received);
    }

    [TestMethod]
    public async Task Request_TranslatesReasoningEffortAndBudgetTokens()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        var options = new ChatOptions
        {
            Reasoning = new ReasoningOptions { Effort = ReasoningEffort.ExtraHigh },
            AdditionalProperties = new AdditionalPropertiesDictionary { ["reasoning_budget_tokens"] = 2048 },
        };

        await Client(session).GetResponseAsync([new MeaiChatMessage(MeaiChatRole.User, "think")], options);

        var received = session.Received.Single();
        Assert.AreEqual("xhigh", received.Sampling!.ReasoningEffort);
        Assert.AreEqual(2048, received.Sampling.ReasoningBudgetTokens);

        var noneSession = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        await Client(noneSession).GetResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "skip")],
            new ChatOptions { Reasoning = new ReasoningOptions { Effort = ReasoningEffort.None } });
        Assert.AreEqual("none", noneSession.Received.Single().Sampling!.ReasoningEffort);

        await Assert.ThrowsExactlyAsync<ArgumentOutOfRangeException>(async () =>
            await Client(noneSession).GetResponseAsync(
                [new MeaiChatMessage(MeaiChatRole.User, "bad")],
                new ChatOptions { AdditionalProperties = new AdditionalPropertiesDictionary { ["reasoning_budget_tokens"] = -2 } }));
    }

    [TestMethod]
    public async Task Request_TranslatesTheJsonResponseFormat()
    {
        var session = new ScriptedSession(Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        await foreach (var _ in Client(session).GetStreamingResponseAsync(
            [new MeaiChatMessage(MeaiChatRole.User, "hi")],
            new ChatOptions { ResponseFormat = ChatResponseFormat.Json }))
        {
        }

        Assert.IsInstanceOfType<OutputConstraint.Json>(session.Received[0].Constraint);
    }

    // ---- Embeddings ----------------------------------------------------------------------------

    [TestMethod]
    public async Task Embeddings_ReturnOneVectorPerInputWithUsage()
    {
        var session = new ScriptedSession { Endpoint = new Uri("http://127.0.0.1:11922") };
        IEmbeddingGenerator<string, Embedding<float>> generator = new InferenceEmbeddingGenerator(session, Model);

        var embeddings = await generator.GenerateAsync(["one", "two", "three"]);

        Assert.AreEqual(3, embeddings.Count);
        Assert.AreEqual(2, embeddings[0].Vector.Length);
        Assert.AreEqual(Model, embeddings[1].ModelId);
        Assert.AreEqual(6, embeddings.Usage!.InputTokenCount);
    }

    [TestMethod]
    public void Embeddings_PublishMetadata()
    {
        var endpoint = new Uri("http://127.0.0.1:11922");
        IEmbeddingGenerator<string, Embedding<float>> generator =
            new InferenceEmbeddingGenerator(new ScriptedSession { Endpoint = endpoint }, Model);

        var metadata = (EmbeddingGeneratorMetadata)generator.GetService(typeof(EmbeddingGeneratorMetadata))!;

        Assert.AreEqual("rodel.inference", metadata.ProviderName);
        Assert.AreEqual(endpoint, metadata.ProviderUri);
        Assert.AreEqual(Model, metadata.DefaultModelId);
        Assert.AreSame(generator, generator.GetService(typeof(IEmbeddingGenerator<string, Embedding<float>>)));
    }
}
