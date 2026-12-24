// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Net;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;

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

    public ValueTask EnsureAvailableAsync(
        string model,
        WorkerPurpose purpose,
        CancellationToken cancellationToken = default)
    {
        if (!Available)
        {
            throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.ModelNotFound,
                $"'{model}' is not available."));
        }

        return ValueTask.CompletedTask;
    }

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

    // ---- Embedded profile parity, O(1) lookup, non-leak, and strict embeddings ----------------

    [TestMethod]
    public async Task Embedded_ResolvesAndAppliesProfilesAndRefusesPromptProfilesOnEmbeddingsAndSpeech()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-embedded-profile-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var modelsDir = Path.Combine(root, "models");
            var store = new ModelStore(modelsDir);
            var profiles = new ProfileStore(modelsDir);
            var blobPath = await WriteStoredGgufModelAsync(store, "hf:owner/repo:Q4_0", [1, 2, 3, 4]);
            await WriteStoredDirectoryModelAsync(store, "hf:owner/onnx:latest", ModelArtifactFormat.OnnxGenAiDirectory, null);
            await WriteStoredDirectoryModelAsync(store, "hf:owner/tts:latest", ModelArtifactFormat.AudioCppDirectory, "qwen3_tts");

            Directory.CreateDirectory(profiles.Root);
            await File.WriteAllTextAsync(
                profiles.GetPath("coder"),
                "---\nmodel: hf:owner/repo:Q4_0\nctx: 16384\ntemperature: 0.2\ntopP: 0.9\n---\nYou are a concise coder.\n\n## user\nRule check\n\n## assistant\nUnderstood.\n");
            await File.WriteAllTextAsync(
                profiles.GetPath("embed-cfg"),
                "---\nmodel: hf:owner/repo:Q4_0\nctx: 4096\n---\n");
            await File.WriteAllTextAsync(
                profiles.GetPath("broken"),
                "---\nmodel: hf:owner/repo:Q4_0\nctx: not-a-number\n---\n");

            var runtime = new RecordingEmbeddedRuntime();
            runtime.Register(blobPath, SchedulerFixtures.Model(1024));
            await using var scheduler = new ModelScheduler(runtime);
            await using var session = new EmbeddedSession(new HttpClient(), store, profiles, scheduler);
            await using var engine = new InferenceEngine(
                session,
                new ModeResolution(InferenceMode.Embedded, null, "test"));

            // ListModelsAsync includes both non-draft models and valid profiles (parity with daemon).
            var catalog = await engine.GetModelsAsync();
            CollectionAssert.Contains(catalog.ToArray(), "hf:owner/repo:Q4_0");
            CollectionAssert.Contains(catalog.ToArray(), "coder");
            CollectionAssert.Contains(catalog.ToArray(), "embed-cfg");
            CollectionAssert.DoesNotContain(catalog.ToArray(), "broken");

            // Chat client resolves profile, applies system prompt + prefix + merged sampling + load options.
            var chat = await engine.GetChatClientAsync("coder");
            var response = await chat.GetResponseAsync(
                [new MeaiChatMessage(MeaiChatRole.User, "hello")],
                new ChatOptions { Temperature = 0.7f });
            Assert.AreEqual("ok", response.Text);

            var received = runtime.ReceivedChat.Single();
            Assert.AreEqual(WorkerPurpose.Generate, runtime.LoadAttempts[^1].Purpose);
            Assert.AreEqual(16384, runtime.LoadAttempts[^1].ContextLength);
            Assert.AreEqual(Rodel.Inference.ChatRole.System, received.Messages[0].Role);
            StringAssert.Contains(((ContentPart.Text)received.Messages[0].Content[0]).Value, "concise coder");
            Assert.AreEqual(Rodel.Inference.ChatRole.User, received.Messages[1].Role);
            Assert.AreEqual("Rule check", ((ContentPart.Text)received.Messages[1].Content[0]).Value);
            Assert.AreEqual(Rodel.Inference.ChatRole.Assistant, received.Messages[2].Role);
            Assert.AreEqual("Understood.", ((ContentPart.Text)received.Messages[2].Content[0]).Value);
            Assert.AreEqual("hello", ((ContentPart.Text)received.Messages[3].Content[0]).Value);
            Assert.AreEqual(0.7f, received.Sampling!.Temperature);
            Assert.AreEqual(0.9f, received.Sampling.TopP);

            // Explicit load options with a profile preserve profile prompt/sampling while honoring caller options.
            var customChat = await engine.GetChatClientWithOptionsAsync(
                "coder",
                new ModelLoadOptions { ContextLength = 8192 });
            await customChat.GetResponseAsync("custom");
            Assert.AreEqual(8192, runtime.LoadAttempts[^1].ContextLength);
            Assert.AreEqual(Rodel.Inference.ChatRole.System, runtime.ReceivedChat[^1].Messages[0].Role);

            // Prompt-bearing profile refused on embeddings (at client creation and direct session call) identically to daemon.
            var embedRefusal = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => engine.GetEmbeddingGeneratorAsync("coder"));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, embedRefusal.Error.Kind);
            StringAssert.Contains(embedRefusal.Message, "system prompt or a message prefix");

            var directEmbedRefusal = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => session.EmbedAsync("coder", new EmbeddingRequest(["a"])).AsTask());
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, directEmbedRefusal.Error.Kind);

            // Prompt-bearing profile refused on speech as well.
#pragma warning disable MEAI001
            var speechRefusal = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => engine.GetTextToSpeechClientAsync("coder"));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, speechRefusal.Error.Kind);
#pragma warning restore MEAI001

            // Load-only profile allowed on embeddings and carries profile's load options.
            var embedder = await engine.GetEmbeddingGeneratorAsync("embed-cfg");
            var vectors = await embedder.GenerateAsync(["one", "two"]);
            Assert.HasCount(2, vectors);
            Assert.AreEqual(WorkerPurpose.Embed, runtime.LoadAttempts[^1].Purpose);
            Assert.AreEqual(4096, runtime.LoadAttempts[^1].ContextLength);

            // Broken profile surfaces InvalidRequest (parse failure), never ModelNotFound.
            var brokenError = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => engine.GetChatClientAsync("broken"));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, brokenError.Error.Kind);

            // Shared TargetLocator.ValidatePurpose refuses incompatible artifact formats.
            var onnxEmbedRefusal = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => engine.GetEmbeddingGeneratorAsync("hf:owner/onnx:latest"));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, onnxEmbedRefusal.Error.Kind);

            var audioChatRefusal = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => engine.GetChatClientAsync("hf:owner/tts:latest"));
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, audioChatRefusal.Error.Kind);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task DirectTargetLookup_AvoidsCatalogScanInBothClientAndEmbeddedModes()
    {
        // Client mode: verify GET /v1/models/{*id} is used and GET /v1/models is NEVER called.
        var clientHandler = new DirectLookupRecordingHandler();
        using var clientHttp = new HttpClient(clientHandler);
        await using var clientSession = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, clientHttp, ownsHttp: false);
        await using var clientEngine = new InferenceEngine(
            clientSession,
            new ModeResolution(
                InferenceMode.Client,
                new ResolvedEndpoint(new Uri("http://127.0.0.1:11922/"), EndpointOrigin.CallerOptions, "test"),
                "test"));

        _ = await clientEngine.GetChatClientAsync("hf:owner/repo:Q4_0");
        _ = await clientEngine.GetEmbeddingGeneratorAsync("hf:owner/repo:Q4_0");
#pragma warning disable MEAI001
        _ = await clientEngine.GetTextToSpeechClientAsync("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
#pragma warning restore MEAI001
        _ = await clientEngine.GetChatClientAsync("my-profile");

        Assert.IsFalse(
            clientHandler.Paths.Any(path => string.Equals(path, "/v1/models", StringComparison.Ordinal)),
            "Direct lookup must never fall back to scanning GET /v1/models.");
        CollectionAssert.Contains(clientHandler.Paths, "/v1/models/hf%3Aowner/repo%3AQ4_0");
        CollectionAssert.Contains(clientHandler.Paths, "/v1/models/hf%3AQwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
        CollectionAssert.Contains(clientHandler.Paths, "/v1/models/my-profile");

        // Path traversal inputs must fail locally with ModelNotFound without issuing any HTTP request.
        var countBeforeTraversal = clientHandler.Paths.Count;
        foreach (var traversal in new[] { "../../health", "../ps", "owner/../repo", @"owner\repo" })
        {
            var err = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => clientEngine.GetChatClientAsync(traversal));
            Assert.AreEqual(InferenceErrorKind.ModelNotFound, err.Error.Kind, traversal);
        }

        Assert.AreEqual(countBeforeTraversal, clientHandler.Paths.Count);

        // Client mode against real ASP.NET Core Kestrel ControlPlane.MapRoutes verifying slash-containing IDs end-to-end.
        var root = Path.Combine(Path.GetTempPath(), "rin-direct-lookup-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var modelsDir = Path.Combine(root, "models");
            var runtimesDir = Path.Combine(root, "runtimes");
            using var context = await CommandContext.CreateAsync(modelsDir, runtimesDir);
            await WriteStoredGgufModelAsync(context.Store, "hf:owner/repo:Q4_0", [1, 2, 3]);
            await WriteStoredGgufModelAsync(context.Store, "hf:owner/repo:latest", [4, 5, 6]);
            Directory.CreateDirectory(context.Profiles.Root);
            await File.WriteAllTextAsync(context.Profiles.GetPath("fast"), "---\nmodel: hf:owner/repo:Q4_0\n---\n");

            // Also place an unrelated corrupt manifest to prove Embedded O(1) lookup does not scan unrelated catalog entries.
            var corruptManifestPath = Path.Combine(context.Store.Layout.ManifestsPath, "hf", "other", "corrupt", "Q4_0");
            Directory.CreateDirectory(Path.GetDirectoryName(corruptManifestPath)!);
            await File.WriteAllTextAsync(corruptManifestPath, "{not valid json");

            var llama = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var scheduler = new ModelScheduler(llama);
            var builder = WebApplication.CreateSlimBuilder();
            builder.WebHost.UseUrls("http://127.0.0.1:0");
            await using var app = builder.Build();
            ControlPlane.MapRoutes(app, scheduler, llama, context);
            await app.StartAsync();

            try
            {
                var address = new Uri(app.Urls.First());
                await using var liveEngine = await InferenceEngine.CreateAsync(new InferenceEngineOptions
                {
                    Endpoint = address,
                    Mode = InferenceMode.Client,
                });

                _ = await liveEngine.GetChatClientAsync("hf:owner/repo:Q4_0");
                _ = await liveEngine.GetChatClientAsync("hf:owner/repo");
                _ = await liveEngine.GetChatClientAsync("fast");

                var missing = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                    () => liveEngine.GetChatClientAsync("hf:owner/missing:Q4_0"));
                Assert.AreEqual(InferenceErrorKind.ModelNotFound, missing.Error.Kind);
            }
            finally
            {
                await app.StopAsync();
            }

            // Embedded O(1) lookup succeeds for valid targets despite corrupt unrelated manifest on disk.
            await using var embeddedSession = new EmbeddedSession(
                new HttpClient(),
                context.Store,
                context.Profiles,
                scheduler);
            await embeddedSession.EnsureAvailableAsync("hf:owner/repo:Q4_0", WorkerPurpose.Generate);
            await embeddedSession.EnsureAvailableAsync("hf:owner/repo", WorkerPurpose.Generate);
            await embeddedSession.EnsureAvailableAsync("fast", WorkerPurpose.Generate);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task TransientLocalAndBoundClients_AreNotRetainedByEmbeddedSession()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-nonleak-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var file = Path.Combine(root, "weights.gguf");
            await File.WriteAllBytesAsync(file, [9, 8, 7]);
            var store = new ModelStore(Path.Combine(root, "models"));
            await WriteStoredGgufModelAsync(store, "hf:owner/repo:Q4_0", [1, 2, 3]);
            await using var scheduler = new ModelScheduler(new ScriptedRuntime());
            await using var session = new EmbeddedSession(new HttpClient(), store, scheduler);
            await using var engine = new InferenceEngine(
                session,
                new ModeResolution(InferenceMode.Embedded, null, "test"));

            var weakRefs = CreateTransientClientsSync(engine, file);

            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();

            foreach (var weakRef in weakRefs)
            {
                Assert.IsFalse(
                    weakRef.IsAlive,
                    "EmbeddedSession must not retain per-client bindings after transient clients are dropped.");
            }

            GC.KeepAlive(engine);
            GC.KeepAlive(session);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task ClientSession_EmbeddingsEnforceStrictOrderCountIndexNullEmptyAndDimensionValidation()
    {
        // Out-of-order valid batch is reordered in O(n) by index.
        var valid = EmbeddingWireCodec.Parse(
            new WireEmbeddingsResponse
            {
                Data =
                [
                    new WireEmbeddingItem { Index = 1, Embedding = [3f, 4f] },
                    new WireEmbeddingItem { Index = 0, Embedding = [1f, 2f] },
                ],
                Usage = new WireEmbeddingUsage { PromptTokens = 9, TotalTokens = 9 },
            },
            expectedCount: 2);

        CollectionAssert.AreEqual(new[] { 1f, 2f }, valid.Vectors[0].ToArray());
        CollectionAssert.AreEqual(new[] { 3f, 4f }, valid.Vectors[1].ToArray());
        Assert.AreEqual(9, valid.Usage.PromptTokens);

        // Empty batch succeeds cleanly.
        var empty = EmbeddingWireCodec.Parse(new WireEmbeddingsResponse { Data = [] }, expectedCount: 0);
        Assert.IsEmpty(empty.Vectors);

        // Invalid payloads all fail with ModelLoadException(InferenceErrorKind.Internal).
        var invalidBodies = new[]
        {
            "{not json",
            """{"data":null}""",
            """{"data":[{"index":0,"embedding":[1.0]}]}""",
            """{"data":[null,{"index":1,"embedding":[1.0]}]}""",
            """{"data":[{"index":0,"embedding":[1.0]},{"index":0,"embedding":[2.0]}]}""",
            """{"data":[{"index":-1,"embedding":[1.0]},{"index":0,"embedding":[2.0]}]}""",
            """{"data":[{"index":0,"embedding":[1.0]},{"index":2,"embedding":[2.0]}]}""",
            """{"data":[{"index":0,"embedding":null},{"index":1,"embedding":[2.0]}]}""",
            """{"data":[{"index":0,"embedding":[]},{"index":1,"embedding":[2.0]}]}""",
            """{"data":[{"index":0,"embedding":[1.0,2.0,3.0]},{"index":1,"embedding":[4.0,5.0]}]}""",
        };

        foreach (var body in invalidBodies)
        {
            using var http = new HttpClient(new FixedJsonHandler(body));
            await using var session = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, http, ownsHttp: false);
            var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => session.EmbedAsync(Model, new EmbeddingRequest(["a", "b"])).AsTask());
            Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind, body);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static List<WeakReference> CreateTransientClientsSync(InferenceEngine engine, string localPath) =>
        CreateTransientClientsAsync(engine, localPath).GetAwaiter().GetResult();

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static async Task<List<WeakReference>> CreateTransientClientsAsync(InferenceEngine engine, string localPath)
    {
        var refs = new List<WeakReference>(20);
        for (var i = 0; i < 10; i++)
        {
            var localClient = await engine.GetChatClientFromFilesWithOptionsAsync(
                new ModelArtifacts(localPath),
                new ModelLoadOptions { ContextLength = 2048 + i });
            refs.Add(new WeakReference(localClient));

            var storedClient = await engine.GetChatClientWithOptionsAsync(
                "hf:owner/repo:Q4_0",
                new ModelLoadOptions { ContextLength = 4096 + i });
            refs.Add(new WeakReference(storedClient));
        }

        return refs;
    }

    private static async Task<string> WriteStoredGgufModelAsync(ModelStore store, string referenceText, byte[] bytes)
    {
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(bytes));
        Directory.CreateDirectory(store.Layout.BlobsPath);
        var blobPath = store.Layout.GetBlobPath(digest);
        await File.WriteAllBytesAsync(blobPath, bytes);
        var reference = ModelReference.Parse(referenceText);
        await store.WriteAsync(reference, new ModelManifest
        {
            Source = reference.Source,
            Repository = reference.Name,
            Revision = "rev1",
            Quantization = reference.Tag,
            PulledAt = DateTimeOffset.UtcNow,
            Layers = [new ModelLayer(ModelLayerRole.Model, "model.gguf", digest, bytes.Length)],
        });
        return blobPath;
    }

    private static async Task WriteStoredDirectoryModelAsync(
        ModelStore store,
        string referenceText,
        ModelArtifactFormat format,
        string? runtimeFamily)
    {
        var bytes = "{}"u8.ToArray();
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(bytes));
        Directory.CreateDirectory(store.Layout.BlobsPath);
        await File.WriteAllBytesAsync(store.Layout.GetBlobPath(digest), bytes);
        var reference = ModelReference.Parse(referenceText);
        await store.WriteAsync(reference, new ModelManifest
        {
            Source = reference.Source,
            Repository = reference.Name,
            Revision = "rev1",
            Quantization = reference.Tag,
            Format = format,
            RuntimeFamily = runtimeFamily,
            PulledAt = DateTimeOffset.UtcNow,
            Layers = [new ModelLayer(ModelLayerRole.Model, "config.json", digest, bytes.Length)],
        });
    }

    private sealed class FixedJsonHandler(string body) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(body, Encoding.UTF8, "application/json"),
            });
    }

    private sealed class DirectLookupRecordingHandler : HttpMessageHandler
    {
        public List<string> Paths { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var path = request.RequestUri!.AbsolutePath;
            Paths.Add(path);

            if (path == "/v1/models/my-profile")
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("""{"id":"my-profile","owned_by":"rodel-inference-profile"}""", Encoding.UTF8, "application/json"),
                });
            }

            if (path.StartsWith("/v1/models/", StringComparison.Ordinal))
            {
                var id = Uri.UnescapeDataString(path["/v1/models/".Length..]);
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent($$"""{"id":"{{id}}","owned_by":"rodel-inference"}""", Encoding.UTF8, "application/json"),
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.InternalServerError));
        }
    }

    private sealed class RecordingEmbeddedRuntime : IInferenceRuntime
    {
        private readonly Dictionary<string, ModelInfo> _models = new(StringComparer.Ordinal);

        public string Id => "recording-embedded";

        public List<ModelLoadOptions> LoadAttempts { get; } = [];

        public List<InferenceRequest> ReceivedChat { get; } = [];

        public void Register(string path, ModelInfo info) => _models[path] = info;

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<HardwareProfile?>(SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib));

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(_models[artifacts.ModelPath]);

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
            new(model.FileSizeBytes, 0, 0, model.FileSizeBytes, 0, model.BlockCount);

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default)
        {
            LoadAttempts.Add(options);
            return ValueTask.FromResult<IInferenceWorker>(new RecordingWorker(model, options, ReceivedChat));
        }

        private sealed class RecordingWorker(
            ModelId model,
            ModelLoadOptions loadOptions,
            List<InferenceRequest> receivedChat) : IInferenceWorker
        {
            public ModelId Model => model;

            public ModelLoadOptions LoadOptions => loadOptions;

            public bool IsHealthy => true;

            public async IAsyncEnumerable<InferenceEvent> InferAsync(
                InferenceRequest request,
                [EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                receivedChat.Add(request);
                yield return new InferenceEvent.Started("chatcmpl-rec", model, DateTimeOffset.UnixEpoch);
                yield return new InferenceEvent.TextDelta("ok");
                yield return new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(3, 1));
                await Task.CompletedTask;
            }

            public ValueTask<EmbeddingResult> EmbedAsync(
                EmbeddingRequest request,
                CancellationToken cancellationToken = default)
            {
                ReadOnlyMemory<float>[] vectors = [.. request.Inputs.Select((_, i) => new ReadOnlyMemory<float>([i + 1f, 0.5f]))];
                return ValueTask.FromResult(new EmbeddingResult(vectors, new InferenceUsage(4, 0)));
            }

            public ValueTask<RerankResult> RerankAsync(
                RerankRequest request,
                CancellationToken cancellationToken = default) => throw new NotSupportedException();

            public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default) =>
                ValueTask.FromResult(new WorkerMetrics(
                    1024,
                    new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 1024 },
                    0,
                    null));

            public ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
}
