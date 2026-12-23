// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using Rodel.Inference.Server;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// The two modes must be indistinguishable to a consumer.
/// </summary>
/// <remarks>
/// <para>
/// Both paths are driven from one scripted canonical stream. The embedded path translates it
/// directly; the client path renders it with the daemon's <em>real</em> renderer, reads the frames
/// back with the client's parser, and translates that. If the two ever disagree, the promise that
/// the mode is transparent is broken, and this is where it shows up.
/// </para>
/// <para>
/// This is also what replaces sharing wire types between the two halves. Publishing the daemon's
/// DTOs would freeze shapes that exist only to be serialized, and would still not catch a difference
/// in meaning — which is the only kind of difference that matters here.
/// </para>
/// </remarks>
[TestClass]
public sealed class DualModeEquivalenceTests
{
    private const string Id = "chatcmpl-equivalence";
    private const string Model = "hf:owner/repo:Q4_0";
    private const long Created = 1_785_000_000;

    private static InferenceEvent.Started Started()
        => new(Id, new ModelId { Name = Model }, DateTimeOffset.FromUnixTimeSeconds(Created));

    private static async IAsyncEnumerable<InferenceEvent> Script(IEnumerable<InferenceEvent> events)
    {
        foreach (var evt in events)
        {
            yield return evt;
            await Task.Yield();
        }
    }

    /// <summary>Renders through the daemon's real renderer and reads it back as a client would.</summary>
    private static async IAsyncEnumerable<InferenceEvent> ThroughTheWireAsync(IEnumerable<InferenceEvent> events)
    {
        var reader = new OpenAiEventReader();

        await foreach (var frame in OpenAiChatTranslator.ToStream(
            Script(events),
            Id,
            Model,
            Created,
            includeUsage: true))
        {
            // The client always asks for usage, so the daemon's trailing usage frame is part of what
            // it has to read back.
            var payload = frame["data: ".Length..^2];
            if (payload == OpenAiEventReader.DonePayload)
            {
                break;
            }

            foreach (var translated in reader.Read(payload))
            {
                yield return translated;
            }
        }

        foreach (var translated in reader.Complete(terminated: true))
        {
            yield return translated;
        }
    }

    private static async Task<List<string>> EmbeddedAsync(IEnumerable<InferenceEvent> events)
        => await DescribeAsync(ChatUpdateTranslator.ToUpdatesAsync(Script(events), Model));

    private static async Task<List<string>> ClientAsync(IEnumerable<InferenceEvent> events)
        => await DescribeAsync(ChatUpdateTranslator.ToUpdatesAsync(ThroughTheWireAsync(events), Model));

    private static async Task<List<string>> DescribeAsync(IAsyncEnumerable<ChatResponseUpdate> updates)
    {
        var described = new List<string>();
        await foreach (var update in updates)
        {
            described.Add(Describe(update));
        }

        return described;
    }

    private static string Describe(ChatResponseUpdate update)
    {
        var text = new StringBuilder();
        text.Append(update.Role).Append(" | ")
            .Append(update.ResponseId).Append(" | ")
            .Append(update.MessageId).Append(" | ")
            .Append(update.ModelId).Append(" | ")
            .Append(update.CreatedAt?.ToUnixTimeSeconds()).Append(" | ")
            .Append(update.FinishReason).Append(" |");

        foreach (var content in update.Contents)
        {
            text.Append(' ').Append(Describe(content));
        }

        return text.ToString();
    }

    private static string Describe(AIContent content) => content switch
    {
        TextReasoningContent reasoning => $"reasoning({reasoning.Text})",
        TextContent piece => $"text({piece.Text})",
        FunctionCallContent call =>
            $"call({call.CallId},{call.Name},{string.Join(';', (call.Arguments ?? new Dictionary<string, object?>())
                .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                .Select(pair => $"{pair.Key}={pair.Value}"))})",
        UsageContent usage =>
            $"usage({usage.Details.InputTokenCount},{usage.Details.OutputTokenCount},"
            + $"{usage.Details.TotalTokenCount}"
            + $"{Describe(usage.Details.AdditionalCounts)})",
        _ => content.GetType().Name,
    };

    /// <summary>
    /// Folds the extra measurements into the comparison.
    /// </summary>
    /// <remarks>
    /// Without this the equivalence property is blind to everything that is not one of the
    /// library's three token counts — which is where the durations behind a throughput figure
    /// travel, so the two modes could disagree about them and nothing here would notice.
    /// </remarks>
    private static string Describe(IDictionary<string, long>? counts) =>
        counts is null or { Count: 0 }
            ? string.Empty
            : "," + string.Join(
                ';',
                counts.OrderBy(pair => pair.Key, StringComparer.Ordinal)
                    .Select(pair => $"{pair.Key}={pair.Value}"));

    private static async Task AssertEquivalentAsync(params InferenceEvent[] events)
    {
        var embedded = await EmbeddedAsync(events);
        var client = await ClientAsync(events);

        Assert.AreEqual(
            string.Join('\n', embedded),
            string.Join('\n', client),
            "Embedded and Client produced different updates for the same canonical stream.");
    }

    [TestMethod]
    public Task BothModes_AgreeOnPlainText() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("Hello"),
        new InferenceEvent.TextDelta(", world"),
        new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(7, 3)));

    [TestMethod]
    public Task BothModes_AgreeOnReasoning() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.ReasoningDelta("thinking"),
        new InferenceEvent.TextDelta("answer"),
        new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(4, 2)));

    [TestMethod]
    public Task BothModes_AgreeOnALengthLimit() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("truncated"),
        new InferenceEvent.Completed(InferenceFinishReason.Length, new InferenceUsage(9, 1)));

    /// <summary>
    /// The fragments are split exactly as a worker produces them, because the whole reason the
    /// canonical stream carries fragments is that OpenAI clients need them — and the whole reason
    /// this translator exists is that Microsoft.Extensions.AI needs them assembled.
    /// </summary>
    [TestMethod]
    public Task BothModes_AgreeOnAToolCallAssembledFromFragments() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
        new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"city\":"),
        new InferenceEvent.ToolCallArgumentsDelta("call_1", "\"Paris\"}"),
        new InferenceEvent.ToolCallCompleted("call_1"),
        new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, new InferenceUsage(11, 5)));

    /// <summary>
    /// Parallel calls are where an index that is always zero collapses several calls into one —
    /// ollama <see href="https://github.com/ollama/ollama/issues/15457">#15457</see>. Both modes
    /// have to keep them apart.
    /// </summary>
    [TestMethod]
    public Task BothModes_AgreeOnParallelToolCalls() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
        new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
        new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"x\":1}"),
        new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"y\":2}"),
        new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null));

    [TestMethod]
    public Task BothModes_AgreeOnTextFollowedByAToolCall() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("Let me look that up."),
        new InferenceEvent.ToolCallStarted("call_1", 0, "search"),
        new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"q\":\"a\"}"),
        new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(20, 8)));

    /// <summary>
    /// Usage announced part-way through and usage carried on the terminal event have to end up in
    /// the same place, because the wire format only has one slot for it.
    /// </summary>
    [TestMethod]
    public Task BothModes_AgreeWhenUsageArrivesBeforeCompletion() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("hi"),
        new InferenceEvent.UsageReported(new InferenceUsage(5, 2)),
        new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

    [TestMethod]
    public Task BothModes_AgreeOnNonAsciiText() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("你好"),
        new InferenceEvent.TextDelta("，世界"),
        new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(3, 3)));

    /// <summary>
    /// The durations and the reused-prefix count have to survive the wire, or an attached run can
    /// report what a conversation cost and an embedded one cannot — the difference this whole
    /// arrangement exists to make unobservable.
    /// </summary>
    [TestMethod]
    public Task BothModes_AgreeOnDurationsAndTheReusedPrefix() => AssertEquivalentAsync(
        Started(),
        new InferenceEvent.TextDelta("hi"),
        new InferenceEvent.Completed(
            InferenceFinishReason.Stop,
            new InferenceUsage(421, 100, 412, 9, 90, 5_000)));

    /// <summary>
    /// The measurement has to arrive intact, not merely identically: two modes that both lost the
    /// durations would agree with each other and report nothing.
    /// </summary>
    [TestMethod]
    public async Task Client_ReadsTheWholeMeasurementBackFromTheWire()
    {
        var original = new InferenceUsage(421, 100, 412, 9, 90, 5_000);

        var events = new List<InferenceEvent>();
        await foreach (var evt in ThroughTheWireAsync(
            [Started(), new InferenceEvent.Completed(InferenceFinishReason.Stop, original)]))
        {
            events.Add(evt);
        }

        Assert.AreEqual(original, events.OfType<InferenceEvent.Completed>().Single().Usage);
    }

    [TestMethod]
    public async Task BothModes_AgreeThatAFailureThrows()
    {
        InferenceEvent[] events =
        [
            Started(),
            new InferenceEvent.TextDelta("partial"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "the worker exited")),
        ];

        var embedded = await Assert.ThrowsExactlyAsync<ModelLoadException>(() => EmbeddedAsync(events));
        var client = await Assert.ThrowsExactlyAsync<ModelLoadException>(() => ClientAsync(events));

        Assert.AreEqual(embedded.Error.Message, client.Error.Message);
    }

    /// <summary>
    /// A response that stopped without its terminal marker was cut off. Reporting that as a normal
    /// stop would hand back a silently truncated answer, which nothing distinguishes from the model
    /// having finished.
    /// </summary>
    [TestMethod]
    public async Task Client_TreatsAStreamThatEndsWithoutTheDoneMarkerAsAFailure()
    {
        var reader = new OpenAiEventReader();
        var events = new List<InferenceEvent>();

        await foreach (var frame in OpenAiChatTranslator.ToStream(
            Script([Started(), new InferenceEvent.TextDelta("half an ans")]),
            Id,
            Model,
            Created,
            includeUsage: true))
        {
            var payload = frame["data: ".Length..^2];
            if (payload == OpenAiEventReader.DonePayload)
            {
                // The connection died here: the terminal frame never arrived.
                break;
            }

            events.AddRange(reader.Read(payload));
        }

        events.AddRange(reader.Complete(terminated: false));

        var failure = events[^1] as InferenceEvent.Failed;
        Assert.IsNotNull(failure);
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, failure.Error.Kind);
        Assert.IsFalse(events.Exists(evt => evt is InferenceEvent.Completed));
    }

    /// <summary>
    /// The request direction of the same promise: what embedded mode hands the scheduler is what
    /// client mode puts on the wire.
    /// </summary>
    /// <remarks>
    /// A grammar is the constraint with no OpenAI representation, so it is the one a client-mode
    /// request would drop without anything noticing — the request-side twin of a renderer that
    /// forgets a field. Asserting it against the daemon's own reader means one fact is being
    /// pinned rather than two that have to be kept in agreement.
    /// </remarks>
    [TestMethod]
    public async Task Client_PutsAGrammarOnTheWireWhereTheDaemonReadsItBack()
    {
        const string Gbnf = "root ::= \"yes\" | \"no\"";

        using var handler = new CapturingHandler();
        using var http = new HttpClient(handler);
        var session = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, http, ownsHttp: false);

        await using (session.ConfigureAwait(false))
        {
            var request = new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "hello")],
                Constraint: new OutputConstraint.Grammar(Gbnf));

            await foreach (var _ in session.InferAsync(Model, request))
            {
            }
        }

        StringAssert.Contains(handler.Body!, "\"grammar\"");

        var parsed = JsonSerializer.Deserialize(handler.Body!, OpenAiJsonContext.Default.ChatCompletionRequestDto);
        var (canonical, rejection) = OpenAiChatTranslator.ToInferenceRequest(parsed!);

        Assert.IsNull(rejection);
        Assert.AreEqual(Gbnf, ((OutputConstraint.Grammar)canonical!.Constraint!).Gbnf);
    }

    [TestMethod]
    public async Task Client_PutsToolChoiceAndReasoningControlsOnTheWireWhereTheDaemonReadsThemBack()
    {
        using var handler = new CapturingHandler();
        using var http = new HttpClient(handler);
        var session = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, http, ownsHttp: false);

        await using (session.ConfigureAwait(false))
        {
            var request = new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "weather?")],
                new SamplingOptions { ReasoningEffort = "xhigh", ReasoningBudgetTokens = 2048 },
                [new ToolDefinition("get_weather", "Lookup", "{\"type\":\"object\"}")])
            {
                ToolChoice = new ToolChoice.Named("get_weather"),
            };

            await foreach (var _ in session.InferAsync(Model, request))
            {
            }
        }

        var parsed = JsonSerializer.Deserialize(handler.Body!, OpenAiJsonContext.Default.ChatCompletionRequestDto);
        var (canonical, rejection) = OpenAiChatTranslator.ToInferenceRequest(parsed!);

        Assert.IsNull(rejection);
        Assert.AreEqual(new ToolChoice.Named("get_weather"), canonical!.ToolChoice);
        Assert.AreEqual("xhigh", canonical.Sampling!.ReasoningEffort);
        Assert.AreEqual(2048, canonical.Sampling.ReasoningBudgetTokens);

        // ClientSession refuses forced choices without matching tools and duplicate tool names.
        await using var invalidSession = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, http, ownsHttp: false);
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () =>
        {
            await foreach (var _ in invalidSession.InferAsync(
                Model,
                new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")]) { ToolChoice = new ToolChoice.Required() }))
            {
            }
        });
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () =>
        {
            await foreach (var _ in invalidSession.InferAsync(
                Model,
                new InferenceRequest(
                    [ChatMessage.FromText(ChatRole.User, "hi")],
                    Tools:
                    [
                        new ToolDefinition("lookup", "a", "{}"),
                        new ToolDefinition("lookup", "b", "{}"),
                    ])))
            {
            }
        });
    }

    private sealed class CapturingHandler : HttpMessageHandler
    {
        public string? Body { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            Body = await request.Content!.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);

            return new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent("data: [DONE]\n\n", Encoding.UTF8, "text/event-stream"),
            };
        }
    }
}
