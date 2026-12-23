// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using Rodel.Inference.Server;
using System.Net;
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

    [TestMethod]
    [DataRow("{not valid json")]
    [DataRow("{\"choices\":[{\"delta\":{\"content\":\"cut\"}")]
    [DataRow("123")]
    [DataRow("[]")]
    [DataRow("null")]
    [DataRow("{} trailing")]
    [DataRow("{\"choices\":\"not-an-array\"}")]
    public async Task OpenAiEventReader_MalformedJsonFollowedByDoneEmitsOneFailedAndSuppressesCompletion(
        string malformedPayload)
    {
        // String-based Read + Complete API.
        var reader = new OpenAiEventReader();
        var events = new List<InferenceEvent>();
        events.AddRange(reader.Read("{\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}"));
        events.AddRange(reader.Read(malformedPayload));
        // Subsequent valid frames, another malformed frame, and [DONE] must all be suppressed.
        events.AddRange(reader.Read("{\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}"));
        events.AddRange(reader.Read("{second broken"));
        events.AddRange(reader.Read(OpenAiEventReader.DonePayload));
        events.AddRange(reader.Complete(terminated: true));

        Assert.HasCount(1, events.OfType<InferenceEvent.TextDelta>());
        var failed = events.OfType<InferenceEvent.Failed>().ToList();
        Assert.HasCount(1, failed);
        Assert.AreEqual(InferenceErrorKind.Internal, failed[0].Error.Kind);
        Assert.IsFalse(events.Exists(evt => evt is InferenceEvent.Completed));

        // Direct UTF-8 stream path (ClientSession.InferAsync).
        var wire = "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
            + $"data: {malformedPayload}\n\n"
            + "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}\n\n"
            + "data: [DONE]\n\n";
        using var stream = new MemoryStream(Encoding.UTF8.GetBytes(wire));
        var streamed = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            streamed.Add(evt);
        }

        Assert.HasCount(1, streamed.OfType<InferenceEvent.TextDelta>());
        var streamedFailed = streamed.OfType<InferenceEvent.Failed>().ToList();
        Assert.HasCount(1, streamedFailed);
        Assert.AreEqual(InferenceErrorKind.Internal, streamedFailed[0].Error.Kind);
        Assert.IsFalse(streamed.Exists(evt => evt is InferenceEvent.Completed));
    }

    [TestMethod]
    public async Task OpenAiEventReader_IgnoresSseCommentsAndPreservesTrailingUsageAfterFinishReason()
    {
        var sse = "\uFEFF: keep-alive\r\n\r\n"
            + "event: message\r\n"
            + "id: 1\r\n"
            + "data:{\"id\":\"chatcmpl-1\",\"model\":\"hf:owner/repo:Q4_0\",\"created\":1785000000,\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\n"
            + ": ping\r\n"
            + "data: {\"id\":\"chatcmpl-1\",\"model\":\"hf:owner/repo:Q4_0\",\"created\":1785000000,\r\n"
            + "data: \"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\r\n\r\n"
            + ": heartbeat between finish and usage\r\n\r\n"
            + "data: {\"id\":\"chatcmpl-1\",\"model\":\"hf:owner/repo:Q4_0\",\"created\":1785000000,\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":4}},\"timings\":{\"prompt_n\":8,\"prompt_ms\":20.5,\"predicted_ms\":50.0}}\r\n\r\n"
            + "data: [DONE]\r\n\r\n";

        using var stream = new MemoryStream(Encoding.UTF8.GetBytes(sse));
        var events = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            events.Add(evt);
        }

        Assert.IsInstanceOfType<InferenceEvent.Started>(events[0]);
        Assert.AreEqual("hello", ((InferenceEvent.TextDelta)events[1]).Text);
        var completed = (InferenceEvent.Completed)events[2];
        Assert.AreEqual(InferenceFinishReason.Stop, completed.Reason);
        Assert.AreEqual(new InferenceUsage(12, 5, 4, 8, 20.5, 50.0), completed.Usage);

        // A `data:` payload starting with ':' is malformed JSON (not an SSE comment) and must suppress [DONE].
        using var colonDataStream = new MemoryStream(Encoding.UTF8.GetBytes("data: :not-a-comment\n\ndata: [DONE]\n\n"));
        var colonDataEvents = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(colonDataStream))
        {
            colonDataEvents.Add(evt);
        }

        var colonFailed = Assert.IsInstanceOfType<InferenceEvent.Failed>(colonDataEvents.Single());
        Assert.AreEqual(InferenceErrorKind.Internal, colonFailed.Error.Kind);

        // String Read also ignores SSE comments directly without failing.
        var stringReader = new OpenAiEventReader();
        Assert.IsEmpty(stringReader.Read(": keep-alive"));
        Assert.IsEmpty(stringReader.Read("   "));
        Assert.IsInstanceOfType<InferenceEvent.Completed>(stringReader.Complete(terminated: true).Single());
    }

    [TestMethod]
    public async Task OpenAiEventReader_MapsMidStreamErrorAndTransportFailureToSingleTerminalFailed()
    {
        var errorStreamBytes = Encoding.UTF8.GetBytes(
            "data: {\"error\":{\"message\":\"bad prompt\",\"type\":\"invalid_request_error\"}}\n\n"
            + "data: [DONE]\n\n");
        using var errorStream = new MemoryStream(errorStreamBytes);
        var errorEvents = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(errorStream))
        {
            errorEvents.Add(evt);
        }

        var errorFailed = Assert.IsInstanceOfType<InferenceEvent.Failed>(errorEvents.Single());
        Assert.AreEqual(InferenceErrorKind.InvalidRequest, errorFailed.Error.Kind);
        Assert.AreEqual("bad prompt", errorFailed.Error.Message);

        await using var brokenStream = new FaultingStream("data: {\"id\":\"1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"u8.ToArray());
        var transportEvents = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(brokenStream))
        {
            transportEvents.Add(evt);
        }

        Assert.HasCount(2, transportEvents);
        Assert.AreEqual("hi", ((InferenceEvent.TextDelta)transportEvents[0]).Text);
        var transportFailed = Assert.IsInstanceOfType<InferenceEvent.Failed>(transportEvents[1]);
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, transportFailed.Error.Kind);
    }

    /// <summary>
    /// Verifies the low-allocation UTF-8 reader stays well below 50% of the ~116 MB (1,160 B/frame)
    /// legacy DTO benchmark over 100,000 frames on both the stream and string APIs.
    /// </summary>
    [TestMethod]
    public async Task OpenAiEventReader_StaysWithinLowAllocationBudgetAcross100kFrames()
    {
        const int FrameCount = 100_000;
        const long MaxAllowedBytes = 58_000_000; // <= 50% of ~116 MB baseline (580 B/frame ceiling)
        const string Payload = """{"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1785000000,"model":"hf:owner/repo:Q4_0","choices":[{"index":0,"delta":{"content":"tok"},"finish_reason":null}]}""";
        var sseFrameBytes = Encoding.UTF8.GetBytes($"data: {Payload}\n\n");
        var doneBytes = "data: [DONE]\n\n"u8.ToArray();

        // Warm up JIT and ArrayPool before measuring.
        var warmupReader = new OpenAiEventReader();
        _ = warmupReader.Read(Payload);
        await using (var warmupStream = new RepeatingSseStream(sseFrameBytes, doneBytes, 10))
        {
            await foreach (var _ in OpenAiEventReader.ReadAsync(warmupStream))
            {
            }
        }

        // Measure 100k frames on UTF-8 stream path.
        await using var stream = new RepeatingSseStream(sseFrameBytes, doneBytes, FrameCount);
        var streamStart = GC.GetAllocatedBytesForCurrentThread();
        var streamCount = 0;
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            if (evt is InferenceEvent.TextDelta)
            {
                streamCount++;
            }
        }

        var streamAllocated = GC.GetAllocatedBytesForCurrentThread() - streamStart;
        Assert.AreEqual(FrameCount, streamCount);
        Assert.IsLessThan(
            MaxAllowedBytes,
            streamAllocated,
            $"Stream reader allocated {streamAllocated:N0} bytes ({streamAllocated / (double)FrameCount:F1} B/frame), exceeding {MaxAllowedBytes:N0}.");

        // Measure 100k frames on string Read path.
        var reader = new OpenAiEventReader();
        var stringStart = GC.GetAllocatedBytesForCurrentThread();
        var stringCount = 0;
        for (var i = 0; i < FrameCount; i++)
        {
            var emitted = reader.Read(Payload);
            if (emitted.Count == 1 && emitted[0] is InferenceEvent.TextDelta)
            {
                stringCount++;
            }
        }

        var stringAllocated = GC.GetAllocatedBytesForCurrentThread() - stringStart;
        Assert.AreEqual(FrameCount, stringCount);
        Assert.IsLessThan(
            MaxAllowedBytes,
            stringAllocated,
            $"String reader allocated {stringAllocated:N0} bytes ({stringAllocated / (double)FrameCount:F1} B/frame), exceeding {MaxAllowedBytes:N0}.");
    }

    [TestMethod]
    [DataRow(1)]
    [DataRow(2)]
    [DataRow(3)]
    public async Task OpenAiEventReader_HandlesUtf8BomSplitAcrossArbitraryChunkBoundaries(int chunkSize)
    {
        var wire = "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"first\"}}]}\n\n"
            + "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"second\"},\"finish_reason\":\"stop\"}]}\n\n"
            + "data: [DONE]\n\n";
        var utf8 = Encoding.UTF8.GetBytes(wire);
        var withBom = new byte[3 + utf8.Length];
        withBom[0] = 0xEF;
        withBom[1] = 0xBB;
        withBom[2] = 0xBF;
        utf8.CopyTo(withBom, 3);

        await using var stream = new FixedChunkStream(withBom, chunkSize);
        var events = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            events.Add(evt);
        }

        Assert.AreEqual(1, events.OfType<InferenceEvent.Started>().Count(), "First frame after split BOM must not be lost.");
        CollectionAssert.AreEqual(
            new[] { "first", "second" },
            events.OfType<InferenceEvent.TextDelta>().Select(d => d.Text).ToArray());
        Assert.AreEqual(1, events.OfType<InferenceEvent.Completed>().Count());
        Assert.AreEqual(0, events.OfType<InferenceEvent.Failed>().Count());
    }

    [TestMethod]
    [DataRow("""{"id":"c1","model":"m","created":999999999999999,"choices":[{"delta":{"role":"assistant","content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":-999999999999999,"choices":[{"delta":{"content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"content":"\uZZZZ"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"content":"\uD800"}}]}""")]
    [DataRow("""{"id":"\uDC00","model":"m","created":1,"choices":[{"delta":{"role":"assistant","content":"hi"}}]}""")]
    [DataRow("""{"id":"\uD800","model":"m","created":1,"choices":[{"delta":{"content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"\uD800","created":1,"choices":[{"delta":{"content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"role":"\uD800"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"role":"\uD800","content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{},"finish_reason":"stop\uD800"}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"content":"hi"},"finish_reason":"stop\uD800"}]}""")]
    [DataRow("""{"id":"c1","object":"chunk\uD800","model":"m","created":1,"choices":[{"delta":{"content":"hi"}}]}""")]
    [DataRow("""{"id":"c1","model":"m","created":1,"\uD800":1,"choices":[{"delta":{"content":"hi"}}]}""")]
    public async Task OpenAiEventReader_OutOfRangeTimestampAndInvalidUnicodeEscapesEmitSingleTerminalFailed(
        string malformedPayload)
    {
        // Synchronous Read + Complete path.
        var reader = new OpenAiEventReader();
        var syncEvents = new List<InferenceEvent>();
        syncEvents.AddRange(reader.Read(malformedPayload));
        syncEvents.AddRange(reader.Read("""{"id":"c1","model":"m","created":1,"choices":[{"delta":{"content":"ignored"}}]}"""));
        syncEvents.AddRange(reader.Read(OpenAiEventReader.DonePayload));
        syncEvents.AddRange(reader.Complete(terminated: true));

        var syncFailed = syncEvents.OfType<InferenceEvent.Failed>().ToList();
        Assert.HasCount(1, syncFailed);
        Assert.AreEqual(InferenceErrorKind.Internal, syncFailed[0].Error.Kind);
        Assert.IsFalse(syncEvents.Exists(evt => evt is InferenceEvent.Completed));
        Assert.IsFalse(syncEvents.Exists(evt => evt is InferenceEvent.TextDelta));

        // Async ReadAsync(Stream) path.
        var wire = $"data: {malformedPayload}\n\n"
            + "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}\n\n"
            + "data: [DONE]\n\n";
        using var stream = new MemoryStream(Encoding.UTF8.GetBytes(wire));
        var asyncEvents = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            asyncEvents.Add(evt);
        }

        var asyncFailed = asyncEvents.OfType<InferenceEvent.Failed>().ToList();
        Assert.HasCount(1, asyncFailed);
        Assert.AreEqual(InferenceErrorKind.Internal, asyncFailed[0].Error.Kind);
        Assert.IsFalse(asyncEvents.Exists(evt => evt is InferenceEvent.Completed));
        Assert.IsFalse(asyncEvents.Exists(evt => evt is InferenceEvent.TextDelta));
    }

    [TestMethod]
    public async Task OpenAiEventReader_ValidEscapedRoleAndFinishReasonDecodeAccurately()
    {
        const string Wire = "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{\"role\":\"\\u0061ssistant\",\"content\":\"hi\"}}]}\n\n"
            + "data: {\"id\":\"c1\",\"model\":\"m\",\"created\":1,\"choices\":[{\"delta\":{},\"finish_reason\":\"\\u006cength\"}]}\n\n"
            + "data: [DONE]\n\n";

        using var stream = new MemoryStream(Encoding.UTF8.GetBytes(Wire));
        var events = new List<InferenceEvent>();
        await foreach (var evt in OpenAiEventReader.ReadAsync(stream))
        {
            events.Add(evt);
        }

        Assert.HasCount(3, events);
        Assert.IsInstanceOfType<InferenceEvent.Started>(events[0]);
        Assert.AreEqual("hi", ((InferenceEvent.TextDelta)events[1]).Text);
        var completed = Assert.IsInstanceOfType<InferenceEvent.Completed>(events[2]);
        Assert.AreEqual(InferenceFinishReason.Length, completed.Reason);
    }

    [TestMethod]
    public async Task RequestValidation_RejectsInvalidToolsSchemasGrammarAndReasoningIdenticallyAcrossModes()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-req-val-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var handler = new CapturingHandler();
            using var clientHttp = new HttpClient(handler);
            await using var client = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, clientHttp, ownsHttp: false);
            await using var embedded = new EmbeddedSession(
                new HttpClient(),
                new ModelStore(Path.Combine(root, "models")),
                new ModelScheduler(new ScriptedRuntime()));

            var badRequests = new InferenceRequest[]
            {
                new([ChatMessage.FromText(ChatRole.User, "hi")]) { ToolChoice = new ToolChoice.Required() },
                new([ChatMessage.FromText(ChatRole.User, "hi")]) { ToolChoice = new ToolChoice.Named("missing") },
                new([ChatMessage.FromText(ChatRole.User, "hi")], Tools: [new ToolDefinition("dup", "a", "{}"), new ToolDefinition("dup", "b", "{}")]),
                new([ChatMessage.FromText(ChatRole.User, "hi")], Tools: [new ToolDefinition("bad", "a", "{ broken")]),
                new([ChatMessage.FromText(ChatRole.User, "hi")], Constraint: new OutputConstraint.JsonSchema("{ broken")),
                new([ChatMessage.FromText(ChatRole.User, "hi")], Tools: [new ToolDefinition("t", "a", "{}")], Constraint: new OutputConstraint.Grammar("root ::= \"a\"")),
                new([ChatMessage.FromText(ChatRole.User, "hi")], Sampling: new SamplingOptions { ReasoningEffort = "   " }),
            };

            foreach (var bad in badRequests)
            {
                Assert.ThrowsExactly<ArgumentException>(() => client.InferAsync(Model, bad));
                Assert.ThrowsExactly<ArgumentException>(() => embedded.InferAsync(Model, bad));
            }

            var badBudget = new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "hi")],
                Sampling: new SamplingOptions { ReasoningBudgetTokens = -2 });
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => client.InferAsync(Model, badBudget));
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => embedded.InferAsync(Model, badBudget));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void DaemonErrorMapper_UnifiesHttpAndSseErrorClassification()
    {
        Assert.AreEqual(InferenceErrorKind.InvalidRequest, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.BadRequest));
        Assert.AreEqual(InferenceErrorKind.Unauthorized, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.Unauthorized));
        Assert.AreEqual(InferenceErrorKind.Unauthorized, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.Forbidden));
        Assert.AreEqual(InferenceErrorKind.ModelNotFound, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.NotFound));
        Assert.AreEqual(InferenceErrorKind.Internal, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.NotFound, modelCollection: true));
        Assert.AreEqual(InferenceErrorKind.Overloaded, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.TooManyRequests));
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.BadGateway));
        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, DaemonErrorMapper.MapHttpStatus(HttpStatusCode.ServiceUnavailable));

        Assert.AreEqual(InferenceErrorKind.InvalidRequest, DaemonErrorMapper.FromStreamError("invalid_request_error", "x").Kind);
        Assert.AreEqual(InferenceErrorKind.ModelNotFound, DaemonErrorMapper.FromStreamError("not_found_error", "x").Kind);
        Assert.AreEqual(InferenceErrorKind.Unauthorized, DaemonErrorMapper.FromStreamError("authentication_error", "x").Kind);
        Assert.AreEqual(InferenceErrorKind.Overloaded, DaemonErrorMapper.FromStreamError("rate_limit_error", "x").Kind);
    }

    private sealed class FixedChunkStream(byte[] data, int chunkSize) : Stream
    {
        private int _position;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => data.Length;

        public override long Position { get => _position; set => throw new NotSupportedException(); }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            var remaining = data.Length - _position;
            if (remaining <= 0)
            {
                return ValueTask.FromResult(0);
            }

            var toRead = Math.Min(Math.Min(chunkSize, remaining), buffer.Length);
            data.AsSpan(_position, toRead).CopyTo(buffer.Span);
            _position += toRead;
            return ValueTask.FromResult(toRead);
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override void Flush() => throw new NotSupportedException();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class FaultingStream(byte[] prefix) : Stream
    {
        private bool _sentPrefix;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (!_sentPrefix)
            {
                _sentPrefix = true;
                prefix.CopyTo(buffer.Span);
                return ValueTask.FromResult(prefix.Length);
            }

            throw new IOException("connection reset");
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override void Flush() => throw new NotSupportedException();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class RepeatingSseStream(byte[] frame, byte[] done, int count) : Stream
    {
        private int _framesRemaining = count;
        private int _offset;
        private bool _inDone;
        private bool _finished;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (_finished)
            {
                return ValueTask.FromResult(0);
            }

            var destination = buffer.Span;
            var written = 0;

            while (written < destination.Length)
            {
                if (!_inDone)
                {
                    if (_framesRemaining == 0)
                    {
                        _inDone = true;
                        _offset = 0;
                        continue;
                    }

                    var available = frame.Length - _offset;
                    var toCopy = Math.Min(available, destination.Length - written);
                    frame.AsSpan(_offset, toCopy).CopyTo(destination.Slice(written, toCopy));
                    written += toCopy;
                    _offset += toCopy;
                    if (_offset == frame.Length)
                    {
                        _offset = 0;
                        _framesRemaining--;
                    }
                }
                else
                {
                    var available = done.Length - _offset;
                    if (available == 0)
                    {
                        _finished = true;
                        break;
                    }

                    var toCopy = Math.Min(available, destination.Length - written);
                    done.AsSpan(_offset, toCopy).CopyTo(destination.Slice(written, toCopy));
                    written += toCopy;
                    _offset += toCopy;
                    if (_offset == done.Length)
                    {
                        _finished = true;
                        break;
                    }
                }
            }

            return ValueTask.FromResult(written);
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override void Flush() => throw new NotSupportedException();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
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
