// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class LlamaServerStreamReaderTests
{
    private static readonly ModelId Model = new() { Name = "qwen3.6:27b", Digest = "sha256:" + new string('a', 64) };

    private static async Task<List<InferenceEvent>> ReadAsync(string sse)
    {
        using var reader = new StringReader(sse);
        var events = new List<InferenceEvent>();

        await foreach (var evt in LlamaServerStreamReader.ReadAsync(reader, Model))
        {
            events.Add(evt);
        }

        return events;
    }

    [TestMethod]
    public async Task TranslatesTextDeltasAndCompletion()
    {
        var events = await ReadAsync(
            """
            data: {"id":"chatcmpl-1","created":1800000000,"choices":[{"delta":{"content":"Hel"}}]}

            data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"lo"}}]}

            data: {"id":"chatcmpl-1","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":2}}

            data: [DONE]
            """);

        Assert.IsInstanceOfType<InferenceEvent.Started>(events[0]);
        CollectionAssert.AreEqual(
            new[] { "Hel", "lo" },
            events.OfType<InferenceEvent.TextDelta>().Select(d => d.Text).ToArray());

        var completed = events.OfType<InferenceEvent.Completed>().Single();
        Assert.AreEqual(InferenceFinishReason.Stop, completed.Reason);
        Assert.AreEqual(11, completed.Usage!.Value.TotalTokens);
    }

    [TestMethod]
    public async Task ReadsThePrefixCacheHitFromTheBackendsTimingsBlock()
    {
        // Not from `usage`. llama-server does not fill OpenAI's `prompt_tokens_details`; it reports
        // the reused prefix as `cache_n` inside its own `timings` block on the final chunk, and
        // reading the field it actually populates is the only way this number exists at all.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"x"}}]}

            data: {"id":"a","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":421,"completion_tokens":8},"timings":{"cache_n":412,"prompt_n":9}}

            data: [DONE]
            """);

        var completed = events.OfType<InferenceEvent.Completed>().Single();

        Assert.AreEqual(412, completed.Usage!.Value.CachedPromptTokens);
        Assert.AreEqual(421, completed.Usage.Value.PromptTokens);
    }

    [TestMethod]
    public async Task ReadsTheDurationsFromTheBackendsTimingsBlock()
    {
        // The only channel carrying how long the work took. `prompt_n` is read rather than derived
        // from `prompt_tokens` minus `cache_n`: upstream keeps all three as separate counters.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"x"}}]}

            data: {"id":"a","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":421,"completion_tokens":100},"timings":{"cache_n":412,"prompt_n":9,"prompt_ms":90.0,"prompt_per_second":100.0,"predicted_n":100,"predicted_ms":5000.0,"predicted_per_second":20.0}}

            data: [DONE]
            """);

        var usage = events.OfType<InferenceEvent.Completed>().Single().Usage!.Value;

        Assert.AreEqual(9, usage.PromptTokensProcessed);
        Assert.AreEqual(90, usage.PromptMilliseconds);
        Assert.AreEqual(5_000, usage.CompletionMilliseconds);
        Assert.AreEqual(20, usage.CompletionTokensPerSecond!.Value, 0.001);
    }

    /// <summary>
    /// The C++ JSON writer emits a non-finite double as <c>null</c>, which every derived quotient
    /// in that block can be. Only the raw durations are read, and a null must not fail the parse.
    /// </summary>
    [TestMethod]
    public async Task SurvivesANullInTheTimingsBlock()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":0},"timings":{"cache_n":5,"prompt_n":0,"prompt_ms":0.0,"prompt_per_second":null,"predicted_ms":null,"predicted_per_second":null}}

            data: [DONE]
            """);

        var usage = events.OfType<InferenceEvent.Completed>().Single().Usage!.Value;

        Assert.AreEqual(0, usage.PromptMilliseconds);
        Assert.IsNull(usage.CompletionMilliseconds);
        Assert.IsNull(usage.PromptTokensPerSecond);
    }

    [TestMethod]
    public async Task ReportsNoCacheHitWhenTheBackendSentNoTimings()
    {
        // Zero, and the surface omits the field entirely rather than writing a hard zero — "nothing
        // was cached" and "nobody measured" are different statements.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":2}}

            data: [DONE]
            """);

        Assert.AreEqual(0, events.OfType<InferenceEvent.Completed>().Single().Usage!.Value.CachedPromptTokens);
    }

    [TestMethod]
    public async Task EmitsStartedExactlyOnce()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"x"}}]}

            data: {"id":"a","choices":[{"delta":{"content":"y"}}]}

            data: [DONE]
            """);

        Assert.AreEqual(1, events.OfType<InferenceEvent.Started>().Count());
    }

    [TestMethod]
    public async Task KeepsReasoningOnItsOwnChannel()
    {
        // Merging reasoning into the text delta would make the distinction unrecoverable, and the
        // protocols disagree about how to surface it.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"reasoning_content":"thinking"}}]}

            data: {"id":"a","choices":[{"delta":{"content":"answer"}}]}

            data: [DONE]
            """);

        Assert.AreEqual("thinking", events.OfType<InferenceEvent.ReasoningDelta>().Single().Text);
        Assert.AreEqual("answer", events.OfType<InferenceEvent.TextDelta>().Single().Text);
    }

    [TestMethod]
    public async Task StreamsToolCallArgumentsAsFragments()
    {
        // A tool call announces itself once with an id and a name, then streams argument fragments
        // that carry neither. Buffering them into one event is a common source of incompatibility.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}

            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Beijing\"}"}}]}}]}

            data: {"id":"a","choices":[{"delta":{},"finish_reason":"tool_calls"}]}

            data: [DONE]
            """);

        var started = events.OfType<InferenceEvent.ToolCallStarted>().Single();
        Assert.AreEqual("call_abc", started.CallId);
        Assert.AreEqual("get_weather", started.ToolName);

        var fragments = events.OfType<InferenceEvent.ToolCallArgumentsDelta>().ToList();
        Assert.AreEqual(2, fragments.Count);
        Assert.AreEqual("""{"city":"Beijing"}""", string.Concat(fragments.Select(f => f.ArgumentsJson)));

        // The second chunk carries no id, so attribution has to come from the index.
        Assert.IsTrue(fragments.All(f => f.CallId == "call_abc"));

        Assert.AreEqual("call_abc", events.OfType<InferenceEvent.ToolCallCompleted>().Single().CallId);
        Assert.AreEqual(
            InferenceFinishReason.ToolCalls,
            events.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task CorrelatesParallelToolCallsByIndex()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"a","arguments":"{"}},{"index":1,"id":"c1","function":{"name":"b","arguments":"["}}]}}]}

            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"]"}},{"index":0,"function":{"arguments":"}"}}]}}]}

            data: [DONE]
            """);

        var byCall = events
            .OfType<InferenceEvent.ToolCallArgumentsDelta>()
            .GroupBy(f => f.CallId)
            .ToDictionary(g => g.Key, g => string.Concat(g.Select(f => f.ArgumentsJson)));

        Assert.AreEqual("{}", byCall["c0"]);
        Assert.AreEqual("[]", byCall["c1"]);
        Assert.AreEqual(2, events.OfType<InferenceEvent.ToolCallCompleted>().Count());
    }

    [TestMethod]
    public async Task ReportsLengthFinishReason()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"x"},"finish_reason":"length"}]}

            data: [DONE]
            """);

        Assert.AreEqual(InferenceFinishReason.Length, events.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task FailsWhenTheStreamEndsWithoutTheDoneMarker()
    {
        // A truncated stream reported as a clean completion hands the caller a silently short
        // answer, which is worse than an explicit failure.
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"partial"}}]}
            """);

        var failure = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, failure.Error.Kind);
        Assert.AreEqual(0, events.OfType<InferenceEvent.Completed>().Count());
    }

    [TestMethod]
    public async Task SurfacesAnErrorBodyInsteadOfEndingSilently()
    {
        var events = await ReadAsync(
            """{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}""");

        var failure = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, failure.Error.Kind);
        StringAssert.Contains(failure.Error.Message, "Loading model");
    }

    [TestMethod]
    public async Task MapsAnAuthenticationErrorDistinctly()
    {
        var events = await ReadAsync(
            """{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}""");

        Assert.AreEqual(
            InferenceErrorKind.Unauthorized,
            events.OfType<InferenceEvent.Failed>().Single().Error.Kind);
    }

    [TestMethod]
    public async Task FailsOnAMalformedChunk()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":

            data: [DONE]
            """);

        Assert.AreEqual(InferenceErrorKind.Internal, events.OfType<InferenceEvent.Failed>().Single().Error.Kind);
    }

    [TestMethod]
    public async Task IgnoresBlankSeparatorLines()
    {
        var events = await ReadAsync("\n\ndata: {\"id\":\"a\",\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n\ndata: [DONE]\n");

        Assert.AreEqual("x", events.OfType<InferenceEvent.TextDelta>().Single().Text);
        Assert.AreEqual(1, events.OfType<InferenceEvent.Completed>().Count());
    }

    [TestMethod]
    public async Task ReportsUsageBeforeCompletion()
    {
        var events = await ReadAsync(
            """
            data: {"id":"a","choices":[{"delta":{"content":"x"}}],"usage":{"prompt_tokens":5,"completion_tokens":1}}

            data: [DONE]
            """);

        var usageIndex = events.FindIndex(e => e is InferenceEvent.UsageReported);
        var completedIndex = events.FindIndex(e => e is InferenceEvent.Completed);

        Assert.IsTrue(usageIndex >= 0 && usageIndex < completedIndex);
    }

    [TestMethod]
    public async Task PropagatesCancellation()
    {
        using var cts = new CancellationTokenSource();
        using var reader = new StringReader("""data: {"id":"a","choices":[{"delta":{"content":"x"}}]}""");

        await cts.CancelAsync();

        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
        {
            await foreach (var _ in LlamaServerStreamReader.ReadAsync(reader, Model, cts.Token))
            {
                // The enumerator must observe cancellation rather than draining to completion.
            }
        });
    }

    [TestMethod]
    public async Task FailsOnEmptyStreamWithoutDoneMarker()
    {
        foreach (var empty in new[] { string.Empty, "\n\n", ": keepalive\n\n" })
        {
            var textEvents = await ReadAsync(empty);
            var textFailure = textEvents.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.WorkerCrashed, textFailure.Error.Kind);
            Assert.AreEqual(0, textEvents.OfType<InferenceEvent.Completed>().Count());

            var streamEvents = await ReadUtf8Async(empty);
            var streamFailure = streamEvents.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.WorkerCrashed, streamFailure.Error.Kind);
            Assert.AreEqual(0, streamEvents.OfType<InferenceEvent.Completed>().Count());
        }
    }

    [TestMethod]
    public async Task AcceptsDataLinesWithoutOptionalSpaceAndAggregatesMultilineEvents()
    {
        const string sse =
            ": keepalive\n"
            + "event: message\n"
            + "id: 1\n"
            + "data:{\"id\":\"a\",\n"
            + "data: \"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
            + "data:[DONE]\n\n";

        foreach (var events in new[] { await ReadAsync(sse), await ReadUtf8Async(sse) })
        {
            Assert.AreEqual(1, events.OfType<InferenceEvent.Started>().Count());
            Assert.AreEqual("hi", events.OfType<InferenceEvent.TextDelta>().Single().Text);
            Assert.AreEqual(InferenceFinishReason.Stop, events.OfType<InferenceEvent.Completed>().Single().Reason);
        }
    }

    [TestMethod]
    public async Task RecognizesErrorEnvelopeInsideSseDataBeforeChatChunkParsing()
    {
        const string sse =
            """
            data: {"error":{"code":500,"message":"context window exceeded","type":"server_error"}}

            data: [DONE]
            """;

        foreach (var events in new[] { await ReadAsync(sse), await ReadUtf8Async(sse) })
        {
            var failure = events.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
            StringAssert.Contains(failure.Error.Message, "context window exceeded");
            Assert.AreEqual(0, events.OfType<InferenceEvent.Started>().Count());
            Assert.AreEqual(0, events.OfType<InferenceEvent.Completed>().Count());
        }
    }

    [TestMethod]
    public async Task NeverEmitsToolCallCompletedOnTruncatedToolArguments()
    {
        // Stream drops before [DONE] while tool arguments are half-written.
        const string truncatedStream =
            """
            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}
            """;

        foreach (var events in new[] { await ReadAsync(truncatedStream), await ReadUtf8Async(truncatedStream) })
        {
            Assert.AreEqual(1, events.OfType<InferenceEvent.ToolCallStarted>().Count());
            Assert.AreEqual(1, events.OfType<InferenceEvent.ToolCallArgumentsDelta>().Count());
            Assert.AreEqual(0, events.OfType<InferenceEvent.ToolCallCompleted>().Count());
            Assert.AreEqual(0, events.OfType<InferenceEvent.Completed>().Count());
            Assert.AreEqual(InferenceErrorKind.WorkerCrashed, events.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        }

        // Token budget exhausted mid-arguments (finish_reason = "length").
        const string lengthTruncated =
            """
            data: {"id":"a","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"lookup","arguments":"{\"q\":"}}]},"finish_reason":"length"}]}

            data: [DONE]
            """;

        var lengthEvents = await ReadUtf8Async(lengthTruncated);
        Assert.AreEqual(0, lengthEvents.OfType<InferenceEvent.ToolCallCompleted>().Count());
        Assert.AreEqual(InferenceFinishReason.Length, lengthEvents.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task MapsNonCancellationTransportReadErrorsToFailed()
    {
        var firstChunk = Encoding.UTF8.GetBytes(
            "data: {\"id\":\"a\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");

        await using var failingStream = new FailingStream(firstChunk);
        var streamEvents = new List<InferenceEvent>();
        await foreach (var evt in LlamaServerStreamReader.ReadAsync(failingStream, Model))
        {
            streamEvents.Add(evt);
        }

        Assert.AreEqual("hi", streamEvents.OfType<InferenceEvent.TextDelta>().Single().Text);
        var streamFailure = streamEvents.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, streamFailure.Error.Kind);
        StringAssert.Contains(streamFailure.Error.Detail!, "simulated socket reset");
        Assert.AreEqual(0, streamEvents.OfType<InferenceEvent.Completed>().Count());

        using var failingReader = new FailingTextReader(Encoding.UTF8.GetString(firstChunk));
        var textEvents = new List<InferenceEvent>();
        await foreach (var evt in LlamaServerStreamReader.ReadAsync(failingReader, Model))
        {
            textEvents.Add(evt);
        }

        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, textEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
    }

    [TestMethod]
    [DataRow("""{"id":"a","choices":[{"delta":{"content":123}}]}""")]
    [DataRow("""{"id":"a","choices":[{"delta":{"content":["x"]}}]}""")]
    [DataRow("""{"id":"a","choices":[{"delta":{"content":{"text":"x"}}}]}""")]
    [DataRow("""{"id":"a","choices":[{"delta":{"content":true}}]}""")]
    [DataRow("""{"id":"a","choices":[{"delta":{"reasoning_content":42}}]}""")]
    public async Task FailsExplicitlyOnMistypedContentOrReasoningContent(string badChunk)
    {
        var sse = $"data: {badChunk}\n\ndata: [DONE]\n\n";

        foreach (var events in new[] { await ReadAsync(sse), await ReadUtf8Async(sse) })
        {
            var failure = events.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
            Assert.AreEqual(0, events.OfType<InferenceEvent.Completed>().Count());
            Assert.AreEqual(0, events.OfType<InferenceEvent.TextDelta>().Count());
        }
    }

    [TestMethod]
    public async Task AcceptsJsonNullContentAndReasoningContent()
    {
        const string sse =
            """
            data: {"id":"a","choices":[{"delta":{"content":null,"reasoning_content":null}}]}

            data: {"id":"a","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}

            data: [DONE]
            """;

        foreach (var events in new[] { await ReadAsync(sse), await ReadUtf8Async(sse) })
        {
            Assert.AreEqual(0, events.OfType<InferenceEvent.Failed>().Count());
            Assert.AreEqual("ok", events.OfType<InferenceEvent.TextDelta>().Single().Text);
            Assert.AreEqual(InferenceFinishReason.Stop, events.OfType<InferenceEvent.Completed>().Single().Reason);
        }
    }

    [TestMethod]
    public async Task AllocationBudget_StaysUnder800BytesPerDeltaAcrossTenThousandDeltas()
    {
        const int DeltaCount = 10_000;
        var builder = new StringBuilder(DeltaCount * 80);
        for (var i = 0; i < DeltaCount; i++)
        {
            builder.Append("data: {\"id\":\"chatcmpl-bench\",\"created\":1800000000,\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}\n\n");
        }

        builder.Append("data: {\"id\":\"chatcmpl-bench\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":10000}}\n\n");
        builder.Append("data: [DONE]\n\n");

        var textPayload = builder.ToString();
        var utf8Payload = Encoding.UTF8.GetBytes(textPayload);

        // Warm up JIT / ArrayPool before measuring steady-state allocations.
        await DrainStreamAsync(utf8Payload);
        await DrainTextAsync(textPayload);

        var beforeStream = GC.GetAllocatedBytesForCurrentThread();
        var streamDeltas = await DrainStreamAsync(utf8Payload);
        var streamAllocated = GC.GetAllocatedBytesForCurrentThread() - beforeStream;

        Assert.AreEqual(DeltaCount, streamDeltas);
        var streamBytesPerDelta = (double)streamAllocated / DeltaCount;
        Assert.IsLessThan(
            800.0,
            streamBytesPerDelta,
            $"UTF-8 hot path allocated {streamBytesPerDelta:F1} B/delta (limit < 800 B/delta).");

        var beforeText = GC.GetAllocatedBytesForCurrentThread();
        var textDeltas = await DrainTextAsync(textPayload);
        var textAllocated = GC.GetAllocatedBytesForCurrentThread() - beforeText;

        Assert.AreEqual(DeltaCount, textDeltas);
        var textBytesPerDelta = (double)textAllocated / DeltaCount;
        Assert.IsLessThan(
            800.0,
            textBytesPerDelta,
            $"TextReader path allocated {textBytesPerDelta:F1} B/delta (limit < 800 B/delta).");
    }

    private static async Task<int> DrainStreamAsync(byte[] utf8Payload)
    {
        using var stream = new MemoryStream(utf8Payload, writable: false);
        var count = 0;
        await foreach (var evt in LlamaServerStreamReader.ReadAsync(stream, Model))
        {
            if (evt is InferenceEvent.TextDelta)
            {
                count++;
            }
        }

        return count;
    }

    private static async Task<int> DrainTextAsync(string textPayload)
    {
        using var reader = new StringReader(textPayload);
        var count = 0;
        await foreach (var evt in LlamaServerStreamReader.ReadAsync(reader, Model))
        {
            if (evt is InferenceEvent.TextDelta)
            {
                count++;
            }
        }

        return count;
    }

    private static async Task<List<InferenceEvent>> ReadUtf8Async(string sse)
    {
        using var stream = new MemoryStream(Encoding.UTF8.GetBytes(sse), writable: false);
        var events = new List<InferenceEvent>();

        await foreach (var evt in LlamaServerStreamReader.ReadAsync(stream, Model))
        {
            events.Add(evt);
        }

        return events;
    }

    private sealed class FailingStream(byte[] initial) : Stream
    {
        private bool _sentInitial;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (!_sentInitial)
            {
                _sentInitial = true;
                initial.CopyTo(buffer);
                return ValueTask.FromResult(initial.Length);
            }

            throw new IOException("simulated socket reset");
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new IOException("simulated socket reset");

        public override void Flush()
        {
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class FailingTextReader(string initial) : TextReader
    {
        private bool _sentInitial;

        public override ValueTask<int> ReadAsync(Memory<char> buffer, CancellationToken cancellationToken = default)
        {
            if (!_sentInitial)
            {
                _sentInitial = true;
                initial.AsSpan().CopyTo(buffer.Span);
                return ValueTask.FromResult(initial.Length);
            }

            throw new IOException("simulated reader fault");
        }
    }
}
