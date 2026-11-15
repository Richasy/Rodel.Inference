// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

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
}
