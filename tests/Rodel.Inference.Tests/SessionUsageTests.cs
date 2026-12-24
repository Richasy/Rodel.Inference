// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// What a conversation cost, and the arithmetic that makes it honest.
/// </summary>
[TestClass]
public sealed class SessionUsageTests
{
    private static InferenceUsage Turn(
        int prompt,
        int completion,
        int cached = 0,
        int? processed = null,
        double? promptMs = null,
        double? completionMs = null) =>
        new(prompt, completion, cached, processed, promptMs, completionMs);

    [TestMethod]
    public void Empty_HasNothingToReport()
    {
        Assert.IsFalse(SessionUsage.Empty.HasAnything);
        Assert.AreEqual(0, SessionUsageView.Rows(SessionUsage.Empty).Count);
    }

    [TestMethod]
    public void Add_SumsTheTokensOfEveryTurn()
    {
        var session = SessionUsage.Empty
            .Add(Turn(prompt: 10, completion: 5))
            .Add(Turn(prompt: 30, completion: 7));

        Assert.AreEqual(2, session.Turns);
        Assert.AreEqual(40, session.PromptTokens);
        Assert.AreEqual(12, session.CompletionTokens);
        Assert.AreEqual(52, session.TotalTokens);
    }

    /// <summary>
    /// The load-bearing rule: a session rate is total tokens over total time, never the mean of the
    /// per-turn rates. The two turns here run at 100 and 10 tokens per second; averaging the rates
    /// gives 55, which weights a 10-token turn the same as a 1000-token one.
    /// </summary>
    [TestMethod]
    public void CompletionTokensPerSecond_IsTotalsOverTotals_NotAnAverageOfRates()
    {
        var session = SessionUsage.Empty
            .Add(Turn(prompt: 1, completion: 1000, completionMs: 10_000))
            .Add(Turn(prompt: 1, completion: 10, completionMs: 1_000));

        // 1010 tokens over 11 seconds.
        Assert.AreEqual(91.8, session.CompletionTokensPerSecond!.Value, 0.1);

        var meanOfRates = (100 + 10) / 2.0;
        Assert.AreNotEqual(meanOfRates, session.CompletionTokensPerSecond!.Value, 1.0);
    }

    [TestMethod]
    public void PromptTokensPerSecond_MeasuresOnlyWhatWasActuallyComputed()
    {
        // A second turn in a conversation reuses almost the whole prompt, so the prefill rate is
        // over the nine tokens that were processed rather than the 421 that were billed.
        var session = SessionUsage.Empty
            .Add(Turn(prompt: 421, completion: 8, cached: 412, processed: 9, promptMs: 90));

        Assert.AreEqual(100, session.PromptTokensPerSecond!.Value, 0.001);
        Assert.AreEqual(421, session.PromptTokens);
        Assert.AreEqual(412, session.CachedPromptTokens);
    }

    /// <summary>
    /// A turn that reported counts but no durations still adds to what the conversation cost, and
    /// must not add to a rate whose denominator it contributed nothing to.
    /// </summary>
    [TestMethod]
    public void Add_DoesNotLetAnUntimedTurnInflateTheRate()
    {
        var session = SessionUsage.Empty
            .Add(Turn(prompt: 1, completion: 100, completionMs: 10_000))
            .Add(Turn(prompt: 1, completion: 900));

        Assert.AreEqual(1000, session.CompletionTokens);
        Assert.AreEqual(10, session.CompletionTokensPerSecond!.Value, 0.001);
    }

    [TestMethod]
    public void Rates_AreAbsentRatherThanInfiniteWhenNothingWasTimed()
    {
        var session = SessionUsage.Empty.Add(Turn(prompt: 5, completion: 5));

        Assert.IsNull(session.PromptTokensPerSecond);
        Assert.IsNull(session.CompletionTokensPerSecond);
    }

    [TestMethod]
    public void Add_CountsATurnThatReportedNothingSoTheTotalCanBeCalledShort()
    {
        var session = SessionUsage.Empty
            .Add(Turn(prompt: 10, completion: 5, completionMs: 1_000))
            .Add(usage: null);

        Assert.AreEqual(2, session.Turns);
        Assert.AreEqual(1, session.UnmeasuredTurns);
        Assert.AreEqual(15, session.TotalTokens);
    }
}

/// <summary>
/// What the summary says, asserted as data rather than as a drawing.
/// </summary>
[TestClass]
public sealed class SessionUsageViewTests
{
    private static string Text(IReadOnlyList<ConsoleRow> rows) =>
        string.Join("\n", rows.Select(row => string.Join(" ", row.Cells.Select(cell => cell.Text))));

    [TestMethod]
    public void Rows_ReportPromptCompletionAndTotal()
    {
        var session = SessionUsage.Empty
            .Add(new InferenceUsage(100, 50, 0, 100, 1_000, 5_000));

        var text = Text(SessionUsageView.Rows(session));

        StringAssert.Contains(text, "prompt");
        StringAssert.Contains(text, "completion");
        StringAssert.Contains(text, "150");
        StringAssert.Contains(text, "10.0 tok/s");
    }

    /// <summary>
    /// The heading names how much conversation the numbers cover. It first carried the generation
    /// rate, which the completion row already states — a duplicate that only became visible when
    /// the summary was rendered rather than asserted.
    /// </summary>
    [TestMethod]
    public void Write_NamesTheTurnCountOnceAndTheRateOnce()
    {
        var writer = new StringWriter();
        var session = SessionUsage.Empty
            .Add(new InferenceUsage(15, 170, 0, 15, 14.068, 286.632))
            .Add(new InferenceUsage(32, 1174, 15, 17, 16.893, 3310.368));

        SessionUsageView.Write(new ConsoleReporter(writer, interactive: true), session, rendering: true);

        var rendered = writer.ToString();
        StringAssert.Contains(rendered, "2 turns");
        Assert.AreEqual(1, Occurrences(rendered, "2 turns"), rendered);
        Assert.AreEqual(1, Occurrences(rendered, "373.6 tok/s"), rendered);
    }

    private static int Occurrences(string text, string value)
    {
        var count = 0;
        var at = text.IndexOf(value, StringComparison.Ordinal);
        while (at >= 0)
        {
            count++;
            at = text.IndexOf(value, at + value.Length, StringComparison.Ordinal);
        }

        return count;
    }

    [TestMethod]
    public void Rows_NameTheReusedPrefixWhenThereWasOne()
    {
        var session = SessionUsage.Empty
            .Add(new InferenceUsage(421, 8, 412, 9, 90, 1_000));

        StringAssert.Contains(Text(SessionUsageView.Rows(session)), "412 cached");
    }

    [TestMethod]
    public void Rows_SayTheTotalIsShortWhenATurnReportedNothing()
    {
        var session = SessionUsage.Empty
            .Add(new InferenceUsage(10, 5, 0, 10, 100, 100))
            .Add(usage: null);

        StringAssert.Contains(Text(SessionUsageView.Rows(session)), "the total is short");
    }

    [TestMethod]
    public void Rows_OmitARateNobodyMeasured()
    {
        var session = SessionUsage.Empty.Add(new InferenceUsage(10, 5));

        var text = Text(SessionUsageView.Rows(session));

        Assert.IsFalse(text.Contains("tok/s", StringComparison.Ordinal), text);
    }

    /// <summary>
    /// A transcript is the answer. ollama writes decoration into redirected output —
    /// <see href="https://github.com/ollama/ollama/issues/16785">#16785</see> — and this repository's
    /// rule is that a piped run carries content and nothing else.
    /// </summary>
    [TestMethod]
    public void Write_PrintsNothingWhenOutputIsRedirected()
    {
        var writer = new StringWriter();
        var session = SessionUsage.Empty.Add(new InferenceUsage(10, 5, 0, 10, 100, 100));

        SessionUsageView.Write(new ConsoleReporter(writer, interactive: false), session, rendering: false);

        Assert.AreEqual(string.Empty, writer.ToString());
    }

    [TestMethod]
    public void Write_PrintsNothingForAConversationThatNeverRanATurn()
    {
        var writer = new StringWriter();

        SessionUsageView.Write(new ConsoleReporter(writer, interactive: false), SessionUsage.Empty, rendering: true);

        Assert.AreEqual(string.Empty, writer.ToString());
    }
}

/// <summary>
/// The canonical measurement, and the division that must never produce a non-finite number.
/// </summary>
[TestClass]
public sealed class InferenceUsageTests
{
    [TestMethod]
    public void Rates_AreDerivedFromTheDurations()
    {
        var usage = new InferenceUsage(421, 100, 412, 9, 90, 5_000);

        Assert.AreEqual(100, usage.PromptTokensPerSecond!.Value, 0.001);
        Assert.AreEqual(20, usage.CompletionTokensPerSecond!.Value, 0.001);
    }

    /// <summary>
    /// Upstream computes the same quotients with no guard, so a zero-length measurement yields an
    /// infinity there. <c>System.Text.Json</c> refuses to write one, which would turn a cosmetic
    /// edge case into a failed response — so the guard lives at the source, not at each renderer.
    /// </summary>
    [TestMethod]
    public void Rates_AreNullRatherThanInfiniteWhenNoTimePassed()
    {
        var usage = new InferenceUsage(10, 10, 0, 10, 0, 0);

        Assert.IsNull(usage.PromptTokensPerSecond);
        Assert.IsNull(usage.CompletionTokensPerSecond);
    }

    [TestMethod]
    public void Rates_AreNullWhenTheBackendReportedNoDuration()
    {
        var usage = new InferenceUsage(10, 10);

        Assert.IsNull(usage.PromptTokensPerSecond);
        Assert.IsNull(usage.CompletionTokensPerSecond);
    }
}

/// <summary>
/// The bridge across <c>Microsoft.Extensions.AI</c>, whose usage shape holds counts and nothing else.
/// </summary>
[TestClass]
public sealed class UsageDetailsBridgeTests
{
    /// <summary>
    /// The writer and the reader are one fact spelled twice; this is what keeps them in agreement.
    /// </summary>
    [TestMethod]
    public void RoundTrip_PreservesEveryReportedMeasurement()
    {
        var original = new InferenceUsage(421, 100, 412, 9, 90, 5_000);

        var details = new UsageDetails
        {
            InputTokenCount = original.PromptTokens,
            OutputTokenCount = original.CompletionTokens,
            TotalTokenCount = original.TotalTokens,
        }.Record(original);

        Assert.AreEqual(original, details.ToInferenceUsage());
    }

    [TestMethod]
    public void RoundTrip_KeepsSilenceSilentRatherThanReportingZero()
    {
        var original = new InferenceUsage(10, 5);

        var details = new UsageDetails
        {
            InputTokenCount = original.PromptTokens,
            OutputTokenCount = original.CompletionTokens,
        }.Record(original);

        var read = details.ToInferenceUsage();

        Assert.IsNull(read.PromptMilliseconds);
        Assert.IsNull(read.CompletionMilliseconds);
        Assert.IsNull(read.PromptTokensProcessed);
        Assert.AreEqual(0, read.CachedPromptTokens);
    }

    /// <summary>
    /// The dictionary holds integers, so a sub-millisecond generation would round to zero and be
    /// read back as "measured, and it took no time" — which the rate guard then rejects, turning a
    /// fast turn into an unreported one.
    /// </summary>
    [TestMethod]
    public void RoundTrip_KeepsASubMillisecondMeasurementVisible()
    {
        var details = new UsageDetails().Record(new InferenceUsage(1, 1, 0, 1, 0.4, 0.4));

        Assert.AreEqual(1, details.ToInferenceUsage().CompletionMilliseconds);
    }
}

/// <summary>
/// The seam where canonical events become a turn's cost.
/// </summary>
/// <remarks>
/// This switch is where the model's reasoning was silently dropped by a case with no variable, and
/// the counts were reaching it and stopping in exactly the same way. Asserted against a scripted
/// worker so the mapping is checked rather than assumed.
/// </remarks>
[TestClass]
public sealed class RunTurnOutcomeTests
{
    private static readonly ModelId Model =
        new() { Name = "qwen3.6:27b", Digest = "sha256:" + new string('a', 64) };

    private static Task<TurnOutcome> RunAsync(params InferenceEvent[] events) =>
        RunCommand.StreamAsync(
            new ScriptedTurnWorker(events),
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")]),
            ThinkingDisplay.Never,
            "generating",
            CancellationToken.None);

    [TestMethod]
    public async Task Reports_TheCostCarriedOnTheTerminalEvent()
    {
        var outcome = await RunAsync(
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(
                InferenceFinishReason.Stop,
                new InferenceUsage(421, 100, 412, 9, 90, 5_000)));

        Assert.IsFalse(outcome.Failed);
        Assert.AreEqual(new InferenceUsage(421, 100, 412, 9, 90, 5_000), outcome.Usage);
    }

    [TestMethod]
    public async Task Reports_TheCostAnnouncedBeforeCompletion()
    {
        var outcome = await RunAsync(
            new InferenceEvent.UsageReported(new InferenceUsage(5, 2, 0, 5, 10, 20)),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        Assert.AreEqual(5, outcome.Usage!.Value.PromptTokens);
        Assert.AreEqual(20, outcome.Usage.Value.CompletionMilliseconds);
    }

    [TestMethod]
    public async Task Reports_NoCostWhenTheBackendNeverSentAny()
    {
        var outcome = await RunAsync(
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null));

        Assert.IsFalse(outcome.Failed);
        Assert.IsNull(outcome.Usage);
    }

    [TestMethod]
    public async Task Reports_ABrokenTurnWhenTheStreamFailed()
    {
        var outcome = await RunAsync(
            new InferenceEvent.TextDelta("partial"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "gone")));

        Assert.IsTrue(outcome.Failed);
        Assert.IsNull(outcome.Usage);
    }

    /// <summary>
    /// A worker that dies part-way through severs the connection carrying its stream, and nothing
    /// turns that into a canonical event. Uncaught it escapes the chat loop entirely — measured
    /// against a real run as an unhandled <c>IOException</c> printing a stack trace, and skipping
    /// everything the loop prints on the way out.
    /// </summary>
    [TestMethod]
    public async Task Reports_ABrokenTurnWhenTheConnectionToTheWorkerDies()
    {
        var outcome = await RunCommand.StreamAsync(
            new DyingTurnWorker(),
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")]),
            ThinkingDisplay.Never,
            "generating",
            CancellationToken.None);

        Assert.IsTrue(outcome.Failed);
        Assert.IsNull(outcome.Usage);
    }

    private sealed class DyingTurnWorker : IInferenceWorker
    {
        public ModelId Model => RunTurnOutcomeTests.Model;

        public ModelLoadOptions LoadOptions => new();

        public bool IsHealthy => false;

        public async IAsyncEnumerable<InferenceEvent> InferAsync(
            InferenceRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            yield return new InferenceEvent.Started("resp", Model, DateTimeOffset.UnixEpoch);
            yield return new InferenceEvent.TextDelta("half an ans");
            await Task.Yield();
            throw new IOException("Unable to read data from the transport connection.");
        }

        public ValueTask<EmbeddingResult> EmbedAsync(
            EmbeddingRequest request,
            CancellationToken cancellationToken = default) => throw new NotSupportedException();

        public ValueTask<RerankResult> RerankAsync(
            RerankRequest request,
            CancellationToken cancellationToken = default) => throw new NotSupportedException();

        public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
            => ValueTask.FromResult(new WorkerMetrics(0, new Dictionary<string, ulong>(), 0, null));

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class ScriptedTurnWorker(InferenceEvent[] events) : IInferenceWorker
    {
        public ModelId Model => RunTurnOutcomeTests.Model;

        public ModelLoadOptions LoadOptions => new();

        public bool IsHealthy => true;

        public async IAsyncEnumerable<InferenceEvent> InferAsync(
            InferenceRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            yield return new InferenceEvent.Started("resp", Model, DateTimeOffset.UnixEpoch);

            foreach (var evt in events)
            {
                await Task.Yield();
                yield return evt;
            }
        }

        public ValueTask<EmbeddingResult> EmbedAsync(
            EmbeddingRequest request,
            CancellationToken cancellationToken = default) => throw new NotSupportedException();

        public ValueTask<RerankResult> RerankAsync(
            RerankRequest request,
            CancellationToken cancellationToken = default) => throw new NotSupportedException();

        public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
            => ValueTask.FromResult(new WorkerMetrics(0, new Dictionary<string, ulong>(), 0, null));

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
