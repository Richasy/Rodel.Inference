// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Threading.Channels;

namespace Rodel.Inference.Tests;

/// <summary>
/// The parent side of an ONNX Runtime GenAI worker, driven by a scripted stdio channel.
/// </summary>
/// <remarks>
/// No process, no CUDA, no model. The channel replays frames a real worker would, so streaming,
/// truncation, cancellation and single-flight are all asserted deterministically.
/// </remarks>
[TestClass]
public sealed class OnnxGenAiWorkerTests
{
    private static readonly ModelId Model = new() { Name = "phi", Digest = null };
    private static readonly IReadOnlyDictionary<string, ulong> DeviceMemory =
        new Dictionary<string, ulong> { ["CUDA0"] = 4096 };

    private static InferenceRequest TextRequest(string text = "hello") =>
        new([ChatMessage.FromText(ChatRole.User, text)], new SamplingOptions { MaxTokens = 16 });

    private static OnnxGenAiWorker Worker(ScriptedChannel channel, bool known = true, TimeSpan? grace = null) =>
        new(Model, new ModelLoadOptions(), channel, DeviceMemory, known, cancelGrace: grace ?? TimeSpan.FromSeconds(5));

    [TestMethod]
    public async Task InferAsync_StreamsDeltasUsageAndCompletion()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hel" });
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "lo" });
        channel.Enqueue(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.Usage,
            Usage = new OnnxGenAiUsageDto { PromptTokens = 3, CompletionTokens = 2 },
        });
        channel.Enqueue(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.Completed,
            FinishReason = "Stop",
            Usage = new OnnxGenAiUsageDto { PromptTokens = 3, CompletionTokens = 2, CompletionMilliseconds = 8 },
        });

        var worker = Worker(channel);
        var events = await Collect(worker).ConfigureAwait(false);

        Assert.IsInstanceOfType<InferenceEvent.Started>(events[0]);
        Assert.AreEqual("Hello", string.Concat(events.OfType<InferenceEvent.TextDelta>().Select(delta => delta.Text)));
        Assert.IsTrue(events.OfType<InferenceEvent.UsageReported>().Any());

        var completed = events.OfType<InferenceEvent.Completed>().Single();
        Assert.AreEqual(InferenceFinishReason.Stop, completed.Reason);
        Assert.AreEqual(2, completed.Usage!.Value.CompletionTokens);

        // A command was sent, and it was an infer.
        Assert.AreEqual(1, channel.Sent.Count);
        StringAssert.Contains(channel.Sent[0], "\"infer\"", StringComparison.Ordinal);
    }

    [TestMethod]
    public async Task InferAsync_TreatsEndOfStreamWithoutTerminalAsACrash()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });
        channel.End();

        var worker = Worker(channel);
        var events = await Collect(worker).ConfigureAwait(false);

        var failed = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, failed.Error.Kind);

        // A worker that ended mid-answer is not reused.
        Assert.IsFalse(worker.IsHealthy);
    }

    [TestMethod]
    public async Task InferAsync_MalformedFrameIsAnExplicitFailure()
    {
        var channel = new ScriptedChannel();
        channel.EnqueueRaw("{ not a frame");

        var worker = Worker(channel);
        var events = await Collect(worker).ConfigureAwait(false);

        var failed = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.Internal, failed.Error.Kind);
    }

    [TestMethod]
    public async Task InferAsync_SendsCancelAndReportsCancelledWhenTheWorkerStops()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });

        // The worker acknowledges a cancel by completing with the cancelled reason.
        channel.OnSend = line =>
        {
            if (line.Contains("\"cancel\"", StringComparison.Ordinal))
            {
                channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.Completed, FinishReason = "Cancelled" });
            }
        };

        using var cts = new CancellationTokenSource();
        var worker = Worker(channel);
        var events = new List<InferenceEvent>();

        await using var enumerator = worker.InferAsync(TextRequest(), cts.Token).GetAsyncEnumerator();
        while (await enumerator.MoveNextAsync().ConfigureAwait(false))
        {
            events.Add(enumerator.Current);
            if (enumerator.Current is InferenceEvent.TextDelta)
            {
                cts.Cancel();
            }
        }

        Assert.IsTrue(channel.Sent.Any(line => line.Contains("\"cancel\"", StringComparison.Ordinal)),
            "a cancel command must be sent to the worker.");
        var completed = events.OfType<InferenceEvent.Completed>().Single();
        Assert.AreEqual(InferenceFinishReason.Cancelled, completed.Reason);
    }

    [TestMethod]
    public async Task InferAsync_KillsAndMarksUnhealthyWhenTheWorkerIgnoresCancel()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });
        // OnSend does nothing: the worker never acknowledges the cancel.

        using var cts = new CancellationTokenSource();
        var worker = Worker(channel, grace: TimeSpan.FromMilliseconds(150));
        var events = new List<InferenceEvent>();

        await using var enumerator = worker.InferAsync(TextRequest(), cts.Token).GetAsyncEnumerator();
        while (await enumerator.MoveNextAsync().ConfigureAwait(false))
        {
            events.Add(enumerator.Current);
            if (enumerator.Current is InferenceEvent.TextDelta)
            {
                cts.Cancel();
            }
        }

        Assert.IsTrue(channel.KillTreeCalled, "an unresponsive worker must have its tree killed.");
        Assert.IsFalse(worker.IsHealthy);
        Assert.AreEqual(InferenceFinishReason.Cancelled, events.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task InferAsync_IsSingleFlight()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);

        // A holds the single-flight slot: it has sent its infer and is waiting for frames.
        await using var first = worker.InferAsync(TextRequest("a"), CancellationToken.None).GetAsyncEnumerator();
        Assert.IsTrue(await first.MoveNextAsync().ConfigureAwait(false));   // Started
        Assert.IsInstanceOfType<InferenceEvent.Started>(first.Current);
        var firstFrame = first.MoveNextAsync();                            // blocks reading

        await using var second = worker.InferAsync(TextRequest("b"), CancellationToken.None).GetAsyncEnumerator();
        var secondStarted = second.MoveNextAsync().AsTask();

        // B cannot even begin - it is stuck acquiring the slot A holds.
        var raced = await Task.WhenAny(secondStarted, Task.Delay(300)).ConfigureAwait(false);
        Assert.AreNotSame(secondStarted, raced, "the second request must not start while the first holds the slot.");
        Assert.AreEqual(1, channel.Sent.Count, "only the first request's command should have been sent.");

        // Complete A and advance it to the end so its finally runs and releases the slot.
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.Completed, FinishReason = "Stop" });
        Assert.IsTrue(await firstFrame.ConfigureAwait(false));
        Assert.IsInstanceOfType<InferenceEvent.Completed>(first.Current);
        Assert.IsFalse(await first.MoveNextAsync().ConfigureAwait(false));

        // Only now can B proceed.
        Assert.IsTrue(await secondStarted.ConfigureAwait(false));
        Assert.IsInstanceOfType<InferenceEvent.Started>(second.Current);

        // Drain B to completion so neither enumerator is left blocked on a read at disposal.
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.Completed, FinishReason = "Stop" });
        while (await second.MoveNextAsync().ConfigureAwait(false))
        {
        }
    }

    [TestMethod]
    public async Task InferAsync_RefusesToolsLocallyWithoutSendingAnything()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);
        var request = new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "hi")],
            Tools: [new ToolDefinition("t", "d", "{}")]);

        var events = await Collect(worker, request).ConfigureAwait(false);

        var failed = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.InvalidRequest, failed.Error.Kind);
        Assert.AreEqual(0, channel.Sent.Count, "a refused request must not reach the worker.");
    }

    [TestMethod]
    public async Task InferAsync_RefusesMediaLocally()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);
        var request = new InferenceRequest(
        [
            new ChatMessage(ChatRole.User, [new ContentPart.Image(new byte[] { 1, 2, 3 }, "image/png")]),
        ]);

        var events = await Collect(worker, request).ConfigureAwait(false);

        Assert.AreEqual(InferenceErrorKind.InvalidRequest, events.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.AreEqual(0, channel.Sent.Count);
    }

    [TestMethod]
    public async Task EmbedAndRerank_ThrowPreciseNotSupportedErrors()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);

        await Assert.ThrowsExactlyAsync<NotSupportedException>(
            async () => await worker.EmbedAsync(new EmbeddingRequest(["x"]))).ConfigureAwait(false);
        await Assert.ThrowsExactlyAsync<NotSupportedException>(
            async () => await worker.RerankAsync(new RerankRequest("q", ["d"]))).ConfigureAwait(false);
    }

    [TestMethod]
    public async Task CollectMetricsAsync_CarriesTheKnownFlagFromTheReadyHandshake()
    {
        var known = Worker(new ScriptedChannel(), known: true);
        Assert.IsTrue((await known.CollectMetricsAsync().ConfigureAwait(false)).DeviceMemoryKnown);

        var unknown = Worker(new ScriptedChannel(), known: false);
        var metrics = await unknown.CollectMetricsAsync().ConfigureAwait(false);
        Assert.IsFalse(metrics.DeviceMemoryKnown);
        Assert.AreEqual(4096UL, metrics.DeviceMemoryBytes["CUDA0"]);
    }

    [TestMethod]
    public void WorkerMetrics_DefaultsToKnownSoExistingBackendsStayEvictable()
    {
        // The llama.cpp worker constructs its metrics with the four-argument form, which defaults
        // DeviceMemoryKnown to true - so adding the flag did not silently take its residents out of
        // the eviction set. Asserted through the contract the llama worker uses.
        var metrics = new WorkerMetrics(0, new Dictionary<string, ulong>(), 0, DateTimeOffset.UnixEpoch);
        Assert.IsTrue(metrics.DeviceMemoryKnown);
    }

    private static async Task<List<InferenceEvent>> Collect(OnnxGenAiWorker worker, InferenceRequest? request = null)
    {
        var events = new List<InferenceEvent>();
        await foreach (var evt in worker.InferAsync(request ?? TextRequest()).ConfigureAwait(false))
        {
            events.Add(evt);
        }

        return events;
    }

    /// <summary>A scripted stdio channel: it records commands and replays frames a real worker would.</summary>
    private sealed class ScriptedChannel : IOnnxGenAiWorkerChannel
    {
        private readonly Channel<string?> _frames = System.Threading.Channels.Channel.CreateUnbounded<string?>();

        public List<string> Sent { get; } = [];

        public bool HasExited { get; private set; }

        public ulong ResidentBytes => 4096;

        public bool KillTreeCalled { get; private set; }

        public Action<string>? OnSend { get; set; }

        public void Enqueue(OnnxGenAiResponseFrame frame) => _frames.Writer.TryWrite(OnnxGenAiProtocol.WriteResponse(frame));

        public void EnqueueRaw(string line) => _frames.Writer.TryWrite(line);

        public void End() => _frames.Writer.TryWrite(null);

        public ValueTask SendAsync(string line, CancellationToken cancellationToken)
        {
            Sent.Add(line);
            OnSend?.Invoke(line);
            return ValueTask.CompletedTask;
        }

        public async ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken) =>
            await _frames.Reader.ReadAsync(cancellationToken).ConfigureAwait(false);

        public void KillTree()
        {
            KillTreeCalled = true;
            HasExited = true;
            _frames.Writer.TryWrite(null);
        }

        public ValueTask DisposeAsync()
        {
            HasExited = true;
            _frames.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }
}
