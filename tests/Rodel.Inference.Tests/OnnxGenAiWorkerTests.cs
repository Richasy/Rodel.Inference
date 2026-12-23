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
/// truncation, cancellation, early disposal, state transitions, and single-flight are all asserted
/// deterministically.
/// </remarks>
[TestClass]
public sealed class OnnxGenAiWorkerTests
{
    private static readonly ModelId Model = new() { Name = "phi", Digest = null };
    private static readonly IReadOnlyDictionary<string, ulong> DeviceMemory =
        new Dictionary<string, ulong> { ["CUDA0"] = 4096 };

    private static InferenceRequest TextRequest(string text = "hello") =>
        new([ChatMessage.FromText(ChatRole.User, text)], new SamplingOptions { MaxTokens = 16 });

    private static OnnxGenAiWorker Worker(
        ScriptedChannel channel,
        bool known = true,
        TimeSpan? grace = null,
        TimeProvider? timeProvider = null) =>
        new(
            Model,
            new ModelLoadOptions(),
            channel,
            DeviceMemory,
            known,
            timeProvider: timeProvider,
            cancelGrace: grace ?? TimeSpan.FromSeconds(5));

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

        var states = new List<OnnxGenAiWorkerState>();
        var worker = Worker(channel);
        worker.StateChanged += states.Add;
        var events = await Collect(worker).ConfigureAwait(false);

        Assert.IsInstanceOfType<InferenceEvent.Started>(events[0]);
        Assert.AreEqual("Hello", string.Concat(events.OfType<InferenceEvent.TextDelta>().Select(delta => delta.Text)));
        Assert.IsTrue(events.OfType<InferenceEvent.UsageReported>().Any());

        var completed = events.OfType<InferenceEvent.Completed>().Single();
        Assert.AreEqual(InferenceFinishReason.Stop, completed.Reason);
        Assert.AreEqual(2, completed.Usage!.Value.CompletionTokens);

        // Explicit state machine progression on normal completion.
        CollectionAssert.AreEqual(
            new[]
            {
                OnnxGenAiWorkerState.Sending,
                OnnxGenAiWorkerState.Generating,
                OnnxGenAiWorkerState.TerminalConsumed,
                OnnxGenAiWorkerState.Idle,
            },
            states);

        // A command was sent, and it was a versioned correlated infer.
        Assert.AreEqual(1, channel.Sent.Count);
        var sentCommand = OnnxGenAiProtocol.ReadCommand(channel.Sent[0]);
        Assert.AreEqual(OnnxGenAiFrames.ProtocolVersion, sentCommand.ProtocolVersion);
        Assert.AreEqual(OnnxGenAiFrames.Infer, sentCommand.Type);
        Assert.IsFalse(string.IsNullOrEmpty(sentCommand.RequestId));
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

        // A worker that ended mid-answer is retired and not reused.
        Assert.IsFalse(worker.IsHealthy);
        Assert.AreEqual(OnnxGenAiWorkerState.Exited, worker.State);
    }

    [TestMethod]
    public async Task InferAsync_MalformedOversizedOrMismatchedFrameIsAnExplicitFailureAndRetiresWorker()
    {
        // Malformed JSON
        var badJson = new ScriptedChannel();
        badJson.EnqueueRaw("{ not a frame");
        var badJsonWorker = Worker(badJson);
        var badJsonEvents = await Collect(badJsonWorker).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.Internal, badJsonEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.IsFalse(badJsonWorker.IsHealthy);
        Assert.AreEqual(OnnxGenAiWorkerState.Exited, badJsonWorker.State);

        // Oversized inbound frame exception surfaced from bounded reader
        var oversized = new ScriptedChannel();
        oversized.EnqueueException(new OnnxGenAiProtocolException("An inbound frame exceeds the limit."));
        var oversizedWorker = Worker(oversized);
        var oversizedEvents = await Collect(oversizedWorker).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.Internal, oversizedEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.IsFalse(oversizedWorker.IsHealthy);

        // Missing text on text_delta (must never default to empty string)
        var missingText = new ScriptedChannel();
        missingText.EnqueueRaw("""{"protocol_version":2,"type":"text_delta","request_id":"x"}""");
        var missingTextWorker = Worker(missingText);
        var missingTextEvents = await Collect(missingTextWorker).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.Internal, missingTextEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.IsFalse(missingTextWorker.IsHealthy);

        // Unknown finish_reason (must never default to Stop)
        var badReason = new ScriptedChannel();
        badReason.EnqueueRaw("""{"protocol_version":2,"type":"completed","request_id":"x","finish_reason":"Mystery"}""");
        var badReasonWorker = Worker(badReason);
        var badReasonEvents = await Collect(badReasonWorker).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.Internal, badReasonEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.IsFalse(badReasonWorker.IsHealthy);

        // Mismatched request_id correlation
        var wrongId = new ScriptedChannel();
        wrongId.EnqueueExact(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.TextDelta,
            RequestId = "other-request",
            Text = "leaked",
        });
        var wrongIdWorker = Worker(wrongId);
        var wrongIdEvents = await Collect(wrongIdWorker).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.Internal, wrongIdEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
        Assert.IsFalse(wrongIdWorker.IsHealthy);
        Assert.IsFalse(wrongIdEvents.OfType<InferenceEvent.TextDelta>().Any());
    }

    [TestMethod]
    public async Task InferAsync_SendsCancelAndReportsCancelledWhenTheWorkerStops()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });

        // The worker acknowledges a cancel by completing with the cancelled reason for the same request_id.
        channel.OnSend = line =>
        {
            var cmd = OnnxGenAiProtocol.ReadCommand(line);
            if (cmd.Type == OnnxGenAiFrames.Cancel)
            {
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.Completed,
                    RequestId = cmd.RequestId,
                    FinishReason = "Cancelled",
                });
            }
        };

        using var cts = new CancellationTokenSource();
        var states = new List<OnnxGenAiWorkerState>();
        var worker = Worker(channel);
        worker.StateChanged += states.Add;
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
        Assert.IsTrue(worker.IsHealthy);
        CollectionAssert.AreEqual(
            new[]
            {
                OnnxGenAiWorkerState.Sending,
                OnnxGenAiWorkerState.Generating,
                OnnxGenAiWorkerState.Cancelling,
                OnnxGenAiWorkerState.Drained,
                OnnxGenAiWorkerState.Idle,
            },
            states);
    }

    [TestMethod]
    public async Task InferAsync_KillsAndMarksUnhealthyWhenTheWorkerIgnoresCancel()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });

        using var cts = new CancellationTokenSource();
        var worker = Worker(channel, grace: TimeSpan.FromMilliseconds(50));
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

        Assert.IsTrue(channel.TerminateCalled, "an unresponsive worker must be terminated.");
        Assert.IsFalse(worker.IsHealthy);
        Assert.AreEqual(OnnxGenAiWorkerState.Exited, worker.State);
        Assert.AreEqual(InferenceFinishReason.Cancelled, events.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task InferAsync_GraceDeadlineFiresIndependentlyOfBlockedCancelWrite()
    {
        var cancelWriteEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseBlockedWrite = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "Hi" });
        channel.OnSendAsync = async (line, token) =>
        {
            var cmd = OnnxGenAiProtocol.ReadCommand(line);
            if (cmd.Type == OnnxGenAiFrames.Cancel)
            {
                cancelWriteEntered.TrySetResult();
                // Simulate a wedged stdin pipe that never drains until process termination closes it.
                await releaseBlockedWrite.Task.WaitAsync(token).ConfigureAwait(false);
            }
        };
        channel.OnTerminate = () => releaseBlockedWrite.TrySetResult();

        using var cts = new CancellationTokenSource();
        var worker = Worker(channel, grace: TimeSpan.FromMilliseconds(50));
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

        Assert.IsTrue(cancelWriteEntered.Task.IsCompleted);
        Assert.IsTrue(channel.TerminateCalled, "grace deadline must retire the worker even when stdin cancel write blocks.");
        Assert.IsFalse(worker.IsHealthy);
        Assert.AreEqual(InferenceFinishReason.Cancelled, events.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task InferAsync_EarlyEnumeratorDisposalWithoutCancelDrainsRequestABeforeRequestBStarts()
    {
        var channel = new ScriptedChannel();
        var cancelSeen = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var reqBId = string.Empty;

        channel.OnSend = line =>
        {
            var cmd = OnnxGenAiProtocol.ReadCommand(line);
            if (cmd.Type == OnnxGenAiFrames.Infer && channel.Sent.Count == 1)
            {
                // Request A emits two deltas, then waits for cancel before completing.
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.TextDelta,
                    RequestId = cmd.RequestId,
                    Text = "A-part1",
                });
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.TextDelta,
                    RequestId = cmd.RequestId,
                    Text = "A-leftover",
                });
            }
            else if (cmd.Type == OnnxGenAiFrames.Cancel)
            {
                cancelSeen.TrySetResult(cmd.RequestId!);
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.Completed,
                    RequestId = cmd.RequestId,
                    FinishReason = "Cancelled",
                });
            }
            else if (cmd.Type == OnnxGenAiFrames.Infer)
            {
                reqBId = cmd.RequestId!;
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.TextDelta,
                    RequestId = reqBId,
                    Text = "B-only",
                });
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.Completed,
                    RequestId = reqBId,
                    FinishReason = "Stop",
                });
            }
        };

        var worker = Worker(channel);

        // Request A breaks out immediately after receiving A-part1 WITHOUT cancelling its token.
        await foreach (var evt in worker.InferAsync(TextRequest("A"), CancellationToken.None).ConfigureAwait(false))
        {
            if (evt is InferenceEvent.TextDelta delta)
            {
                Assert.AreEqual("A-part1", delta.Text);
                break;
            }
        }

        Assert.IsTrue(cancelSeen.Task.IsCompleted, "early disposal must cancel and drain Request A before releasing the gate.");
        Assert.IsTrue(worker.IsHealthy);
        Assert.AreEqual(OnnxGenAiWorkerState.Idle, worker.State);

        // Request B must NEVER receive A-leftover or A's Completed frame.
        var reqBEvents = await Collect(worker, TextRequest("B")).ConfigureAwait(false);
        Assert.AreEqual("B-only", string.Concat(reqBEvents.OfType<InferenceEvent.TextDelta>().Select(d => d.Text)));
        Assert.AreEqual(InferenceFinishReason.Stop, reqBEvents.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task InferAsync_EarlyEnumeratorDisposalRetiresUnresponsiveWorkerBeforeNextRequestAcquiresGate()
    {
        var channel = new ScriptedChannel();
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "A-part1" });

        var worker = Worker(channel, grace: TimeSpan.FromMilliseconds(50));

        await foreach (var evt in worker.InferAsync(TextRequest("A"), CancellationToken.None).ConfigureAwait(false))
        {
            if (evt is InferenceEvent.TextDelta)
            {
                break;
            }
        }

        // Worker ignored cancel during early-dispose drain, so it MUST be retired BEFORE gate release.
        Assert.IsTrue(channel.TerminateCalled);
        Assert.IsFalse(worker.IsHealthy);
        Assert.AreEqual(OnnxGenAiWorkerState.Exited, worker.State);

        var nextEvents = await Collect(worker, TextRequest("B")).ConfigureAwait(false);
        Assert.AreEqual(InferenceErrorKind.WorkerCrashed, nextEvents.OfType<InferenceEvent.Failed>().Single().Error.Kind);
    }

    [TestMethod]
    public async Task InferAsync_CancelOfRequestADoesNotKillRequestB()
    {
        var channel = new ScriptedChannel();
        var inferCount = 0;

        channel.OnSend = line =>
        {
            var cmd = OnnxGenAiProtocol.ReadCommand(line);
            if (cmd.Type == OnnxGenAiFrames.Infer)
            {
                inferCount++;
                if (inferCount == 1)
                {
                    channel.EnqueueExact(new OnnxGenAiResponseFrame
                    {
                        ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                        Type = OnnxGenAiFrames.TextDelta,
                        RequestId = cmd.RequestId,
                        Text = "A1",
                    });
                }
                else
                {
                    channel.EnqueueExact(new OnnxGenAiResponseFrame
                    {
                        ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                        Type = OnnxGenAiFrames.TextDelta,
                        RequestId = cmd.RequestId,
                        Text = "B1",
                    });
                    channel.EnqueueExact(new OnnxGenAiResponseFrame
                    {
                        ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                        Type = OnnxGenAiFrames.Completed,
                        RequestId = cmd.RequestId,
                        FinishReason = "Stop",
                    });
                }
            }
            else if (cmd.Type == OnnxGenAiFrames.Cancel)
            {
                channel.EnqueueExact(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.Completed,
                    RequestId = cmd.RequestId,
                    FinishReason = "Cancelled",
                });
            }
        };

        var worker = Worker(channel);
        using var reqACts = new CancellationTokenSource();
        await using (var enumA = worker.InferAsync(TextRequest("A"), reqACts.Token).GetAsyncEnumerator())
        {
            while (await enumA.MoveNextAsync().ConfigureAwait(false))
            {
                if (enumA.Current is InferenceEvent.TextDelta)
                {
                    reqACts.Cancel();
                }
            }
        }

        // Request B immediately after Request A's cancellation must succeed with Stop.
        var reqBEvents = await Collect(worker, TextRequest("B")).ConfigureAwait(false);
        Assert.AreEqual("B1", string.Concat(reqBEvents.OfType<InferenceEvent.TextDelta>().Select(d => d.Text)));
        Assert.AreEqual(InferenceFinishReason.Stop, reqBEvents.OfType<InferenceEvent.Completed>().Single().Reason);
    }

    [TestMethod]
    public async Task DisposeAsync_WithActiveAndQueuedRequests_CancelsQueuedRejectsNewAndDrainsCleanly()
    {
        var firstReadEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var channel = new ScriptedChannel
        {
            OnReadEntered = () => firstReadEntered.TrySetResult(),
        };
        var worker = Worker(channel);

        // Request A holds the gate and is actively blocked in ReadFrameAsync.
        var first = worker.InferAsync(TextRequest("A"), CancellationToken.None).GetAsyncEnumerator();
        Assert.IsTrue(await first.MoveNextAsync().ConfigureAwait(false)); // Started
        var firstNextTask = first.MoveNextAsync().AsTask();
        await firstReadEntered.Task.ConfigureAwait(false);

        // Request B is queued on WorkerRequestGate behind Request A.
        var second = worker.InferAsync(TextRequest("B"), CancellationToken.None).GetAsyncEnumerator();
        var secondStartTask = second.MoveNextAsync().AsTask();
        Assert.AreEqual(1, worker.QueuedRequestCount);

        // DisposeAsync starts: queued Request B must cancel immediately (never ObjectDisposedException
        // from SemaphoreSlim and never hang), new Request C must fail with ObjectDisposedException,
        // and terminating the channel unblocks Request A so DisposeAsync completes cleanly.
        var disposeTask = worker.DisposeAsync().AsTask();

        await Assert.ThrowsAsync<OperationCanceledException>(async () => await secondStartTask.ConfigureAwait(false))
            .ConfigureAwait(false);

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
        {
            await using var third = worker.InferAsync(TextRequest("C"), CancellationToken.None).GetAsyncEnumerator();
            await third.MoveNextAsync().ConfigureAwait(false);
        }).ConfigureAwait(false);

        // Drain Request A to release its lease and allow DisposeAsync to finish cleanly.
        Assert.IsTrue(await firstNextTask.ConfigureAwait(false)); // Failed(WorkerCrashed)
        Assert.IsFalse(await first.MoveNextAsync().ConfigureAwait(false));
        await first.DisposeAsync().ConfigureAwait(false);
        await second.DisposeAsync().ConfigureAwait(false);

        await disposeTask.ConfigureAwait(false);
        Assert.IsTrue(channel.TerminateCalled);
        Assert.IsFalse(worker.IsHealthy);
    }

    [TestMethod]
    public async Task InferAsync_IsSingleFlight()
    {
        var firstReadEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var channel = new ScriptedChannel
        {
            OnReadEntered = () => firstReadEntered.TrySetResult(),
        };
        var worker = Worker(channel);

        // A holds the single-flight slot: it has sent its infer and arrived at ReadFrameAsync.
        await using var first = worker.InferAsync(TextRequest("a"), CancellationToken.None).GetAsyncEnumerator();
        Assert.IsTrue(await first.MoveNextAsync().ConfigureAwait(false)); // Started
        Assert.IsInstanceOfType<InferenceEvent.Started>(first.Current);
        var firstFrame = first.MoveNextAsync(); // sends infer and blocks reading
        await firstReadEntered.Task.ConfigureAwait(false);

        await using var second = worker.InferAsync(TextRequest("b"), CancellationToken.None).GetAsyncEnumerator();
        var secondStarted = second.MoveNextAsync().AsTask();

        // Deterministic slot-arrival assertion: B is queued on WorkerRequestGate without racing a sleep.
        Assert.AreEqual(1, worker.QueuedRequestCount, "the second request must queue while the first holds the slot.");
        Assert.IsFalse(secondStarted.IsCompleted, "the second request must not start while the first holds the slot.");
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
    public async Task InferAsync_ZeroMaxTokensFailsAsInvalidRequestWithoutSendingOrRetiringWorker()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);
        var invalid = new InferenceRequest(
            [ChatMessage.FromText(ChatRole.User, "hi")],
            new SamplingOptions { MaxTokens = 0 });

        var events = await Collect(worker, invalid).ConfigureAwait(false);

        var failed = events.OfType<InferenceEvent.Failed>().Single();
        Assert.AreEqual(InferenceErrorKind.InvalidRequest, failed.Error.Kind);
        Assert.AreEqual(0, channel.Sent.Count, "semantically invalid commands must fail before sending");
        Assert.IsTrue(worker.IsHealthy, "rejecting an invalid request must keep a healthy worker alive");
        Assert.AreEqual(OnnxGenAiWorkerState.Idle, worker.State);

        // Subsequent valid request on the exact same worker succeeds normally.
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = "ok" });
        channel.Enqueue(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.Completed, FinishReason = "Stop" });

        var followUp = await Collect(worker, TextRequest("after")).ConfigureAwait(false);
        Assert.AreEqual("ok", string.Concat(followUp.OfType<InferenceEvent.TextDelta>().Select(d => d.Text)));
        Assert.AreEqual(InferenceFinishReason.Stop, followUp.OfType<InferenceEvent.Completed>().Single().Reason);
        Assert.IsTrue(worker.IsHealthy);
    }

    [TestMethod]
    public async Task InferAsync_RefusesFrequencyPenaltyAndHistoricalToolMessagesLocally()
    {
        var channel = new ScriptedChannel();
        var worker = Worker(channel);

        InferenceRequest[] unsupported =
        [
            new([ChatMessage.FromText(ChatRole.User, "hi")], new SamplingOptions { FrequencyPenalty = 0.25f }),
            new([ChatMessage.FromText(ChatRole.User, "hi"), new ChatMessage(ChatRole.Assistant, [new ContentPart.Text(string.Empty)], ToolCalls: [new ToolCall("c1", "lookup", "{}")])]),
            new([ChatMessage.FromText(ChatRole.User, "hi"), new ChatMessage(ChatRole.Tool, [new ContentPart.Text("42")], ToolCallId: "c1")]),
            new([new ChatMessage(ChatRole.User, [new ContentPart.Text("hi")], ToolCallId: "c1")]),
        ];

        foreach (var request in unsupported)
        {
            var events = await Collect(worker, request).ConfigureAwait(false);
            var failed = events.OfType<InferenceEvent.Failed>().Single();
            Assert.AreEqual(InferenceErrorKind.InvalidRequest, failed.Error.Kind);
        }

        Assert.AreEqual(0, channel.Sent.Count, "unsupported requests must be refused before reaching the worker.");
        Assert.IsTrue(worker.IsHealthy);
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
        private readonly Channel<Func<string?, string?>> _frames =
            System.Threading.Channels.Channel.CreateUnbounded<Func<string?, string?>>();
        private string? _lastInferRequestId;

        public List<string> Sent { get; } = [];

        public bool HasExited { get; private set; }

        public ulong ResidentBytes => 4096;

        public bool TerminateCalled { get; private set; }

        public Action<string>? OnSend { get; set; }

        public Func<string, CancellationToken, Task>? OnSendAsync { get; set; }

        public Action? OnReadEntered { get; set; }

        public Action? OnTerminate { get; set; }

        /// <summary>Enqueues a response frame, automatically stamping ProtocolVersion and correlating to the active Infer request_id.</summary>
        public void Enqueue(OnnxGenAiResponseFrame frame) =>
            _frames.Writer.TryWrite(activeRequestId => OnnxGenAiProtocol.WriteResponse(frame with
            {
                ProtocolVersion = frame.ProtocolVersion ?? OnnxGenAiFrames.ProtocolVersion,
                RequestId = frame.RequestId ?? activeRequestId,
            }));

        /// <summary>Enqueues a response frame with its exact fields preserved (for mismatch/version tests).</summary>
        public void EnqueueExact(OnnxGenAiResponseFrame frame) =>
            _frames.Writer.TryWrite(_ => OnnxGenAiProtocol.WriteResponse(frame));

        public void EnqueueRaw(string line) => _frames.Writer.TryWrite(_ => line);

        public void EnqueueException(Exception failure) => _frames.Writer.TryWrite(_ => throw failure);

        public void End() => _frames.Writer.TryWrite(_ => null);

        public async ValueTask SendAsync(string line, CancellationToken cancellationToken)
        {
            Sent.Add(line);
            var cmd = OnnxGenAiProtocol.ReadCommand(line);
            if (cmd.Type == OnnxGenAiFrames.Infer)
            {
                _lastInferRequestId = cmd.RequestId;
            }

            OnSend?.Invoke(line);
            if (OnSendAsync is not null)
            {
                await OnSendAsync(line, cancellationToken).ConfigureAwait(false);
            }
        }

        public async ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken)
        {
            OnReadEntered?.Invoke();
            var producer = await _frames.Reader.ReadAsync(cancellationToken).ConfigureAwait(false);
            return producer(_lastInferRequestId);
        }

        public Task TerminateAndWaitAsync()
        {
            TerminateCalled = true;
            HasExited = true;
            OnTerminate?.Invoke();
            _frames.Writer.TryWrite(_ => null);
            return Task.CompletedTask;
        }

        public ValueTask DisposeAsync()
        {
            HasExited = true;
            _frames.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }
}
