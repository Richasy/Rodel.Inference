// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// The bounded stop-sequence scanner: a stop spanning several token fragments is caught without its
/// prefix leaking, and text withheld as a possible stop is flushed when generation ends without one.
/// </summary>
[TestClass]
public sealed class OnnxGenAiStopSequenceScannerTests
{
    [TestMethod]
    public void Add_WithNoStops_EmitsEveryFragmentImmediately()
    {
        var scanner = new StopSequenceScanner([]);
        Assert.IsFalse(scanner.HasStops);

        var first = scanner.Add("hello ");
        var second = scanner.Add("world");

        Assert.AreEqual("hello ", first.Emit);
        Assert.IsFalse(first.Stopped);
        Assert.AreEqual("world", second.Emit);
        Assert.AreEqual(string.Empty, scanner.Flush());
    }

    [TestMethod]
    public void Add_AStopSplitAcrossFragments_DoesNotLeakItsPrefix()
    {
        var scanner = new StopSequenceScanner(["STOP"]);

        // "ST" could still become "STOP", so it is withheld rather than streamed.
        var withheld = scanner.Add("ST");
        Assert.AreEqual(string.Empty, withheld.Emit);
        Assert.IsFalse(withheld.Stopped);

        // "OP" completes the stop: the match is reported and nothing before it was emitted.
        var completed = scanner.Add("OP");
        Assert.AreEqual(string.Empty, completed.Emit);
        Assert.IsTrue(completed.Stopped);

        // Nothing remains withheld: the whole "STOP" was consumed by the match.
        Assert.AreEqual(string.Empty, scanner.Flush());
    }

    [TestMethod]
    public void Add_EmitsTheTextBeforeAStopAndDiscardsTheRest()
    {
        var scanner = new StopSequenceScanner(["<END>"]);

        Assert.AreEqual("Hi ", scanner.Add("Hi ").Emit);

        var hit = scanner.Add("there<END>and after");
        Assert.AreEqual("there", hit.Emit);
        Assert.IsTrue(hit.Stopped);
        Assert.AreEqual(string.Empty, scanner.Flush(), "text after the stop must be discarded.");
    }

    [TestMethod]
    public void Flush_EmitsAWithheldSuffixThatNeverBecameAStop()
    {
        var scanner = new StopSequenceScanner(["STOP"]);

        // " answer ST" arrives; "ST" is a possible stop prefix and is held back.
        var scan = scanner.Add("answer ST");
        Assert.AreEqual("answer ", scan.Emit);
        Assert.IsFalse(scan.Stopped);

        // Generation ends without the stop completing: the withheld suffix is ordinary output.
        Assert.AreEqual("ST", scanner.Flush());
    }

    [TestMethod]
    public void Add_ChoosesTheEarliestOfSeveralStops()
    {
        var scanner = new StopSequenceScanner(["\n\n", "END"]);

        var scan = scanner.Add("one\n\ntwo END");
        Assert.AreEqual("one", scan.Emit);
        Assert.IsTrue(scan.Stopped);
    }

    [TestMethod]
    public void Add_HoldsOnlyTheLongestStopPrefixSuffix()
    {
        var scanner = new StopSequenceScanner(["ABCDE"]);

        // "xxAB" ends in "AB", a prefix of the stop, so only "AB" is withheld and "xx" is emitted.
        var scan = scanner.Add("xxAB");
        Assert.AreEqual("xx", scan.Emit);
        Assert.IsFalse(scan.Stopped);

        // A non-matching continuation releases the held prefix as ordinary text.
        var next = scanner.Add("Z");
        Assert.AreEqual("ABZ", next.Emit);
        Assert.IsFalse(next.Stopped);
    }

    [TestMethod]
    public void Add_NonMatchingPieceWithEmptyPendingReturnsOriginalInstanceWithoutReallocating()
    {
        var scanner = new StopSequenceScanner(["<STOP>"]);
        var piece = "ordinary token ";

        var scan = scanner.Add(piece);
        Assert.IsFalse(scan.Stopped);
        Assert.IsTrue(ReferenceEquals(piece, scan.Emit));
    }

    [TestMethod]
    public void Add_HandlesPiecesLargerThanInitialBuffer()
    {
        var scanner = new StopSequenceScanner(["END"]);
        Assert.AreEqual(string.Empty, scanner.Add("E").Emit);

        var large = new string('a', 512) + "ENDtrailing";
        var scan = scanner.Add(large);
        Assert.IsTrue(scan.Stopped);
        Assert.AreEqual("E" + new string('a', 512), scan.Emit);
    }
}

/// <summary>
/// The worker startup handshake: the process is handed to a channel only on a ready frame, and every
/// other path runs the discard exactly once.
/// </summary>
[TestClass]
public sealed class OnnxGenAiHandshakeTests
{
    [TestMethod]
    public async Task CompleteAsync_OnReady_TransfersOwnershipAndDoesNotDiscard()
    {
        var discarded = 0;
        var built = 0;

        var handshake = await OnnxGenAiHandshake.CompleteAsync(
            "win-x64-cpu",
            _ => new ValueTask<OnnxGenAiResponseFrame?>(new OnnxGenAiResponseFrame
            {
                ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                Type = OnnxGenAiFrames.Ready,
                DeviceMemory = new Dictionary<string, ulong> { ["CUDA0"] = 4096 },
                DeviceMemoryKnown = true,
            }),
            () =>
            {
                built++;
                return new NoopChannel();
            },
            () => new ValueTask<string?>((string?)null),
            () =>
            {
                discarded++;
                return ValueTask.CompletedTask;
            },
            CancellationToken.None).ConfigureAwait(false);

        Assert.IsTrue(handshake.Ready);
        Assert.IsNotNull(handshake.Channel);
        Assert.AreEqual(1, built);
        Assert.AreEqual(0, discarded, "a ready worker's handles must not be discarded.");
        Assert.IsTrue(handshake.DeviceMemoryKnown);
    }

    [TestMethod]
    public async Task CompleteAsync_RejectsIncompatibleStandaloneWorkerBeforeInference()
    {
        foreach (var version in new int?[] { null, 1, 99 })
        {
            var discarded = 0;
            var built = 0;

            var handshake = await OnnxGenAiHandshake.CompleteAsync(
                "win-x64-cpu",
                _ => new ValueTask<OnnxGenAiResponseFrame?>(new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = version,
                    Type = OnnxGenAiFrames.Ready,
                }),
                () =>
                {
                    built++;
                    return new NoopChannel();
                },
                () => new ValueTask<string?>((string?)null),
                () =>
                {
                    discarded++;
                    return ValueTask.CompletedTask;
                },
                CancellationToken.None).ConfigureAwait(false);

            Assert.IsFalse(handshake.Ready);
            Assert.IsNull(handshake.Channel);
            Assert.AreEqual(0, built);
            Assert.AreEqual(1, discarded, "an incompatible worker must be discarded immediately.");
            StringAssert.Contains(handshake.Failure!.Message, "protocol", StringComparison.OrdinalIgnoreCase);
        }
    }

    [TestMethod]
    public async Task CompleteAsync_OnProtocolException_DiscardsAndReportsMalformedFrame()
    {
        var discarded = 0;

        var handshake = await OnnxGenAiHandshake.CompleteAsync(
            "win-x64-cpu",
            _ => ValueTask.FromException<OnnxGenAiResponseFrame?>(new OnnxGenAiProtocolException("frame too large")),
            () => new NoopChannel(),
            () => new ValueTask<string?>((string?)null),
            () =>
            {
                discarded++;
                return ValueTask.CompletedTask;
            },
            CancellationToken.None).ConfigureAwait(false);

        Assert.IsFalse(handshake.Ready);
        Assert.AreEqual(1, discarded);
        StringAssert.Contains(handshake.Failure!.Detail!, "frame too large", StringComparison.Ordinal);
    }

    /// <summary>The real process pipe framing settings.</summary>
    [TestClass]
    public sealed class OnnxGenAiProcessEncodingTests
    {
        [TestMethod]
        public void ProtocolEncoding_WritesNoByteOrderMark()
        {
            // ProcessStartInfo writes the encoding preamble before the first stdin payload. Encoding.UTF8
            // therefore put a BOM in front of the first JSON command, which the real worker rejected as
            // an invalid start byte while every in-memory protocol test stayed green.
            Assert.AreEqual(0, OnnxGenAiProcessLauncher.ProtocolEncoding.GetPreamble().Length);
        }
    }

    [TestMethod]
    public async Task CompleteAsync_WhenCancellationPropagates_DiscardsAndRethrows()
    {
        var discarded = 0;

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await OnnxGenAiHandshake.CompleteAsync(
                "win-x64-cuda12",
                _ => throw new OperationCanceledException(),
                () => new NoopChannel(),
                () => new ValueTask<string?>((string?)null),
                () =>
                {
                    discarded++;
                    return ValueTask.CompletedTask;
                },
                CancellationToken.None)).ConfigureAwait(false);

        Assert.AreEqual(1, discarded, "a cancelled handshake must kill and dispose the worker exactly once.");
    }

    [TestMethod]
    public async Task CompleteAsync_OnAFailureFrame_DiscardsAndReportsTheReason()
    {
        var discarded = 0;

        var handshake = await OnnxGenAiHandshake.CompleteAsync(
            "win-x64-cuda13",
            _ => new ValueTask<OnnxGenAiResponseFrame?>(new OnnxGenAiResponseFrame
            {
                Type = OnnxGenAiFrames.StartupFailed,
                Error = new OnnxGenAiErrorDto { Kind = "ModelLoadFailed", Message = "no cublas", Detail = "cublas64_13.dll" },
            }),
            () => new NoopChannel(),
            () => new ValueTask<string?>((string?)null),
            () =>
            {
                discarded++;
                return ValueTask.CompletedTask;
            },
            CancellationToken.None).ConfigureAwait(false);

        Assert.IsFalse(handshake.Ready);
        Assert.IsNull(handshake.Channel);
        Assert.AreEqual(1, discarded);
        Assert.AreEqual("no cublas", handshake.Failure!.Message);
        Assert.AreEqual("cublas64_13.dll", handshake.Failure.Detail);
    }

    [TestMethod]
    public async Task CompleteAsync_OnAnEarlyExit_UsesTheStderrSnapshotAndDiscards()
    {
        var discarded = 0;

        var handshake = await OnnxGenAiHandshake.CompleteAsync(
            "win-x64-cpu",
            _ => new ValueTask<OnnxGenAiResponseFrame?>((OnnxGenAiResponseFrame?)null),
            () => new NoopChannel(),
            () => new ValueTask<string?>("worker said: native library missing"),
            () =>
            {
                discarded++;
                return ValueTask.CompletedTask;
            },
            CancellationToken.None).ConfigureAwait(false);

        Assert.IsFalse(handshake.Ready);
        Assert.AreEqual(1, discarded);
        StringAssert.Contains(handshake.Failure!.Message, "did not become ready", StringComparison.Ordinal);
        Assert.AreEqual("worker said: native library missing", handshake.Failure.Detail);
    }

    private sealed class NoopChannel : IOnnxGenAiWorkerChannel
    {
        public bool HasExited => false;

        public ulong ResidentBytes => 0;

        public ValueTask SendAsync(string line, CancellationToken cancellationToken) => ValueTask.CompletedTask;

        public ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken) => ValueTask.FromResult<string?>(null);

        public Task TerminateAndWaitAsync() => Task.CompletedTask;

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}

/// <summary>
/// Worker child argument parsing, pre-generator cancellation, correlation isolation, and token
/// coalescing, all asserted headlessly without loading native ONNX libraries.
/// </summary>
[TestClass]
public sealed class OnnxGenAiWorkerSessionTests
{
    [TestMethod]
    public void WorkerArguments_RejectsNonNumericAndOverflowingNumericFlagsAsArgumentException()
    {
        string[][] invalid =
        [
            ["--onnx-genai-worker", "--model", "m", "--device", "abc"],
            ["--onnx-genai-worker", "--model", "m", "--device", "99999999999999999999"],
            ["--onnx-genai-worker", "--model", "m", "--device", "-1"],
            ["--onnx-genai-worker", "--model", "m", "--ctx", "nope"],
            ["--onnx-genai-worker", "--model", "m", "--ctx", "99999999999999999999"],
            ["--onnx-genai-worker", "--model", "m", "--ctx", "0"],
            ["--onnx-genai-worker", "--model", "m", "--ctx", "-10"],
        ];

        foreach (var args in invalid)
        {
            Assert.ThrowsExactly<ArgumentException>(() => OnnxGenAiWorkerArguments.Parse(args));
        }
    }

    [TestMethod]
    public void TokenCoalescer_FlushesFirstTokenImmediatelyCoalescesBurstsAndFlushesBeforeTerminal()
    {
        var clock = new SteppingTimeProvider();
        var emitted = new List<string>();
        var coalescer = new OnnxGenAiTokenCoalescer(
            clock,
            TimeSpan.FromMilliseconds(16),
            OnnxGenAiTokenCoalescer.DefaultMaxBufferedChars,
            emitted.Add);

        // First token flushes immediately for minimal TTFT.
        coalescer.Add("First");
        CollectionAssert.AreEqual(new[] { "First" }, emitted);

        // Burst within 16 ms coalesces in the buffer.
        clock.Advance(TimeSpan.FromMilliseconds(4));
        coalescer.Add(" A");
        clock.Advance(TimeSpan.FromMilliseconds(4));
        coalescer.Add(" B");
        Assert.AreEqual(1, emitted.Count);

        // Reaching the 16 ms window flushes the coalesced burst as one delta.
        clock.Advance(TimeSpan.FromMilliseconds(8));
        coalescer.Add(" C");
        CollectionAssert.AreEqual(new[] { "First", " A B C" }, emitted);

        // Trailing token buffered inside window flushes explicitly before usage/stop/cancel/terminal.
        clock.Advance(TimeSpan.FromMilliseconds(2));
        coalescer.Add(" tail");
        Assert.AreEqual(2, emitted.Count);
        coalescer.Flush();
        CollectionAssert.AreEqual(new[] { "First", " A B C", " tail" }, emitted);
    }

    [TestMethod]
    public async Task WorkerSession_HandlesPreGeneratorCancellationWithoutConstructingGenerator()
    {
        var prepareEntered = new ManualResetEventSlim(false);
        var releasePrepare = new ManualResetEventSlim(false);
        var generatorConstructed = 0;

        var engine = new ScriptedEngine(
            onPrepare: _ =>
            {
                prepareEntered.Set();
                releasePrepare.Wait();
                return new ScriptedPreparedPrompt(
                    promptTokens: 5,
                    onCreateGenerator: () =>
                    {
                        Interlocked.Increment(ref generatorConstructed);
                        return new ScriptedGenerator(["should-not-run"]);
                    });
            });

        using var input = new BlockingLineQueueReader();
        using var output = new NotifyingResponseWriter();
        var session = new OnnxGenAiWorkerSession(
            engine,
            input,
            output,
            new SteppingTimeProvider(),
            TimeSpan.FromMilliseconds(16),
            OnnxGenAiFrames.MaxFrameLength);

        var serveTask = Task.Run(session.Serve);

        input.Enqueue(InferJson("req-pre-cancel", "hello"));
        Assert.IsTrue(prepareEntered.Wait(TimeSpan.FromSeconds(5)));

        // Cancel arrives while Prepare/Encode is still running, BEFORE CreateGenerator is called.
        // Wait until the reader thread finishes processing Cancel and returns to Read for the next
        // command so releasePrepare deterministically observes the pre-generator cancel.
        var cancelProcessed = input.ArmNextWaitSignal();
        input.Enqueue(CancelJson("req-pre-cancel"));
        Assert.IsTrue(cancelProcessed.Wait(TimeSpan.FromSeconds(5)));

        releasePrepare.Set();
        await output.WaitForTerminalAsync("req-pre-cancel", TimeSpan.FromSeconds(5)).ConfigureAwait(false);
        input.Enqueue(ShutdownJson());

        Assert.AreEqual(0, await serveTask.ConfigureAwait(false));
        Assert.AreEqual(0, Volatile.Read(ref generatorConstructed), "pre-generator cancel must skip generator creation.");

        var frames = output.SnapshotFrames();
        var completed = frames.Single(f => f.Type == OnnxGenAiFrames.Completed);
        Assert.AreEqual("req-pre-cancel", completed.RequestId);
        Assert.AreEqual(nameof(InferenceFinishReason.Cancelled), completed.FinishReason);
    }

    [TestMethod]
    public async Task WorkerSession_StaleCancelForRequestADoesNotKillRequestB()
    {
        var reqBFirstToken = new ManualResetEventSlim(false);
        var releaseReqB = new ManualResetEventSlim(false);
        var call = 0;

        var engine = new ScriptedEngine(
            onPrepare: _ =>
            {
                var current = Interlocked.Increment(ref call);
                return new ScriptedPreparedPrompt(
                    promptTokens: 4,
                    onCreateGenerator: () => current == 1
                        ? new ScriptedGenerator(["A1"])
                        : new ScriptedGenerator(
                            ["B1", "B2"],
                            onBeforeNext: index =>
                            {
                                if (index == 1)
                                {
                                    reqBFirstToken.Set();
                                    releaseReqB.Wait();
                                }
                            }));
            });

        using var input = new BlockingLineQueueReader();
        using var output = new NotifyingResponseWriter();
        var session = new OnnxGenAiWorkerSession(
            engine,
            input,
            output,
            new SteppingTimeProvider(),
            TimeSpan.Zero,
            OnnxGenAiFrames.MaxFrameLength);

        var serveTask = Task.Run(session.Serve);

        input.Enqueue(InferJson("req-A", "first"));
        input.Enqueue(InferJson("req-B", "second"));

        Assert.IsTrue(reqBFirstToken.Wait(TimeSpan.FromSeconds(5)));

        // Stale cancel targeting req-A arrives while req-B is actively generating; wait until the
        // reader thread has consumed and processed it before releasing req-B's next token.
        var cancelProcessed = input.ArmNextWaitSignal();
        input.Enqueue(CancelJson("req-A"));
        Assert.IsTrue(cancelProcessed.Wait(TimeSpan.FromSeconds(5)));

        releaseReqB.Set();
        await output.WaitForTerminalAsync("req-B", TimeSpan.FromSeconds(5)).ConfigureAwait(false);
        input.Enqueue(ShutdownJson());

        Assert.AreEqual(0, await serveTask.ConfigureAwait(false));

        var frames = output.SnapshotFrames();
        var reqBCompleted = frames.Single(f => f.Type == OnnxGenAiFrames.Completed && f.RequestId == "req-B");
        Assert.AreEqual(nameof(InferenceFinishReason.Stop), reqBCompleted.FinishReason);
        var reqBText = string.Concat(frames.Where(f => f.Type == OnnxGenAiFrames.TextDelta && f.RequestId == "req-B").Select(f => f.Text));
        Assert.AreEqual("B1B2", reqBText);
    }

    [TestMethod]
    public async Task WorkerSession_PreservesRequestIdWhenRejectingInvalidCommandAndKeepsServing()
    {
        var engine = new ScriptedEngine(
            onPrepare: _ => new ScriptedPreparedPrompt(
                promptTokens: 3,
                onCreateGenerator: () => new ScriptedGenerator(["healthy"])));

        using var input = new BlockingLineQueueReader();
        using var output = new NotifyingResponseWriter();
        var session = new OnnxGenAiWorkerSession(
            engine,
            input,
            output,
            new SteppingTimeProvider(),
            TimeSpan.Zero,
            OnnxGenAiFrames.MaxFrameLength);

        var serveTask = Task.Run(session.Serve);

        // Send a raw invalid command (max_tokens: 0) with a valid request_id, followed by a valid request.
        input.Enqueue("""{"protocol_version":2,"type":"infer","request_id":"req-bad-max","messages":[{"role":"user","content":"hi"}],"sampling":{"max_tokens":0}}""");
        await output.WaitForTerminalAsync("req-bad-max", TimeSpan.FromSeconds(5)).ConfigureAwait(false);

        input.Enqueue(InferJson("req-good", "hello"));
        await output.WaitForTerminalAsync("req-good", TimeSpan.FromSeconds(5)).ConfigureAwait(false);

        input.Enqueue(ShutdownJson());
        Assert.AreEqual(0, await serveTask.ConfigureAwait(false));

        var frames = output.SnapshotFrames();
        var failed = frames.Single(f => f.Type == OnnxGenAiFrames.Failed && f.RequestId == "req-bad-max");
        Assert.AreEqual(nameof(InferenceErrorKind.InvalidRequest), failed.Error!.Kind);

        var completed = frames.Single(f => f.Type == OnnxGenAiFrames.Completed && f.RequestId == "req-good");
        Assert.AreEqual(nameof(InferenceFinishReason.Stop), completed.FinishReason);
        var text = string.Concat(frames.Where(f => f.Type == OnnxGenAiFrames.TextDelta && f.RequestId == "req-good").Select(f => f.Text));
        Assert.AreEqual("healthy", text);
    }

    private static string InferJson(string requestId, string content) =>
        OnnxGenAiProtocol.WriteCommand(new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Infer,
            RequestId = requestId,
            Messages = [new OnnxGenAiChatMessageDto("user", content)],
        });

    private static string CancelJson(string requestId) =>
        OnnxGenAiProtocol.WriteCommand(new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Cancel,
            RequestId = requestId,
        });

    private static string ShutdownJson() =>
        OnnxGenAiProtocol.WriteCommand(new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Shutdown,
        });

    private sealed class SteppingTimeProvider : TimeProvider
    {
        private long _ticks = TimeSpan.TicksPerSecond;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Interlocked.Read(ref _ticks);

        public void Advance(TimeSpan delta) => Interlocked.Add(ref _ticks, delta.Ticks);
    }

    private sealed class ScriptedEngine(Func<IReadOnlyList<OnnxGenAiChatMessageDto>, IOnnxGenAiPreparedPrompt> onPrepare)
        : IOnnxGenAiSessionEngine
    {
        public IOnnxGenAiPreparedPrompt Prepare(
            IReadOnlyList<OnnxGenAiChatMessageDto> messages,
            OnnxGenAiSamplingDto? sampling) => onPrepare(messages);
    }

    private sealed class ScriptedPreparedPrompt(int promptTokens, Func<IOnnxGenAiActiveGenerator> onCreateGenerator)
        : IOnnxGenAiPreparedPrompt
    {
        public int PromptTokens { get; } = promptTokens;

        public IOnnxGenAiActiveGenerator CreateGenerator() => onCreateGenerator();

        public void Dispose()
        {
        }
    }

    private sealed class ScriptedGenerator(string[] pieces, Action<int>? onBeforeNext = null)
        : IOnnxGenAiActiveGenerator
    {
        private int _index;
        private volatile bool _terminated;

        public bool IsDone => _terminated || _index >= pieces.Length;

        public void AppendPrompt()
        {
        }

        public string? NextPiece()
        {
            onBeforeNext?.Invoke(_index);
            return _terminated || _index >= pieces.Length ? null : pieces[_index++];
        }

        public void TerminateSession() => _terminated = true;

        public void Dispose()
        {
        }
    }

    private sealed class BlockingLineQueueReader : TextReader
    {
        private readonly System.Collections.Concurrent.BlockingCollection<string> _lines = [];
        private readonly Lock _signalLock = new();
        private ManualResetEventSlim? _nextWaitSignal;
        private bool _hasReadSinceArmed;
        private string? _current;
        private int _pos;

        public ManualResetEventSlim ArmNextWaitSignal()
        {
            lock (_signalLock)
            {
                _nextWaitSignal = new ManualResetEventSlim(false);
                _hasReadSinceArmed = false;
                return _nextWaitSignal;
            }
        }

        public void Enqueue(string line) => _lines.Add(line + "\n");

        public override int Read(char[] buffer, int index, int count)
        {
            while (_current is null || _pos >= _current.Length)
            {
                if (_lines.Count == 0)
                {
                    lock (_signalLock)
                    {
                        if (_hasReadSinceArmed)
                        {
                            _nextWaitSignal?.Set();
                        }
                    }
                }

                if (!_lines.TryTake(out _current, Timeout.Infinite))
                {
                    return 0;
                }

                lock (_signalLock)
                {
                    _hasReadSinceArmed = true;
                }

                _pos = 0;
            }

            var toCopy = Math.Min(count, _current.Length - _pos);
            _current.CopyTo(_pos, buffer, index, toCopy);
            _pos += toCopy;
            return toCopy;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _lines.CompleteAdding();
                _lines.Dispose();
                lock (_signalLock)
                {
                    _nextWaitSignal?.Dispose();
                    _nextWaitSignal = null;
                }
            }

            base.Dispose(disposing);
        }
    }

    private sealed class NotifyingResponseWriter : TextWriter
    {
        private readonly Lock _lock = new();
        private readonly StringBuilder _line = new();
        private readonly List<OnnxGenAiResponseFrame> _frames = [];
        private readonly List<(Func<OnnxGenAiResponseFrame, bool> Predicate, TaskCompletionSource<OnnxGenAiResponseFrame> Tcs)> _waiters = [];

        public override Encoding Encoding => Encoding.UTF8;

        public IReadOnlyList<OnnxGenAiResponseFrame> SnapshotFrames()
        {
            lock (_lock)
            {
                return [.. _frames];
            }
        }

        public Task<OnnxGenAiResponseFrame> WaitForTerminalAsync(string requestId, TimeSpan timeout) =>
            WaitForFrameAsync(
                f => string.Equals(f.RequestId, requestId, StringComparison.Ordinal)
                    && (string.Equals(f.Type, OnnxGenAiFrames.Completed, StringComparison.Ordinal)
                        || string.Equals(f.Type, OnnxGenAiFrames.Failed, StringComparison.Ordinal)),
                timeout);

        public override void Write(char value)
        {
            lock (_lock)
            {
                AppendCharLocked(value);
            }
        }

        public override void Write(string? value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return;
            }

            lock (_lock)
            {
                if (!value.AsSpan().ContainsAny('\r', '\n'))
                {
                    _line.Append(value);
                    return;
                }

                foreach (var ch in value)
                {
                    AppendCharLocked(ch);
                }
            }
        }

        public override void Write(char[] buffer, int index, int count)
        {
            ArgumentNullException.ThrowIfNull(buffer);
            lock (_lock)
            {
                for (var i = index; i < index + count; i++)
                {
                    AppendCharLocked(buffer[i]);
                }
            }
        }

        private Task<OnnxGenAiResponseFrame> WaitForFrameAsync(
            Func<OnnxGenAiResponseFrame, bool> predicate,
            TimeSpan timeout)
        {
            TaskCompletionSource<OnnxGenAiResponseFrame> tcs;
            lock (_lock)
            {
                foreach (var existing in _frames)
                {
                    if (predicate(existing))
                    {
                        return Task.FromResult(existing);
                    }
                }

                tcs = new TaskCompletionSource<OnnxGenAiResponseFrame>(TaskCreationOptions.RunContinuationsAsynchronously);
                _waiters.Add((predicate, tcs));
            }

            return tcs.Task.WaitAsync(timeout);
        }

        private void AppendCharLocked(char ch)
        {
            if (ch == '\r')
            {
                return;
            }

            if (ch != '\n')
            {
                _line.Append(ch);
                return;
            }

            if (_line.Length == 0)
            {
                return;
            }

            var frame = OnnxGenAiProtocol.ReadResponse(_line.ToString());
            _line.Clear();
            _frames.Add(frame);

            for (var i = _waiters.Count - 1; i >= 0; i--)
            {
                if (_waiters[i].Predicate(frame))
                {
                    _waiters[i].Tcs.TrySetResult(frame);
                    _waiters.RemoveAt(i);
                }
            }
        }
    }
}
