// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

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

        public void KillTree()
        {
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
