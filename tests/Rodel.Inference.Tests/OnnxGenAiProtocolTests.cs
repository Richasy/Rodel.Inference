// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// The line-delimited JSON protocol an ONNX Runtime GenAI worker speaks over stdio.
/// </summary>
[TestClass]
public sealed class OnnxGenAiProtocolTests
{
    [TestMethod]
    public void Command_RoundTripsAnInferFrame()
    {
        var frame = new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Infer,
            RequestId = "req-1",
            Messages =
            [
                new OnnxGenAiChatMessageDto("system", "be brief"),
                new OnnxGenAiChatMessageDto("user", "hello"),
            ],
            Sampling = new OnnxGenAiSamplingDto { Temperature = 0.7f, MaxTokens = 32, Stop = ["\n\n"] },
        };

        var read = OnnxGenAiProtocol.ReadCommand(OnnxGenAiProtocol.WriteCommand(frame));

        Assert.AreEqual(OnnxGenAiFrames.ProtocolVersion, read.ProtocolVersion);
        Assert.AreEqual(OnnxGenAiFrames.Infer, read.Type);
        Assert.AreEqual("req-1", read.RequestId);
        Assert.AreEqual(2, read.Messages!.Count);
        Assert.AreEqual("user", read.Messages[1].Role);
        Assert.AreEqual("hello", read.Messages[1].Content);
        Assert.AreEqual(32, read.Sampling!.MaxTokens);
        CollectionAssert.AreEqual(new[] { "\n\n" }, read.Sampling.Stop!.ToArray());
    }

    [TestMethod]
    public void Response_RoundTripsEachTerminalFrame()
    {
        var completed = OnnxGenAiProtocol.ReadResponse(OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Completed,
            RequestId = "req-2",
            FinishReason = "Stop",
            Usage = new OnnxGenAiUsageDto { PromptTokens = 5, CompletionTokens = 7, CompletionMilliseconds = 12.5 },
        }));

        Assert.AreEqual(OnnxGenAiFrames.ProtocolVersion, completed.ProtocolVersion);
        Assert.AreEqual(OnnxGenAiFrames.Completed, completed.Type);
        Assert.AreEqual("req-2", completed.RequestId);
        Assert.AreEqual("Stop", completed.FinishReason);
        Assert.AreEqual(7, completed.Usage!.CompletionTokens);
        Assert.AreEqual(12.5, completed.Usage.CompletionMilliseconds);

        var ready = OnnxGenAiProtocol.ReadResponse(OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Ready,
            DeviceMemory = new Dictionary<string, ulong> { ["CUDA0"] = 4096 },
            DeviceMemoryKnown = true,
        }));

        Assert.AreEqual(OnnxGenAiFrames.ProtocolVersion, ready.ProtocolVersion);
        Assert.AreEqual(4096UL, ready.DeviceMemory!["CUDA0"]);
        Assert.IsTrue(ready.DeviceMemoryKnown!.Value);
    }

    [TestMethod]
    public void Response_KeepsNonAsciiReadable()
    {
        var json = OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.TextDelta,
            RequestId = "req-3",
            Text = "你好",
        });

        // The relaxed encoder keeps a Chinese token stream from tripling in size one short token at
        // a time.
        StringAssert.Contains(json, "你好", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Read_RejectsMalformedInputExplicitly()
    {
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.ReadCommand("{ not json"));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.ReadCommand("   "));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.ReadResponse("{}"));
    }

    [TestMethod]
    public void Read_StrictlyValidatesRequiredFieldsAndFinishReasons()
    {
        // Missing text on text_delta must never default to empty string.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"text_delta","request_id":"r1"}"""));

        // Missing, unknown, or numeric finish_reason must never default to Stop.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"completed","request_id":"r1"}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"completed","request_id":"r1","finish_reason":"Mystery"}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"completed","request_id":"r1","finish_reason":"0"}"""));

        // Missing usage payload or negative token count.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"usage","request_id":"r1"}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"usage","request_id":"r1","usage":{"prompt_tokens":-1,"completion_tokens":1}}"""));

        // Missing error or unknown/numeric error kind.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"failed","request_id":"r1"}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"failed","request_id":"r1","error":{"kind":"99","message":"boom"}}"""));

        // Unknown frame type.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadResponse("""{"protocol_version":2,"type":"unknown"}"""));

        // Command frames missing required request_id or messages.
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadCommand("""{"protocol_version":2,"type":"infer","messages":[{"role":"user","content":"hi"}]}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadCommand("""{"protocol_version":2,"type":"infer","request_id":"r1","messages":[]}"""));
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(
            () => OnnxGenAiProtocol.ReadCommand("""{"protocol_version":2,"type":"cancel"}"""));
    }

    [TestMethod]
    public void Read_RejectsAnOversizedFrame()
    {
        var huge = "\"" + new string('a', OnnxGenAiFrames.MaxFrameLength) + "\"";
        Assert.IsTrue(huge.Length > OnnxGenAiFrames.MaxFrameLength);
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.ReadResponse(huge));
    }

    [TestMethod]
    public void Write_EnforcesMaxCharsBeforeMaterializingOversizedString()
    {
        var oversized = new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.TextDelta,
            RequestId = "r1",
            Text = new string('你', 80),
        };

        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.WriteResponse(oversized, maxChars: 64));

        var small = OnnxGenAiProtocol.WriteResponse(oversized, maxChars: 256);
        Assert.IsTrue(small.Length <= 256);
        StringAssert.Contains(small, "你好".Substring(0, 1), StringComparison.Ordinal);
    }

    [TestMethod]
    public async Task BoundedLineReader_RejectsOversizedLinesDuringReadAndPreservesMultiLineBuffers()
    {
        using var multi = new StringReader("first\r\nsecond\nthird");
        var reader = new BoundedLineReader(multi, maxChars: 16);

        Assert.AreEqual("first", await reader.ReadLineAsync().ConfigureAwait(false));
        Assert.AreEqual("second", await reader.ReadLineAsync().ConfigureAwait(false));
        Assert.AreEqual("third", await reader.ReadLineAsync().ConfigureAwait(false));
        Assert.IsNull(await reader.ReadLineAsync().ConfigureAwait(false));

        // Unbounded newline-less stream fails immediately after reading past the limit rather than
        // buffering the entire stream into a giant string.
        using var endless = new EndlessCharReader('x');
        var bounded = new BoundedLineReader(endless, maxChars: 64);

        await Assert.ThrowsExactlyAsync<OnnxGenAiProtocolException>(
            async () => await bounded.ReadLineAsync().ConfigureAwait(false)).ConfigureAwait(false);
        Assert.IsTrue(endless.TotalCharsRead <= 8192, "reader must stop immediately after exceeding maxChars.");
    }

    [TestMethod]
    public void DescribeProtocolMismatch_ReportsUnversionedAndIncompatibleVersions()
    {
        Assert.IsNull(OnnxGenAiProtocol.DescribeProtocolMismatch(OnnxGenAiFrames.ProtocolVersion));
        StringAssert.Contains(
            OnnxGenAiProtocol.DescribeProtocolMismatch(null)!,
            "unversioned",
            StringComparison.OrdinalIgnoreCase);
        StringAssert.Contains(
            OnnxGenAiProtocol.DescribeProtocolMismatch(99)!,
            "99",
            StringComparison.Ordinal);
    }

    [TestMethod]
    public void WriteCommand_ValidatesSemanticallyBeforeSerializing()
    {
        var invalidMaxTokens = new OnnxGenAiCommandFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Infer,
            RequestId = "req-1",
            Messages = [new OnnxGenAiChatMessageDto("user", "hi")],
            Sampling = new OnnxGenAiSamplingDto { MaxTokens = 0 },
        };

        var ex = Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.WriteCommand(invalidMaxTokens));
        StringAssert.Contains(ex.Message, "max_tokens");

        var nanTemperature = invalidMaxTokens with
        {
            Sampling = new OnnxGenAiSamplingDto { Temperature = float.NaN },
        };
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.WriteCommand(nanTemperature));
    }

    [TestMethod]
    public void TryReadCommand_PreservesRequestIdOnSemanticAndTypeFailures()
    {
        const string zeroMaxTokens =
            """{"protocol_version":2,"type":"infer","request_id":"req-zero","messages":[{"role":"user","content":"hi"}],"sampling":{"max_tokens":0}}""";
        Assert.IsFalse(OnnxGenAiProtocol.TryReadCommand(zeroMaxTokens, out var frame, out var requestId, out var error));
        Assert.IsNull(frame);
        Assert.AreEqual("req-zero", requestId);
        StringAssert.Contains(error!, "max_tokens");

        const string wrongType =
            """{"protocol_version":2,"type":"infer","request_id":"req-type","messages":[{"role":"user","content":"hi"}],"sampling":{"max_tokens":"bad"}}""";
        Assert.IsFalse(OnnxGenAiProtocol.TryReadCommand(wrongType, out _, out var typeRequestId, out _));
        Assert.AreEqual("req-type", typeRequestId);
    }

    private sealed class EndlessCharReader(char fill) : TextReader
    {
        public long TotalCharsRead { get; private set; }

        public override int Read(char[] buffer, int index, int count)
        {
            Array.Fill(buffer, fill, index, count);
            TotalCharsRead += count;
            return count;
        }

        public override ValueTask<int> ReadAsync(Memory<char> buffer, CancellationToken cancellationToken = default)
        {
            buffer.Span.Fill(fill);
            TotalCharsRead += buffer.Length;
            return ValueTask.FromResult(buffer.Length);
        }
    }
}
