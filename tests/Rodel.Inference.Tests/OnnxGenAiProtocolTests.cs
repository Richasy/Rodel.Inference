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
            Type = OnnxGenAiFrames.Infer,
            Messages =
            [
                new OnnxGenAiChatMessageDto("system", "be brief"),
                new OnnxGenAiChatMessageDto("user", "hello"),
            ],
            Sampling = new OnnxGenAiSamplingDto { Temperature = 0.7f, MaxTokens = 32, Stop = ["\n\n"] },
        };

        var read = OnnxGenAiProtocol.ReadCommand(OnnxGenAiProtocol.WriteCommand(frame));

        Assert.AreEqual(OnnxGenAiFrames.Infer, read.Type);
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
            Type = OnnxGenAiFrames.Completed,
            FinishReason = "Stop",
            Usage = new OnnxGenAiUsageDto { PromptTokens = 5, CompletionTokens = 7, CompletionMilliseconds = 12.5 },
        }));

        Assert.AreEqual(OnnxGenAiFrames.Completed, completed.Type);
        Assert.AreEqual("Stop", completed.FinishReason);
        Assert.AreEqual(7, completed.Usage!.CompletionTokens);
        Assert.AreEqual(12.5, completed.Usage.CompletionMilliseconds);

        var ready = OnnxGenAiProtocol.ReadResponse(OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.Ready,
            DeviceMemory = new Dictionary<string, ulong> { ["CUDA0"] = 4096 },
            DeviceMemoryKnown = true,
        }));

        Assert.AreEqual(4096UL, ready.DeviceMemory!["CUDA0"]);
        Assert.IsTrue(ready.DeviceMemoryKnown!.Value);
    }

    [TestMethod]
    public void Response_KeepsNonAsciiReadable()
    {
        var json = OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.TextDelta,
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
    public void Read_RejectsAnOversizedFrame()
    {
        var huge = "\"" + new string('a', OnnxGenAiFrames.MaxFrameLength) + "\"";
        Assert.IsTrue(huge.Length > OnnxGenAiFrames.MaxFrameLength);
        Assert.ThrowsExactly<OnnxGenAiProtocolException>(() => OnnxGenAiProtocol.ReadResponse(huge));
    }
}
