// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The ONNX Runtime GenAI backend's log events.
/// </summary>
/// <remarks>
/// Source-generated, because CA1848 is enforced as an error and the generated delegates are the
/// allocation-free, reflection-free path under NativeAOT. What is logged is a worker's identity, the
/// payload it ran, and how it ended — never a prompt or a completion.
/// </remarks>
internal static partial class OnnxRuntimeLog
{
    [LoggerMessage(
        EventId = 1300,
        Level = LogLevel.Information,
        Message = "Launching ONNX Runtime GenAI worker for {Model} with payload {Payload}.")]
    public static partial void WorkerLaunching(ILogger logger, string model, string payload);

    [LoggerMessage(
        EventId = 1301,
        Level = LogLevel.Information,
        Message = "ONNX Runtime GenAI worker ready for {Model} on payload {Payload}.")]
    public static partial void WorkerReady(ILogger logger, string model, string payload);

    [LoggerMessage(
        EventId = 1302,
        Level = LogLevel.Warning,
        Message = "ONNX Runtime GenAI payload {Payload} could not serve {Model}: {Reason}")]
    public static partial void CandidateRejected(ILogger logger, string payload, string model, string reason);

    [LoggerMessage(
        EventId = 1303,
        Level = LogLevel.Error,
        Message = "ONNX Runtime GenAI worker for {Target} could not be started.")]
    public static partial void WorkerLaunchFailed(ILogger logger, string target, Exception failure);
}
