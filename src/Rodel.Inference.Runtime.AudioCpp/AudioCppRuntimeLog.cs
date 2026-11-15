// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

namespace Rodel.Inference.Runtime.AudioCpp;

internal static partial class AudioCppRuntimeLog
{
    [LoggerMessage(
        EventId = 3100,
        Level = LogLevel.Information,
        Message = "Launching audio.cpp worker for {Model} with {Variant}.")]
    internal static partial void WorkerLaunching(ILogger logger, string model, string variant);

    [LoggerMessage(
        EventId = 3101,
        Level = LogLevel.Information,
        Message = "audio.cpp worker ready for {Model} with {Variant}.")]
    internal static partial void WorkerReady(ILogger logger, string model, string variant);

    [LoggerMessage(
        EventId = 3102,
        Level = LogLevel.Warning,
        Message = "audio.cpp candidate {Variant} rejected for {Model}: {Reason}")]
    internal static partial void CandidateRejected(ILogger logger, string variant, string model, string reason);

    [LoggerMessage(
        EventId = 3103,
        Level = LogLevel.Warning,
        Message = "audio.cpp worker {ProcessId} could not join its process job: {Reason}")]
    internal static partial void JobAssignmentFailed(ILogger logger, int processId, string reason);

    [LoggerMessage(
        EventId = 3104,
        Level = LogLevel.Error,
        Message = "audio.cpp worker {ProcessId} was terminated after request cancellation.")]
    internal static partial void WorkerCancelled(ILogger logger, int processId);
}
