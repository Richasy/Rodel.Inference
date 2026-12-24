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
        EventId = 3104,
        Level = LogLevel.Error,
        Message = "audio.cpp worker {ProcessId} was terminated after request cancellation.")]
    internal static partial void WorkerCancelled(ILogger logger, int processId);

    [LoggerMessage(
        EventId = 3105,
        Level = LogLevel.Warning,
        Message = "Failed to delete temporary audio.cpp voice reference file ({ErrorType}, HResult=0x{HResult:X8}).")]
    internal static partial void ReferenceCleanupFailed(ILogger logger, string errorType, int hResult);

    [LoggerMessage(
        EventId = 3106,
        Level = LogLevel.Warning,
        Message = "Failed to delete temporary audio.cpp worker directory ({ErrorType}, HResult=0x{HResult:X8}).")]
    internal static partial void WorkingDirectoryCleanupFailed(ILogger logger, string errorType, int hResult);
}
