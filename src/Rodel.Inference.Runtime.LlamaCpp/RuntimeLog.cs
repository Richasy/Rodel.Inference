// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// The backend's log events.
/// </summary>
/// <remarks>
/// <para>
/// Source-generated rather than written with <c>logger.LogInformation(...)</c>. The analyzer set
/// enforces CA1848 as an error, and the generated delegates are what keep logging free of boxing
/// and of reflection under NativeAOT.
/// </para>
/// <para>
/// What is logged is chosen by one question: what would a support ticket need that the console has
/// already scrolled past? A worker's identity, the payload it ran, what it cost, and how it ended.
/// Never the prompt or the completion — a debugging switch that persists conversation content to
/// disk is a liability, not a diagnostic.
/// </para>
/// </remarks>
internal static partial class RuntimeLog
{
    [LoggerMessage(
        EventId = 1100,
        Level = LogLevel.Information,
        Message = "Launching worker for {Model} with payload {Payload} on port {Port}.")]
    public static partial void WorkerLaunching(ILogger logger, string model, string payload, int port);

    [LoggerMessage(
        EventId = 1101,
        Level = LogLevel.Information,
        Message = "Worker {ProcessId} ready for {Model} in {ElapsedMs} ms.")]
    public static partial void WorkerReady(ILogger logger, int processId, string model, long elapsedMs);

    [LoggerMessage(
        EventId = 1102,
        Level = LogLevel.Error,
        Message = "Worker for {Model} did not become ready and was terminated.")]
    public static partial void WorkerLaunchFailed(ILogger logger, string model, Exception failure);

    /// <summary>
    /// Reported when a worker could not be enrolled in the job that reaps it.
    /// </summary>
    /// <remarks>
    /// A warning rather than a failure: the worker runs, and the ordinary teardown path still kills
    /// its process tree. What is lost is the guarantee that covers an abnormal death of the control
    /// plane, and losing it silently is what this event exists to prevent.
    /// </remarks>
    [LoggerMessage(
        EventId = 1104,
        Level = LogLevel.Warning,
        Message = "Worker {ProcessId} is not held by a job object and will survive an abnormal exit "
            + "of this process: {Reason}")]
    public static partial void WorkerNotSupervised(ILogger logger, int processId, string reason);

    [LoggerMessage(
        EventId = 1106,
        Level = LogLevel.Warning,
        Message = "Payload {Payload} enumerated no devices although {Accelerator} was detected; "
            + "trying the next candidate.")]
    public static partial void PayloadSawNoDevices(ILogger logger, string payload, string accelerator);

    /// <summary>
    /// Reported when an already-installed backend is used because the requested build could not be
    /// obtained.
    /// </summary>
    /// <remarks>
    /// A warning, not a failure. Upstream tags a release before its binaries finish uploading, so
    /// "the newest build" is periodically a release with no assets at all — and treating that as
    /// fatal made a machine with two working payloads on disk unable to run anything.
    /// </remarks>
    [LoggerMessage(
        EventId = 1107,
        Level = LogLevel.Warning,
        Message = "Using the installed backend {Installed} because {Requested} could not be "
            + "obtained: {Reason}")]
    public static partial void PayloadFallback(
        ILogger logger,
        string installed,
        string requested,
        string reason);

    /// <summary>
    /// Reported when a worker is about to run on the CPU although an accelerator was detected.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A warning, because inference still happens — it is simply an order of magnitude slower than
    /// the machine can manage, which is the failure users cannot diagnose for themselves. ollama
    /// <see href="https://github.com/ollama/ollama/issues/14258">#14258</see> documents three
    /// separate code paths where it says nothing at all, and
    /// <see href="https://github.com/ollama/ollama/issues/15918">#15918</see> is a whole model on
    /// the CPU at 766% and 101 degrees with the only evidence behind a debug flag.
    /// </para>
    /// <para>
    /// It fires here rather than at payload selection because selection legitimately picks a CPU
    /// payload for a CPU machine; what makes it worth reporting is the accelerator that was found
    /// and is about to go unused.
    /// </para>
    /// </remarks>
    [LoggerMessage(
        EventId = 1108,
        Level = LogLevel.Warning,
        Message = "Backend {Build} ({Payload}) has no accelerator support although {Accelerator} "
            + "was detected; this model will run in system memory.")]
    public static partial void BackendNotAccelerated(
        ILogger logger,
        string build,
        string payload,
        string accelerator);
}
