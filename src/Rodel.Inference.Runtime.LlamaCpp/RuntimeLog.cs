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

    [LoggerMessage(
        EventId = 1103,
        Level = LogLevel.Information,
        Message = "Worker {ProcessId} exited with code {ExitCode}.")]
    public static partial void WorkerExited(ILogger logger, int processId, int exitCode);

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
        EventId = 1105,
        Level = LogLevel.Information,
        Message = "Device probe reported {DeviceCount} device(s) from payload {Payload}.")]
    public static partial void DevicesProbed(ILogger logger, int deviceCount, string payload);

    [LoggerMessage(
        EventId = 1106,
        Level = LogLevel.Warning,
        Message = "Payload {Payload} enumerated no devices although {Accelerator} was detected; "
            + "trying the next candidate.")]
    public static partial void PayloadSawNoDevices(ILogger logger, string payload, string accelerator);
}
