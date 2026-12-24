// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

namespace Rodel.Inference.Server;

/// <summary>
/// The control plane's log events.
/// </summary>
/// <remarks>
/// <para>
/// Source-generated, because the analyzer set enforces CA1848 as an error and because the generated
/// delegates are what keep logging allocation-free and reflection-free under NativeAOT.
/// </para>
/// <para>
/// The startup events exist to answer a support ticket without a second round trip: which build,
/// which host, which endpoint, which store, and what the backend could see. ollama's own tray
/// recovers the same facts by running a regular expression over its log file, which is a sign the
/// facts were worth emitting in the first place.
/// </para>
/// <para>
/// No request body, no prompt and no completion is ever logged. A debugging switch that persists
/// conversation content to disk is a liability rather than a diagnostic.
/// </para>
/// </remarks>
internal static partial class ServerLog
{
    [LoggerMessage(
        EventId = 1000,
        Level = LogLevel.Information,
        Message = "Rodel.Inference {Version} starting as {Host} on {Endpoint}.")]
    public static partial void Starting(ILogger logger, string version, string host, string endpoint);

    [LoggerMessage(
        EventId = 1001,
        Level = LogLevel.Information,
        Message = "Models {Models}; runtimes {Runtimes}; log {LogFile}.")]
    public static partial void Paths(ILogger logger, string models, string runtimes, string logFile);

    [LoggerMessage(
        EventId = 1002,
        Level = LogLevel.Information,
        Message = "Backend reports accelerators: {Accelerators}.")]
    public static partial void Accelerators(ILogger logger, string accelerators);

    [LoggerMessage(
        EventId = 1003,
        Level = LogLevel.Warning,
        Message = "Could not ask the backend what devices it can see; inference may fall back to "
            + "the CPU without saying so.")]
    public static partial void AcceleratorProbeFailed(ILogger logger, Exception failure);

    [LoggerMessage(
        EventId = 1004,
        Level = LogLevel.Information,
        Message = "Shutting down.")]
    public static partial void Stopping(ILogger logger);

    /// <summary>
    /// Reported when the log file itself could not be opened.
    /// </summary>
    /// <remarks>
    /// Written to the channels that did open. A diagnostic channel that fails silently is
    /// indistinguishable from one with nothing to report, which is the failure Foundry Local
    /// <see href="https://github.com/microsoft/Foundry-Local/issues/906">#906</see> records for a
    /// cache that reported healthy at every step.
    /// </remarks>
    [LoggerMessage(
        EventId = 1005,
        Level = LogLevel.Warning,
        Message = "Could not open the log file {Path}: {Reason}")]
    public static partial void LogFileUnavailable(ILogger logger, string path, string reason);

    [LoggerMessage(
        EventId = 1006,
        Level = LogLevel.Warning,
        Message = "Could not record this daemon's endpoint at {Path}; clients that look for it "
            + "will conclude nothing is running and host their own engine.")]
    public static partial void DiscoveryNoteUnavailable(ILogger logger, string path);

    [LoggerMessage(
        EventId = 1010,
        Level = LogLevel.Warning,
        Message = "{Route} for {Model} failed: {Kind} — {Reason}")]
    public static partial void RequestFailed(
        ILogger logger,
        string route,
        string model,
        InferenceErrorKind kind,
        string reason);

    /// <summary>
    /// Reported when a profile document exists and cannot be read.
    /// </summary>
    /// <remarks>
    /// Listing skips it, so without this the author sees a file in their editor that the daemon
    /// behaves as though is not there — and the only symptom is a name that resolves to nothing.
    /// </remarks>
    /// <param name="logger">The logger.</param>
    /// <param name="name">The profile's name.</param>
    /// <param name="reason">The file, the line and what is wrong with it.</param>
    [LoggerMessage(
        EventId = 1011,
        Level = LogLevel.Warning,
        Message = "Profile {Name} could not be read and is not being served: {Reason}")]
    public static partial void ProfileUnreadable(ILogger logger, string name, string reason);
}
