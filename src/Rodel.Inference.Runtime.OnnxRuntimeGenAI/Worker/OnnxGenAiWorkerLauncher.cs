// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>The result of launching a worker to serve a model.</summary>
/// <param name="Channel">The ready worker's channel, or null when it did not become ready.</param>
/// <param name="DeviceMemory">The device memory the worker measured, per device id.</param>
/// <param name="DeviceMemoryKnown">Whether that measurement is real rather than absent.</param>
/// <param name="Failure">Why the worker did not become ready, when it did not.</param>
internal readonly record struct OnnxGenAiWorkerHandshake(
    IOnnxGenAiWorkerChannel? Channel,
    IReadOnlyDictionary<string, ulong> DeviceMemory,
    bool DeviceMemoryKnown,
    InferenceError? Failure)
{
    public bool Ready => Channel is not null && Failure is null;
}

/// <summary>The result of probing whether a payload's execution provider loads on this machine.</summary>
/// <param name="Usable">Whether the provider loaded.</param>
/// <param name="DeviceTotalBytes">Canonical device total memory, when NVML could read it.</param>
/// <param name="DeviceFreeBytes">Canonical device free memory, when NVML could read it.</param>
/// <param name="Failure">Why the provider did not load, when it did not.</param>
/// <param name="MaxIrVersion">
/// The highest ONNX IR version this payload's runtime accepts, measured by the probe, or null when it
/// could not be established. Compared against a model's declared IR version before a worker is asked
/// to serve it.
/// </param>
internal readonly record struct OnnxGenAiProbeOutcome(
    bool Usable,
    ulong? DeviceTotalBytes,
    ulong? DeviceFreeBytes,
    string? Failure,
    int? MaxIrVersion = null);

/// <summary>
/// Launches worker processes and completes their startup handshake.
/// </summary>
/// <remarks>
/// A seam, so the runtime's candidate fallback and no-plan behaviour can be asserted with a scripted
/// worker rather than a real process — the whole control path without CUDA or a model.
/// </remarks>
internal interface IOnnxGenAiWorkerLauncher
{
    /// <summary>Launches a worker to serve a model, and waits for it to report ready.</summary>
    ValueTask<OnnxGenAiWorkerHandshake> ServeAsync(
        OnnxGenAiPayload payload,
        string modelDirectory,
        ModelLoadOptions options,
        CancellationToken cancellationToken);

    /// <summary>Launches a short-lived worker to probe whether the payload's provider loads.</summary>
    ValueTask<OnnxGenAiProbeOutcome> ProbeAsync(OnnxGenAiPayload payload, CancellationToken cancellationToken);
}

/// <summary>An <see cref="IOnnxGenAiWorkerLauncher"/> over real worker processes.</summary>
internal sealed class OnnxGenAiProcessLauncher : IOnnxGenAiWorkerLauncher
{
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(60);
    private static readonly TimeSpan StderrFlushTimeout = TimeSpan.FromSeconds(2);

    /// <summary>The pipe encoding. A BOM would become the first byte of the first JSON frame.</summary>
    internal static Encoding ProtocolEncoding { get; } =
        new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);

    private readonly OnnxGenAiWorkerLaunch _launch;
    private readonly TimeSpan _readyTimeout;
    private readonly ILogger _logger;
    private readonly Func<OnnxGenAiPayloadTuple, CudaDependencyResolution> _resolveDependencies;

    public OnnxGenAiProcessLauncher(OnnxGenAiWorkerLaunch launch, TimeSpan readyTimeout, ILogger logger)
        : this(launch, readyTimeout, logger, resolveDependencies: null)
    {
    }

    internal OnnxGenAiProcessLauncher(
        OnnxGenAiWorkerLaunch launch,
        TimeSpan readyTimeout,
        ILogger logger,
        Func<OnnxGenAiPayloadTuple, CudaDependencyResolution>? resolveDependencies)
    {
        _launch = launch;
        _readyTimeout = readyTimeout;
        _logger = logger;
        _resolveDependencies = resolveDependencies
            ?? (tuple => CudaDependencyResolver.Resolve(tuple, CudaToolkitEnvironment.Machine));
    }

    public async ValueTask<OnnxGenAiWorkerHandshake> ServeAsync(
        OnnxGenAiPayload payload,
        string modelDirectory,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        var dependencies = _resolveDependencies(payload.Tuple);
        if (dependencies.Failure is { Length: > 0 } dependencyFailure)
        {
            // A CUDA tuple whose toolkit is absent cannot possibly load its provider under the secure
            // loader, so it is refused here - before a process is spawned - with a candidate-specific
            // reason naming the libraries it needs, which the runtime keeps for its fallback error.
            OnnxRuntimeLog.CandidateRejected(_logger, payload.Tuple.Id, "serve", dependencyFailure);
            return new OnnxGenAiWorkerHandshake(
                null,
                EmptyMemory,
                false,
                new InferenceError(
                    InferenceErrorKind.ModelLoadFailed,
                    $"The '{payload.Tuple.Id}' payload cannot load its CUDA execution provider on this machine.",
                    dependencyFailure));
        }

        var arguments = OnnxGenAiWorkerHost.BuildArguments(
            payload,
            dependencies.Directories,
            modelDirectory,
            options.ContextLength);
        var (process, startFailure) = Start(arguments);
        if (process is null)
        {
            return new OnnxGenAiWorkerHandshake(
                null,
                EmptyMemory,
                false,
                new InferenceError(
                    InferenceErrorKind.ModelLoadFailed,
                    "The worker process could not be started.",
                    startFailure));
        }

        // Single bounded reader shared between the handshake read and the resulting channel so no
        // buffered bytes are lost across the handshake boundary.
        var stdoutReader = new BoundedLineReader(process.StandardOutput!, OnnxGenAiFrames.MaxFrameLength);

        // Ownership transfers to the channel only on a compatible ready frame; every other path -
        // caller cancellation, version mismatch, protocol exception, early exit - terminates the
        // job/process tree and disposes handles via SupervisedChildProcess.DisposeAsync().
        return await OnnxGenAiHandshake.CompleteAsync(
            payload.Tuple.Id,
            token => new ValueTask<OnnxGenAiResponseFrame?>(ReadFirstFrameAsync(stdoutReader, _readyTimeout, token)),
            () => new OnnxGenAiProcessChannel(process, stdoutReader),
            () => process.StderrDrain!.SnapshotAsync(StderrFlushTimeout, timeProvider: null, CancellationToken.None),
            () => process.DisposeAsync(),
            cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask<OnnxGenAiProbeOutcome> ProbeAsync(OnnxGenAiPayload payload, CancellationToken cancellationToken)
    {
        var dependencies = _resolveDependencies(payload.Tuple);
        if (dependencies.Failure is { Length: > 0 } dependencyFailure)
        {
            // The same pre-spawn refusal as ServeAsync: a probe of a CUDA tuple with no toolkit is a
            // guaranteed failure, and reporting the missing libraries is more useful than launching a
            // process only to watch the provider fail to load.
            OnnxRuntimeLog.CandidateRejected(_logger, payload.Tuple.Id, "probe", dependencyFailure);
            return new OnnxGenAiProbeOutcome(false, null, null, dependencyFailure);
        }

        var arguments = OnnxGenAiWorkerHost.BuildProbeArguments(payload, dependencies.Directories);
        var (process, startFailure) = Start(arguments);
        if (process is null)
        {
            return new OnnxGenAiProbeOutcome(
                false,
                null,
                null,
                startFailure ?? "The probe process could not be started.");
        }

        await using (process.ConfigureAwait(false))
        {
            var stdoutReader = new BoundedLineReader(process.StandardOutput!, OnnxGenAiFrames.MaxFrameLength);
            OnnxGenAiResponseFrame? frame;
            try
            {
                frame = await ReadFirstFrameAsync(stdoutReader, ProbeTimeout, cancellationToken).ConfigureAwait(false);
            }
            catch (OnnxGenAiProtocolException failure)
            {
                return new OnnxGenAiProbeOutcome(false, null, null, failure.Message);
            }

            if (frame is { Type: OnnxGenAiFrames.Ready })
            {
                if (OnnxGenAiProtocol.DescribeProtocolMismatch(frame.ProtocolVersion) is { } mismatch)
                {
                    return new OnnxGenAiProbeOutcome(false, null, null, mismatch);
                }

                return new OnnxGenAiProbeOutcome(
                    true,
                    frame.DeviceTotalBytes,
                    frame.DeviceFreeBytes,
                    null,
                    frame.MaxIrVersion);
            }

            var detail = frame?.Error?.Detail
                ?? frame?.Error?.Message
                ?? await process.StderrDrain!
                    .SnapshotAsync(StderrFlushTimeout, timeProvider: null, cancellationToken)
                    .ConfigureAwait(false);
            return new OnnxGenAiProbeOutcome(false, null, null, detail);
        }
    }

    private (SupervisedChildProcess? Process, string? Failure) Start(IReadOnlyList<string> workerArguments)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = _launch.FileName,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = ProtocolEncoding,
            StandardInputEncoding = ProtocolEncoding,
            StandardErrorEncoding = ProtocolEncoding,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        foreach (var argument in _launch.ArgumentPrefix)
        {
            startInfo.ArgumentList.Add(argument);
        }

        foreach (var argument in workerArguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        try
        {
            // Stdout stays undrained because it carries the line-delimited JSON protocol; stderr is
            // drained concurrently into a bounded DiagnosticTail.
            var supervised = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = false,
                    DrainStandardError = true,
                    StderrTail = new DiagnosticTail(),
                });
            return (supervised, null);
        }
        catch (Exception failure) when (failure is System.ComponentModel.Win32Exception or IOException or InvalidOperationException)
        {
            OnnxRuntimeLog.WorkerLaunchFailed(_logger, _launch.FileName, failure);
            return (null, failure.Message);
        }
    }

    private static async Task<OnnxGenAiResponseFrame?> ReadFirstFrameAsync(
        BoundedLineReader stdoutReader,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(timeout);

        try
        {
            var line = await stdoutReader.ReadLineAsync(deadline.Token).ConfigureAwait(false);
            return line is null ? null : OnnxGenAiProtocol.ReadResponse(line);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return null;
        }
    }

    private static readonly IReadOnlyDictionary<string, ulong> EmptyMemory =
        new Dictionary<string, ulong>();
}
