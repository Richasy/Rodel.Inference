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
        var process = Start(arguments);
        if (process is null)
        {
            return new OnnxGenAiWorkerHandshake(
                null,
                EmptyMemory,
                false,
                new InferenceError(InferenceErrorKind.ModelLoadFailed, "The worker process could not be started."));
        }

        var (job, jobFailure) = ProcessJob.Create();
        jobFailure ??= job?.Assign(process.Handle);
        if (jobFailure is { Length: > 0 })
        {
            OnnxRuntimeLog.WorkerNotSupervised(_logger, process.Id, jobFailure);
        }

        var stderr = new OnnxGenAiStderrTail(process.StandardError);

        // Ownership transfers to the channel only on a ready frame; every other path - caller
        // cancellation, a protocol exception, an early exit - runs the discard, which kills the tree
        // and disposes the process, job and drain, so nothing is leaked.
        return await OnnxGenAiHandshake.CompleteAsync(
            payload.Tuple.Id,
            token => new ValueTask<OnnxGenAiResponseFrame?>(ReadFirstFrameAsync(process, _readyTimeout, token)),
            () => new OnnxGenAiProcessChannel(process, job, stderr),
            () => stderr.SnapshotAsync(),
            async () =>
            {
                Kill(process);
                await stderr.DisposeAsync().ConfigureAwait(false);
                process.Dispose();
                job?.Dispose();
            },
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
        var process = Start(arguments);
        if (process is null)
        {
            return new OnnxGenAiProbeOutcome(false, null, null, "The probe process could not be started.");
        }

        var (job, jobFailure) = ProcessJob.Create();
        using var scopedJob = job;
        jobFailure ??= scopedJob?.Assign(process.Handle);
        if (jobFailure is { Length: > 0 })
        {
            OnnxRuntimeLog.WorkerNotSupervised(_logger, process.Id, jobFailure);
        }

        var stderr = new OnnxGenAiStderrTail(process.StandardError);
        try
        {
            var frame = await ReadFirstFrameAsync(process, ProbeTimeout, cancellationToken).ConfigureAwait(false);

            if (frame is { Type: OnnxGenAiFrames.Ready })
            {
                return new OnnxGenAiProbeOutcome(
                    true,
                    frame.DeviceTotalBytes,
                    frame.DeviceFreeBytes,
                    null,
                    frame.MaxIrVersion);
            }

            var detail = frame?.Error?.Detail
                ?? frame?.Error?.Message
                ?? await stderr.SnapshotAsync(cancellationToken).ConfigureAwait(false);
            return new OnnxGenAiProbeOutcome(false, null, null, detail);
        }
        finally
        {
            Kill(process);
            await stderr.DisposeAsync().ConfigureAwait(false);
            process.Dispose();
        }
    }

    private Process? Start(IReadOnlyList<string> workerArguments)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = _launch.FileName,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = ProtocolEncoding,
            StandardInputEncoding = ProtocolEncoding,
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
            return Process.Start(startInfo);
        }
        catch (Exception failure) when (failure is System.ComponentModel.Win32Exception or IOException or InvalidOperationException)
        {
            OnnxRuntimeLog.WorkerLaunchFailed(_logger, _launch.FileName, failure);
            return null;
        }
    }

    private static async Task<OnnxGenAiResponseFrame?> ReadFirstFrameAsync(
        Process process,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(timeout);

        try
        {
            var line = await process.StandardOutput.ReadLineAsync(deadline.Token).ConfigureAwait(false);
            return line is null ? null : OnnxGenAiProtocol.ReadResponse(line);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return null;
        }
        catch (OnnxGenAiProtocolException)
        {
            return null;
        }
    }

    private static void Kill(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or NotSupportedException
            or System.ComponentModel.Win32Exception)
        {
        }
    }

    private static readonly IReadOnlyDictionary<string, ulong> EmptyMemory =
        new Dictionary<string, ulong>();
}
