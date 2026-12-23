// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Rodel.Inference.Payloads;
using System.ComponentModel;

namespace Rodel.Inference.Runtime.AudioCpp;

/// <summary>Settings for the audio.cpp backend.</summary>
public sealed class AudioCppRuntimeOptions
{
    /// <summary>How long a worker may spend loading before it must answer its health endpoint.</summary>
    public TimeSpan ReadyTimeout { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>Receives native payload transfer progress, or null to report nothing.</summary>
    public IProgress<PayloadProgress>? PayloadProgress { get; init; }
}

internal interface IAudioCppWorkerLauncher
{
    ValueTask<IInferenceWorker> LaunchAsync(
        AudioCppPayload payload,
        AudioCppModelDescriptor descriptor,
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken);
}

/// <summary>audio.cpp backend runtime.</summary>
/// <remarks>
/// The runtime installs and supervises <c>audiocpp_server</c> child processes. No audio.cpp or ggml
/// library is loaded here, so a native fault takes one model worker rather than the control plane.
/// </remarks>
public sealed class AudioCppRuntime : IInferenceRuntime
{
    private readonly AudioCppPayloadStore _payloads;
    private readonly AudioCppRuntimeOptions _options;
    private readonly ILogger _logger;
    private readonly IAudioCppWorkerLauncher _launcher;
    private readonly Func<IReadOnlyList<AudioCppVariant>> _candidates;

    /// <summary>Creates the runtime.</summary>
    public AudioCppRuntime(
        AudioCppPayloadStore payloads,
        AudioCppRuntimeOptions options,
        ILogger? logger = null)
        : this(payloads, options, logger, null, null)
    {
    }

    internal AudioCppRuntime(
        AudioCppPayloadStore payloads,
        AudioCppRuntimeOptions options,
        ILogger? logger,
        IAudioCppWorkerLauncher? launcher,
        Func<IReadOnlyList<AudioCppVariant>>? candidates)
    {
        ArgumentNullException.ThrowIfNull(payloads);
        ArgumentNullException.ThrowIfNull(options);
        if (options.ReadyTimeout <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "ReadyTimeout must be positive.");
        }

        _payloads = payloads;
        _options = options;
        _logger = logger ?? NullLogger.Instance;
        _launcher = launcher ?? new AudioCppProcessLauncher(options.ReadyTimeout, _logger);
        _candidates = candidates ?? AudioCppPayloadStore.Candidates;
    }

    /// <inheritdoc />
    public string Id => "audio.cpp";

    /// <inheritdoc />
    public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (_candidates().Count == 0)
        {
            return ValueTask.FromResult<HardwareProfile?>(null);
        }

        // audio.cpp exposes neither a device list nor trustworthy device-memory accounting. Host
        // memory is still measurable and useful for displaying the lower bound; an empty device
        // list keeps the scheduler from inventing an accelerator budget from driver presence.
        var (total, free) = ReadSystemMemory();
        return ValueTask.FromResult<HardwareProfile?>(new HardwareProfile([], total, free, Id));
    }

    /// <inheritdoc />
    public ValueTask<ModelInfo> InspectModelAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return ValueTask.FromResult(AudioCppModelInspector.Read(artifacts).Info);
    }

    /// <inheritdoc />
    public MemoryEstimate EstimateMemory(
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(hardware);

        if (DescribeUnsupportedLoadOptions(options) is { } unsupported)
        {
            throw new ArgumentException(unsupported, nameof(options));
        }

        // File bytes are a lower bound. audio.cpp publishes no model allocation report and the
        // multi-stage TTS graph has runtime buffers this process cannot price without measuring.
        return new MemoryEstimate(
            model.FileSizeBytes,
            KvCacheBytes: 0,
            ComputeBufferBytes: 0,
            DeviceBytes: 0,
            HostBytes: model.FileSizeBytes,
            GpuLayers: 0)
        {
            IsComplete = false,
        };
    }

    /// <inheritdoc />
    public async ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentNullException.ThrowIfNull(options);

        if (DescribeUnsupportedLoadOptions(options) is { } unsupported)
        {
            throw new ArgumentException(unsupported, nameof(options));
        }

        var descriptor = AudioCppModelInspector.Read(artifacts);
        var reasons = new List<string>();

        foreach (var candidate in _candidates())
        {
            var candidateName = candidate.ToString();
            AudioCppPayload payload;
            try
            {
                payload = await _payloads
                    .InstallAsync(candidate, _options.PayloadProgress, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (Exception failure) when (IsCandidateFailure(failure))
            {
                reasons.Add($"{candidateName}: could not be installed: {failure.Message}");
                AudioCppRuntimeLog.CandidateRejected(_logger, candidateName, model.Name, failure.Message);
                continue;
            }

            try
            {
                AudioCppRuntimeLog.WorkerLaunching(_logger, model.Name, candidateName);
                var worker = await _launcher
                    .LaunchAsync(payload, descriptor, model, artifacts, options, cancellationToken)
                    .ConfigureAwait(false);
                AudioCppRuntimeLog.WorkerReady(_logger, model.Name, candidateName);
                return worker;
            }
            catch (Exception failure) when (IsCandidateFailure(failure))
            {
                reasons.Add($"{candidateName}: {failure.Message}");
                AudioCppRuntimeLog.CandidateRejected(_logger, candidateName, model.Name, failure.Message);
            }
        }

        cancellationToken.ThrowIfCancellationRequested();
        throw new InvalidOperationException(
            $"No audio.cpp payload could serve '{model.Name}'. "
            + (reasons.Count == 0 ? "No candidate payloads are available for this platform." : string.Join("; ", reasons)));
    }

    /// <summary>Explains the first load option audio.cpp cannot honour.</summary>
    public static string? DescribeUnsupportedLoadOptions(ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (options.Purpose is not WorkerPurpose.Synthesize)
        {
            return $"The audio.cpp backend serves speech synthesis only; worker purpose '{options.Purpose}' is unsupported.";
        }

        if (options.Speculation is not null)
        {
            return "Speculative decoding load settings require the llama.cpp backend.";
        }

        if (options.MoeExpertCache is not null)
            return "MoE expert caching requires the llama.cpp backend.";

        if (options.ProjectorMode is not ProjectorMode.Default)
            return "Multimodal projector placement settings require the llama.cpp backend.";

        if (options.ContextLength is not null)
        {
            return "The audio.cpp backend does not accept a context length.";
        }

        if (options.ParallelSequences != 1)
        {
            return "The audio.cpp backend serves one synthesis request at a time.";
        }

        if (options.GpuLayers is not null)
        {
            return "The audio.cpp backend does not accept a GPU layer count.";
        }

        if (options.BatchSize is not null)
        {
            return "The audio.cpp backend does not accept a batch size.";
        }

        if (options.KvCacheType is not KvCacheType.F16)
        {
            return "The audio.cpp backend does not accept a Rodel KV-cache type.";
        }

        return options.DeviceIds.Count == 0
            ? null
            : "The audio.cpp backend does not yet accept an explicit device list.";
    }

    private static bool IsCandidateFailure(Exception failure) =>
        failure is InvalidOperationException
            or InvalidDataException
            or IOException
            or HttpRequestException
            or TimeoutException
            or Win32Exception;

    private static (ulong Total, ulong Free) ReadSystemMemory()
    {
        var info = GC.GetGCMemoryInfo();
        if (info.TotalAvailableMemoryBytes <= 0)
        {
            return (0, 0);
        }

        var total = (ulong)info.TotalAvailableMemoryBytes;
        var load = info.MemoryLoadBytes > 0 ? (ulong)info.MemoryLoadBytes : 0;
        return (total, total > load ? total - load : 0);
    }
}
