using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

using Rodel.Inference.Payloads;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Settings for the ONNX Runtime GenAI backend.</summary>
public sealed class OnnxGenAiRuntimeOptions
{
    /// <summary>
    /// How a worker is launched. Null relaunches the current executable, which is what the Server
    /// does for manual validation in PR A; a packaged Embedded worker would supply its own here.
    /// </summary>
    public OnnxGenAiWorkerLaunch? Launch { get; init; }

    /// <summary>How long to wait for a launched worker to report ready.</summary>
    public TimeSpan ReadyTimeout { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>Told about a payload transfer as it proceeds, or null to report nothing.</summary>
    public IProgress<PayloadProgress>? PayloadProgress { get; init; }
}

/// <summary>
/// The ONNX Runtime GenAI backend: launches and supervises generation worker processes.
/// </summary>
/// <remarks>
/// <para>
/// <b>The whole runtime lives above the process boundary.</b> Nothing here loads ONNX Runtime; it
/// installs a version-locked payload tuple, launches a worker child to load and serve a model, and
/// talks to it over stdio. A native fault takes the worker, never the control plane (ADR 0001 D2).
/// </para>
/// <para>
/// <b>Which CUDA build runs is decided by loading it.</b> The candidate tuples are tried best first —
/// CUDA 13, CUDA 12, then CPU — and the first whose worker reports ready is used; a load failure
/// moves to the next tuple, and every reason is kept for the error raised when none works. There is
/// no driver-version table, because a driver-version table chooses wrongly (see
/// <see cref="OnnxGenAiVariant"/>).
/// </para>
/// </remarks>
public sealed class OnnxGenAiRuntime : IInferenceRuntime
{
    private readonly OnnxGenAiPayloadStore _payloads;
    private readonly OnnxGenAiRuntimeOptions _options;
    private readonly ILogger _logger;
    private readonly IOnnxGenAiWorkerLauncher _launcher;
    private readonly Func<IReadOnlyList<OnnxGenAiPayloadTuple>> _candidates;

    /// <summary>Creates the runtime.</summary>
    /// <param name="payloads">Where payload tuples are installed.</param>
    /// <param name="options">Backend settings.</param>
    /// <param name="logger">Where worker lifecycle events are reported.</param>
    public OnnxGenAiRuntime(
        OnnxGenAiPayloadStore payloads,
        OnnxGenAiRuntimeOptions options,
        ILogger? logger = null)
        : this(payloads, options, logger, launcher: null, candidates: null)
    {
    }

    internal OnnxGenAiRuntime(
        OnnxGenAiPayloadStore payloads,
        OnnxGenAiRuntimeOptions options,
        ILogger? logger,
        IOnnxGenAiWorkerLauncher? launcher,
        Func<IReadOnlyList<OnnxGenAiPayloadTuple>>? candidates)
    {
        ArgumentNullException.ThrowIfNull(payloads);
        ArgumentNullException.ThrowIfNull(options);

        _payloads = payloads;
        _options = options;
        _logger = logger ?? NullLogger.Instance;
        _launcher = launcher ?? new OnnxGenAiProcessLauncher(
            options.Launch ?? OnnxGenAiWorkerLaunch.ForCurrentExecutable(),
            options.ReadyTimeout,
            _logger);
        _candidates = candidates
            ?? (() => OnnxGenAiPayloadResolver.Resolve(OnnxGenAiPayloadResolver.ProcessArchitecture));
    }

    /// <inheritdoc />
    public string Id => "onnxruntime-genai";

    /// <inheritdoc />
    public async ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
    {
        var reasons = new List<string>();

        foreach (var candidate in _candidates())
        {
            var payload = _payloads.Find(candidate);
            if (payload is null)
            {
                // Probing does not download - it reflects what is installed and usable. A candidate
                // that is not on disk is simply not a probe result.
                continue;
            }

            var outcome = await _launcher.ProbeAsync(payload, cancellationToken).ConfigureAwait(false);
            if (outcome.Usable)
            {
                return BuildProfile(candidate, outcome);
            }

            reasons.Add($"{candidate.Id}: {outcome.Failure ?? "the execution provider did not load"}");
            OnnxRuntimeLog.CandidateRejected(_logger, candidate.Id, "probe", outcome.Failure ?? "provider did not load");
        }

        // Null means the backend is unusable on this machine, or nothing is installed yet. Either
        // way there is no honest HardwareProfile to return.
        return null;
    }

    /// <inheritdoc />
    public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        cancellationToken.ThrowIfCancellationRequested();
        RequireDirectory(artifacts);

        return ValueTask.FromResult(OnnxGenAiModelInspector.Read(artifacts.ModelPath).Info);
    }

    /// <inheritdoc />
    public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
        OnnxGenAiMemoryEstimator.Estimate(model, options, hardware);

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
        RequireDirectory(artifacts);

        // Read the model's declared ONNX IR version once, so each candidate can be rejected before a
        // serve worker is launched when the runtime it carries is too old to load the model.
        var declaredIrVersion = OnnxGenAiModelInspector.Read(artifacts.ModelPath).DeclaredIrVersion;

        var reasons = new List<string>();

        foreach (var candidate in _candidates())
        {
            OnnxGenAiPayload payload;
            try
            {
                payload = await _payloads
                    .InstallAsync(candidate, _options.PayloadProgress, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is not OperationCanceledException)
            {
                reasons.Add($"{candidate.Id}: could not be installed: {failure.Message}");
                OnnxRuntimeLog.CandidateRejected(_logger, candidate.Id, model.Name, failure.Message);
                continue;
            }

            // Probe the candidate before serving it: this loads its native runtime and generation
            // library, confirms the execution provider comes up, and measures the IR ceiling. A
            // candidate that cannot load, or whose runtime accepts a lower IR than the model declares,
            // is rejected here - before Model construction - with an exact reason kept for the error
            // raised when none serves.
            var probe = await _launcher.ProbeAsync(payload, cancellationToken).ConfigureAwait(false);
            if (!probe.Usable)
            {
                var reason = probe.Failure ?? "the execution provider did not load";
                reasons.Add($"{candidate.Id}: {reason}");
                OnnxRuntimeLog.CandidateRejected(_logger, candidate.Id, model.Name, reason);
                continue;
            }

            if (declaredIrVersion is { } declared && probe.MaxIrVersion is { } ceiling && declared > ceiling)
            {
                var reason = $"the model declares ONNX IR {declared}, but this runtime accepts at most IR {ceiling}";
                reasons.Add($"{candidate.Id}: {reason}");
                OnnxRuntimeLog.CandidateRejected(_logger, candidate.Id, model.Name, reason);
                continue;
            }

            OnnxRuntimeLog.WorkerLaunching(_logger, model.Name, candidate.Id);

            var handshake = await _launcher
                .ServeAsync(payload, artifacts.ModelPath, options, cancellationToken)
                .ConfigureAwait(false);

            if (handshake.Ready)
            {
                OnnxRuntimeLog.WorkerReady(_logger, model.Name, candidate.Id);
                return new OnnxGenAiWorker(
                    model,
                    options,
                    handshake.Channel!,
                    handshake.DeviceMemory,
                    handshake.DeviceMemoryKnown);
            }

            var failureReason = Describe(handshake.Failure);
            reasons.Add($"{candidate.Id}: {failureReason}");
            OnnxRuntimeLog.CandidateRejected(_logger, candidate.Id, model.Name, failureReason);
        }

        throw new InvalidOperationException(
            $"No ONNX Runtime GenAI payload could serve '{model.Name}'. "
            + (reasons.Count > 0 ? string.Join("; ", reasons) : "No candidate payloads were available."));
    }

    private static HardwareProfile BuildProfile(OnnxGenAiPayloadTuple tuple, OnnxGenAiProbeOutcome outcome)
    {
        var devices = new List<DeviceInfo>();

        // A device budget only when the tuple is accelerated and NVML actually answered. An
        // accelerated tuple with no NVML reading yields no device - "no budget", not a fabricated
        // one - so the scheduler's honest no-plan path launches rather than planning against an
        // invented number.
        if (tuple.IsAccelerated && outcome is { DeviceTotalBytes: { } total, DeviceFreeBytes: { } free })
        {
            devices.Add(new DeviceInfo(
                NvmlMemory.CanonicalDeviceId,
                NvmlMemory.CanonicalDeviceId,
                "cuda",
                total,
                free,
                IsIntegrated: false));
        }

        var (totalSystem, freeSystem) = ReadSystemMemory();
        return new HardwareProfile(devices, totalSystem, freeSystem, tuple.Id);
    }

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

    private static string Describe(InferenceError? failure) => failure is null
        ? "the worker did not become ready"
        : failure.Detail is { Length: > 0 } detail
            ? $"{failure.Message} ({detail})"
            : failure.Message;

    private static void RequireDirectory(ModelArtifacts artifacts)
    {
        if (artifacts.Format != ModelArtifactFormat.OnnxGenAiDirectory)
        {
            throw new InvalidOperationException(
                "The ONNX Runtime GenAI backend loads a model directory. "
                + $"These artifacts are {artifacts.Format}; build them with ModelArtifacts.OnnxGenAiDirectory.");
        }
    }
}
