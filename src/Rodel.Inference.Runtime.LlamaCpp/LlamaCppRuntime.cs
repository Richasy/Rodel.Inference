// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Rodel.Inference.Payloads;
using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>Settings for the llama.cpp backend.</summary>
public sealed class LlamaCppRuntimeOptions
{
    /// <summary>Where downloaded payloads are installed.</summary>
    public required string PayloadRootPath { get; init; }

    /// <summary>The upstream build to use. Null uses whatever is installed.</summary>
    /// <remarks>
    /// A pinned build is never substituted. When it cannot be obtained the load fails saying so,
    /// because the alternative is running code the caller did not ask for while telling them
    /// otherwise.
    /// </remarks>
    public string? Build { get; init; }

    /// <summary>A directory holding a locally compiled server, used instead of any download.</summary>
    /// <remarks>
    /// Takes precedence over <see cref="Build"/>: somebody who points at their own compiler output
    /// has said something unambiguous. Nothing here is ever copied, recorded or reclaimed.
    /// </remarks>
    public string? LocalPath { get; init; }

    /// <summary>
    /// The accelerator variant to use, as upstream spells it in an asset name. Null resolves it
    /// from the accelerators this machine reports.
    /// </summary>
    /// <remarks>
    /// A separate setting from <see cref="Build"/> because the two have different lifetimes. A
    /// build pin is temporary — it exists to survive an upstream regression and is cleared once one
    /// is fixed. A variant is a lasting fact about the hardware and its driver, and somebody who
    /// has established that this machine needs <c>cuda-12.4</c> means it for every build, not for
    /// one. Spelling them as one token would freeze the build in order to state the variant.
    /// </remarks>
    public string? Variant { get; init; }

    /// <summary>How long to wait for a launched worker to report ready.</summary>
    public TimeSpan ReadyTimeout { get; init; } = TimeSpan.FromMinutes(10);

    /// <summary>
    /// Told about a payload transfer as it proceeds, or null to report nothing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Here rather than as a parameter on <c>IInferenceRuntime.StartWorkerAsync</c>, which is the
    /// stable contract the scheduler is written against and has no business carrying a display
    /// concern. It is a property of how this runtime instance was constructed, like the build and
    /// the variant beside it: a foreground command attaches a console, and the daemon attaches
    /// nothing because there is nobody to show it to.
    /// </para>
    /// <para>
    /// A backend is 17 to 308 MB, and before this every call site passed <c>null</c> to a parameter
    /// typed <c>IProgress&lt;long&gt;</c> — a running byte count with no total and no file name,
    /// which nothing could draw a bar from. The type was the reason the feature was never wired.
    /// </para>
    /// </remarks>
    public IProgress<PayloadProgress>? PayloadProgress { get; init; }

    /// <summary>
    /// Resolves the candidate payloads for a machine, honouring a stated variant.
    /// </summary>
    /// <param name="accelerators">Accelerator families detected on the machine.</param>
    /// <returns>Candidates in preference order, or the single stated one.</returns>
    /// <remarks>
    /// One method so a probe and a load cannot disagree about which payloads are in play — the
    /// disagreement ADR 0025 records, where <c>doctor</c> reported a backend the loader would not
    /// have used.
    /// </remarks>
    public IReadOnlyList<LlamaCppPayloadId> ResolveCandidates(
        IReadOnlyCollection<AcceleratorKind> accelerators) =>
        Variant is { Length: > 0 } variant
            ? LlamaCppPayloadResolver.ResolveVariant(
                variant,
                architecture: AcceleratorProbe.ProcessArchitecture)
            : LlamaCppPayloadResolver.Resolve(
                accelerators,
                architecture: AcceleratorProbe.ProcessArchitecture);
}

/// <summary>
/// The llama.cpp backend: launches and supervises <c>llama-server</c> worker processes.
/// </summary>
public sealed class LlamaCppRuntime : IInferenceRuntime
{
    /// <summary>How long a device probe may take before it is abandoned.</summary>
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(15);

    private readonly LlamaCppPayloadStore _payloads;
    private readonly LlamaCppRuntimeOptions _options;
    private readonly Func<HttpClient> _clientFactory;
    private readonly Func<IReadOnlyCollection<AcceleratorKind>> _accelerators;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;

    /// <summary>Creates the runtime.</summary>
    /// <param name="payloads">Where payloads are installed.</param>
    /// <param name="options">Backend settings.</param>
    /// <param name="clientFactory">Creates clients for talking to workers.</param>
    /// <param name="accelerators">
    /// Detects accelerator families. Injectable so payload selection can be tested for hardware
    /// nobody running the tests owns.
    /// </param>
    /// <param name="logger">Where worker lifecycle events are reported.</param>
    public LlamaCppRuntime(
        LlamaCppPayloadStore payloads,
        LlamaCppRuntimeOptions options,
        Func<HttpClient>? clientFactory = null,
        Func<IReadOnlyCollection<AcceleratorKind>>? accelerators = null,
        ILogger? logger = null)
        : this(payloads, options, clientFactory, accelerators, logger, TimeProvider.System)
    {
    }

    internal LlamaCppRuntime(
        LlamaCppPayloadStore payloads,
        LlamaCppRuntimeOptions options,
        Func<HttpClient>? clientFactory,
        Func<IReadOnlyCollection<AcceleratorKind>>? accelerators,
        ILogger? logger,
        TimeProvider timeProvider)
    {
        ArgumentNullException.ThrowIfNull(payloads);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(timeProvider);
        _payloads = payloads;
        _options = options;
        _clientFactory = clientFactory ?? WorkerLoopbackHttp.Create;
        _accelerators = accelerators ?? AcceleratorProbe.Detect;
        _logger = logger ?? NullLogger.Instance;
        _timeProvider = timeProvider;
    }

    /// <inheritdoc />
    public string Id => "llama.cpp";

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Free memory is read on every call rather than cached. Another process can take VRAM between
    /// two loads, which is the failure in ollama
    /// <see href="https://github.com/ollama/ollama/issues/3765">#3765</see>: a reading kept from an
    /// earlier probe describes a machine that no longer exists.
    /// </para>
    /// <para>
    /// <b>A payload that enumerates nothing is not the answer, it is a rejected candidate.</b>
    /// Accelerator detection is a file-presence test — <c>nvcuda.dll</c> exists, so CUDA is offered
    /// first — and it cannot see whether the driver is new enough for the CUDA version the payload
    /// was built against. Measured on a Quadro P620 with driver 516.40, whose ceiling is CUDA 11.7:
    /// the CUDA 13.3 payload installed, verified, ran, and printed an empty device list with no
    /// error, while the Vulkan payload on the same machine reported
    /// <c>Vulkan0: Quadro P620 (2191 MiB)</c>. Taking the first payload's silence as the truth
    /// reports a GPU machine as CPU-only.
    /// </para>
    /// </remarks>
    public async ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
    {
        var accelerators = _accelerators();
        var candidates = InstalledCandidates(_options.ResolveCandidates(accelerators));

        var (totalMemory, freeMemory) = SystemMemoryProbe.Read();

        // The same resolution a load would use, so a probe and a run can never disagree about which
        // backend this machine has. They used to: the probe accepted any installed build while a
        // load asked upstream what was newest, and `rin doctor` reported "not installed yet" two
        // lines above device data that could only have come from the payload it said was absent.
        var installed = _options.LocalPath is { Length: > 0 } local
            ? await ReadLocalOrNothingAsync(local, cancellationToken).ConfigureAwait(false)
            : _payloads.FindAllInstalled(candidates, _options.Build);

        // A pinned build that has not been fetched yet enumerates nothing, and answering "no
        // devices" would report a machine holding an RTX 4090 as CPU-only — measured, and it made
        // a run print `0/28 layers fit on device` seconds before the worker loaded all 28 onto the
        // card. Probing is a question about the hardware, and any installed payload that can see
        // the card answers it. What actually runs is still decided by the pin.
        if (installed.Count == 0 && _options.Build is { Length: > 0 })
        {
            installed = _payloads.FindAllInstalled(candidates, build: null);
        }

        // Without an installed payload there is nothing to ask. Reporting the CPU profile is honest:
        // it is what this machine can serve until a backend is fetched.
        if (installed.Count == 0)
        {
            return new HardwareProfile([], totalMemory, freeMemory, candidates[^1].ToString());
        }

        foreach (var payload in installed)
        {
            var devices = await ListDevicesAsync(payload, cancellationToken).ConfigureAwait(false);
            if (devices.Count > 0)
            {
                return new HardwareProfile(devices, totalMemory, freeMemory, payload.Id.ToString());
            }
        }

        // Every installed payload is blind. The identifier is the one that was tried first, which is
        // what a diagnosis has to name.
        return new HardwareProfile([], totalMemory, freeMemory, installed[0].Id.ToString());
    }

    /// <summary>
    /// Reads a configured local build, or nothing when it cannot be read.
    /// </summary>
    /// <remarks>
    /// Probing is a diagnosis, not a load. A local build that has been deleted must not stop
    /// <c>doctor</c> from reporting everything else about the machine, and the load path reports
    /// the same problem with the remedy attached.
    /// </remarks>
    /// <param name="directory">The configured directory.</param>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>A single-payload list, or an empty one.</returns>
    private static async ValueTask<IReadOnlyList<LlamaCppPayload>> ReadLocalOrNothingAsync(
        string directory,
        CancellationToken cancellationToken)
    {
        try
        {
            return [await LocalBackendBuild.ReadAsync(directory, cancellationToken).ConfigureAwait(false)];
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            return [];
        }
    }

    /// <inheritdoc />
    public ValueTask<ModelInfo> InspectModelAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(GgufModelInspector.Inspect(artifacts));
    }

    /// <inheritdoc />
    public MemoryEstimate EstimateMemory(
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware) =>
        LlamaCppMemoryEstimator.Estimate(model, options, hardware);

    /// <inheritdoc />
    public async ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentException.ThrowIfNullOrWhiteSpace(artifacts.ModelPath);
        ArgumentNullException.ThrowIfNull(options);
        LlamaServerArguments.ValidateOptions(options);

        if (options.Speculation?.DraftModel is not null && artifacts.Draft is null)
            throw new ArgumentException("The selected draft must be resolved to artifacts before starting a worker.", nameof(artifacts));
        if (options.MoeExpertCache is not null
            && GgufModelInspector.Inspect(artifacts).ExpertCount == 0)
        {
            throw new ArgumentException("MoE expert caching requires an MoE model.", nameof(options));
        }

        var candidates = _options.ResolveCandidates(_accelerators());

        BackendSelection selection;
        try
        {
            selection = await SelectBackendAsync(candidates, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            // Logged here as well as reported to the caller. Everything up to this point happens
            // before there is a process to name, so a failure choosing or fetching the payload would
            // otherwise leave the backend's own log completely silent about a load that failed.
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);
            throw;
        }

        var payload = selection.Payload;
        if (options.MoeExpertCache is not null && (await ListDevicesAsync(payload, cancellationToken).ConfigureAwait(false)).Count == 0)
            throw new ArgumentException("The selected backend reports no usable GPU for MoE expert caching.", nameof(options));

        // Detected an accelerator and about to run without one. ollama reports this nowhere at all,
        // which is #14258 (three silent code paths) and #15918 (a whole model on the CPU at 766%
        // with 101 degrees and no warning).
        //
        // Only for a payload chosen by asset name, because only that name says what the build
        // supports. A local build's identifier says nothing about it — measured: pointing at a
        // directory holding the CUDA payload reported "no accelerator support" while the device
        // probe on the same binary listed the RTX 4090. Deciding from a name that carries no such
        // claim is the Foundry Local #792 shape: an assertion about hardware never examined. What
        // a local build can see is answered by the device probe, which is evidence.
        if (selection.Origin is not BackendOrigin.LocalBuild
            && !payload.Id.IsAccelerated
            && _accelerators() is { Count: > 0 } detected)
        {
            RuntimeLog.BackendNotAccelerated(
                _logger,
                payload.Build,
                payload.Id.ToString(),
                string.Join(", ", detected));
        }

        var port = LoopbackPort.Reserve();

        // A fresh token per launch, so a worker that outlives its supervisor cannot be driven by
        // anything that saw an older one.
        var apiKey = Guid.NewGuid().ToString("N");
        var arguments = LlamaServerArguments.BuildCore(
            artifacts.ModelPath,
            port,
            apiKey,
            options,
            artifacts.ProjectorPath,
            artifacts.Draft?.ModelPath);

        var startInfo = new ProcessStartInfo
        {
            FileName = payload.ServerPath,
            WorkingDirectory = payload.Directory,
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        foreach (var argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        foreach (var (key, value) in LlamaServerArguments.BuildEnvironment(options.DeviceIds))
        {
            startInfo.Environment[key] = value;
        }

        RuntimeLog.WorkerLaunching(_logger, model.Name, payload.Directory, port);

        var deviceIdMap = LlamaServerArguments.BuildDeviceIdMap(options.DeviceIds);

        // Both pipes are drained concurrently via ProcessOutputDrain: llama-server writes progress
        // and diagnostics to stderr, and a full pipe buffer would block the worker rather than
        // merely losing the output. The lines are parsed on the way past, which is what turns the
        // pre-load estimate into a measurement.
        var memory = new LlamaServerMemoryReport
        {
            ExpectMoeCache = options.MoeExpertCache is not null,
            AllowZeroMoeCacheWhenFits = options.MoeExpertCache?.AutoFit == true,
            DeviceIdMap = deviceIdMap.Count > 0 ? deviceIdMap : null,
        };

        // Inside the guard, not before it. A Win32Exception here — the executable removed by an
        // anti-virus product, or a directory the service account cannot read — or a Windows Job
        // Object enrollment failure is as much a failed worker start as a readiness timeout.
        SupervisedChildProcess process;
        try
        {
            process = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = true,
                    DrainStandardError = true,
                    StdoutObserver = memory.Observe,
                    StderrObserver = memory.Observe,
                });
        }
        catch (Exception failure)
        {
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);
            throw;
        }

        var http = _clientFactory();
        http.BaseAddress = new Uri($"http://127.0.0.1:{port}/");
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        http.Timeout = Timeout.InfiniteTimeSpan;

        var started = Stopwatch.GetTimestamp();

        try
        {
            await WaitForInitializedAsync(http, process, options, memory, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure)
        {
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);

            // A worker that never became ready must not be left running; terminate its job and
            // await process exit and pipe drains before returning to the caller.
            await process.DisposeAsync().ConfigureAwait(false);
            http.Dispose();
            throw;
        }

        var elapsed = (long)Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        RuntimeLog.WorkerReady(_logger, process.Id, model.Name, elapsed);

        return new LlamaServerWorker(model, options, process, http, http.BaseAddress, memory);
    }

    /// <summary>
    /// Asks an installed payload which devices it can see.
    /// </summary>
    /// <remarks>
    /// The probe is a short-lived child process that prints and exits, so it is subject to the same
    /// process isolation as a worker: a backend that faults while enumerating takes down the probe,
    /// not the control plane. Both streams are captured because backends write their banners to
    /// stderr and the list to stdout.
    /// </remarks>
    private async Task<IReadOnlyList<DeviceInfo>> ListDevicesAsync(
        LlamaCppPayload payload,
        CancellationToken cancellationToken)
    {
        const int MaxCapturedChars = 512 * 1024;

        var startInfo = new ProcessStartInfo
        {
            FileName = payload.ServerPath,
            WorkingDirectory = payload.Directory,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        foreach (var argument in LlamaServerDeviceList.ProbeArguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        var outputGate = new Lock();
        var captured = new StringBuilder(1024);

        void AppendLine(string line)
        {
            lock (outputGate)
            {
                if (captured.Length >= MaxCapturedChars)
                {
                    return;
                }

                var remaining = MaxCapturedChars - captured.Length;
                if (line.Length < remaining)
                {
                    captured.AppendLine(line);
                }
                else
                {
                    captured.Append(line.AsSpan(0, remaining));
                }
            }
        }

        SupervisedChildProcess process;
        try
        {
            process = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = true,
                    DrainStandardError = true,
                    StdoutObserver = AppendLine,
                    StderrObserver = AppendLine,
                });
        }
        catch (Exception failure) when (failure is System.ComponentModel.Win32Exception or IOException)
        {
            // A payload directory holding a file that will not run is a rejected candidate, not a
            // fatal error. This is a real state, not a hypothetical: the upstream binaries are
            // unsigned and security products quarantine or truncate them (ADR 0012 D5), and before
            // this an unstartable executable took the whole probe down with it rather than letting
            // the next candidate be tried.
            RuntimeLog.PayloadSawNoDevices(_logger, payload.Id.ToString(), failure.Message);
            return [];
        }

        await using (process.ConfigureAwait(false))
        {
            using var deadlineCts = new CancellationTokenSource(ProbeTimeout, _timeProvider);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, deadlineCts.Token);

            try
            {
                await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
                await Task.WhenAll(
                    process.StdoutDrain!.Completion,
                    process.StderrDrain!.Completion).WaitAsync(timeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // A probe that hangs is terminated and awaited cleanly rather than left running.
                await process.DisposeAsync().ConfigureAwait(false);
                cancellationToken.ThrowIfCancellationRequested();
                return [];
            }
        }

        string output;
        lock (outputGate)
        {
            output = captured.ToString();
        }

        return LlamaServerDeviceList.Parse(output);
    }

    /// <summary>
    /// Reserves a free loopback port.
    /// </summary>
    /// <remarks>
    /// There is an unavoidable race between releasing the port and the worker binding it. Letting
    /// the operating system pick, then binding immediately, keeps the window small; a fixed port
    /// range would collide between concurrently loading models instead.
    /// </remarks>
    /// <summary>
    /// Decides which llama.cpp build a worker is launched from, and why.
    /// </summary>
    /// <remarks>
    /// <para>
    /// One ordered list, most specific first, in the shape <c>StorePaths</c> uses. A nested
    /// fallback silently ranks a setting below every earlier tier, which is the one precedence
    /// defect this repository has had.
    /// </para>
    /// <list type="number">
    ///   <item><description>a directory the user pointed at, holding their own build;</description></item>
    ///   <item><description>a build the user pinned;</description></item>
    ///   <item><description>the best payload already installed;</description></item>
    ///   <item><description>the newest upstream build, fetched because nothing was installed.</description></item>
    /// </list>
    /// <para>
    /// <b>The first two are never substituted.</b> A stated build that cannot be obtained is
    /// reported as that, not quietly replaced — replacing it is
    /// <see href="https://github.com/ollama/ollama/issues/3891">ollama #3891</see>, where naming a
    /// library that does not exist skips every directory behind a <c>slog.Debug</c> and lands on
    /// the CPU with nothing said.
    /// </para>
    /// <para>
    /// <b>Tier 3 sits above tier 4 deliberately, and that is the behaviour change.</b> Asking
    /// upstream what the newest build is on every load makes the same machine run different code on
    /// different days, and couples running a model to reaching a network service — the coupling
    /// <see href="https://github.com/ollama/ollama/issues/8873">ollama #8873</see> is, where a
    /// registry incident stopped people running models already on their disks. It is also actively
    /// wrong: measured on this machine, upstream <c>b10180</c> published <b>only</b> the Windows
    /// CPU archives, so the walk fell through CUDA and Vulkan to a CPU payload and ran an RTX 4090
    /// in system memory while a working <c>b10176</c> CUDA payload sat on disk. What is installed
    /// is the lock; nothing needs to be written to make it one.
    /// </para>
    /// </remarks>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="cancellationToken">Cancels probing and installation.</param>
    /// <returns>The backend to launch from, and the reason.</returns>
    public async ValueTask<BackendSelection> SelectBackendAsync(
        IReadOnlyList<LlamaCppPayloadId> candidates,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        candidates = InstalledCandidates(candidates);

        if (_options.LocalPath is { Length: > 0 } local)
        {
            var payload = await LocalBackendBuild.ReadAsync(local, cancellationToken).ConfigureAwait(false);
            return new BackendSelection(payload, BackendOrigin.LocalBuild);
        }

        if (_options.Build is { Length: > 0 } pinned)
        {
            var payload = await SelectPayloadAsync(candidates, pinned, cancellationToken)
                .ConfigureAwait(false);

            // SelectPayloadAsync is allowed to answer with another build when nothing at the
            // requested one can be obtained. That is right when nobody asked for a build and wrong
            // when somebody did, so a pin checks the answer it got.
            if (!string.Equals(payload.Build, pinned, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"Build {pinned} is pinned but could not be obtained for this machine, and a "
                    + $"pinned build is never substituted. {payload.Build} is installed and would "
                    + $"be used if the pin were cleared: rin backend use --latest");
            }

            return new BackendSelection(payload, BackendOrigin.Pinned);
        }

        if (await FindUsableInstalledAsync(candidates, cancellationToken).ConfigureAwait(false)
            is { } installed)
        {
            return new BackendSelection(installed, BackendOrigin.Installed);
        }

        var latest = await _payloads.GetLatestBuildAsync(cancellationToken).ConfigureAwait(false);
        var fetched = await SelectPayloadAsync(candidates, latest, cancellationToken).ConfigureAwait(false);
        return new BackendSelection(fetched, BackendOrigin.Fetched);
    }

    /// <summary>
    /// Resolves which already-installed backend a load would currently select, with zero network
    /// or install side effects.
    /// </summary>
    /// <remarks>
    /// Follows the exact tier precedence of <see cref="SelectBackendAsync"/> (local build -> pinned
    /// build -> newest installed) but returns <see langword="null"/> whenever the selected tier is
    /// not yet on disk rather than querying upstream or downloading a payload. Used by inspection
    /// commands (<c>rin backend ls</c>, <c>rin doctor</c>) so read-only queries never mutate disk
    /// or touch the network.
    /// </remarks>
    internal async ValueTask<BackendSelection?> TrySelectInstalledAsync(
        IReadOnlyList<LlamaCppPayloadId> candidates,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        candidates = InstalledCandidates(candidates);

        if (_options.LocalPath is { Length: > 0 } local)
        {
            var payload = await LocalBackendBuild.ReadAsync(local, cancellationToken).ConfigureAwait(false);
            return new BackendSelection(payload, BackendOrigin.LocalBuild);
        }

        if (_options.Build is { Length: > 0 } pinned)
        {
            return await FindUsableInstalledAsync(candidates, cancellationToken, pinned).ConfigureAwait(false)
                is { } pinnedInstalled
                ? new BackendSelection(pinnedInstalled, BackendOrigin.Pinned)
                : null;
        }

        return await FindUsableInstalledAsync(candidates, cancellationToken).ConfigureAwait(false)
            is { } installed
            ? new BackendSelection(installed, BackendOrigin.Installed)
            : null;
    }

    /// <summary>
    /// Finds an installed payload that can actually see this machine's devices.
    /// </summary>
    /// <remarks>
    /// The same distinction <see cref="ProbeHardwareAsync"/> makes: a payload that installs, runs
    /// and enumerates nothing while an accelerator was detected is a rejected candidate, not proof
    /// of a CPU-only machine. When every installed payload is blind the best one is still returned,
    /// because running is better than not running and the caller reports the situation.
    /// </remarks>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="cancellationToken">Cancels probing.</param>
    /// <param name="build"></param>
    /// <returns>The payload to use, or null when none is installed.</returns>
    private async ValueTask<LlamaCppPayload?> FindUsableInstalledAsync(
        IReadOnlyList<LlamaCppPayloadId> candidates,
        CancellationToken cancellationToken,
        string? build = null)
    {
        var installed = _payloads.FindAllInstalled(candidates, build);
        if (installed.Count == 0)
        {
            return null;
        }

        if (_accelerators().Count == 0)
        {
            return installed[0];
        }

        foreach (var payload in installed)
        {
            if (!payload.Id.IsAccelerated)
            {
                // Reached only when no accelerated payload ahead of it saw anything, and a CPU
                // payload enumerating no accelerator says nothing about the machine.
                continue;
            }

            var devices = await ListDevicesAsync(payload, cancellationToken).ConfigureAwait(false);
            if (devices.Count > 0)
            {
                return payload;
            }

            RuntimeLog.PayloadSawNoDevices(
                _logger,
                payload.Id.ToString(),
                string.Join(", ", _accelerators()));
        }

        return installed[0];
    }

    /// <summary>
    /// Chooses the payload a worker will actually be launched from.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The candidate list is a preference order over what this machine <em>might</em> support, and
    /// the first entry is chosen from the presence of a driver file. When that guess is wrong the
    /// payload is not broken in any way that reports itself: it starts, and enumerates no devices.
    /// So a candidate that sees nothing while accelerators were detected is passed over, and the
    /// next one is installed and tried.
    /// </para>
    /// <para>
    /// The walk stops at the last candidate, which is always the CPU payload, and it accepts a
    /// blind payload there because a CPU payload legitimately enumerates no accelerator. It also
    /// stops immediately when no accelerator was detected at all, so a genuinely CPU-only machine
    /// pays for no probing.
    /// </para>
    /// </remarks>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="build">The build to use.</param>
    /// <param name="cancellationToken">Cancels installation and probing.</param>
    /// <returns>A payload to launch from.</returns>
    /// <remarks>
    /// Internal rather than private because its fallback decides whether the product works at all on
    /// a day when upstream tags a release before uploading its binaries, and that is not observable
    /// from the outside without launching a process.
    /// </remarks>
    internal async ValueTask<LlamaCppPayload> SelectPayloadAsync(
        IReadOnlyList<LlamaCppPayloadId> candidates,
        string build,
        CancellationToken cancellationToken)
    {
        candidates = InstalledCandidates(candidates);
        var fallback = _payloads.FindBestInstalled(candidates, build: null);
        if (await FindUsableInstalledAsync(candidates, cancellationToken, build).ConfigureAwait(false) is { } existing)
        {
            return existing;
        }

        Exception? unobtainable = null;

        if (_options.Variant is null && _payloads.FindBest(candidates, build) is null)
        {
            try
            {
                var release = await _payloads.ReadReleaseAsync(build, cancellationToken).ConfigureAwait(false);
                candidates = LlamaCppPayloadResolver.RefreshCandidates(
                    candidates,
                    release.Assets.Select(asset => LlamaCppPayloadId.TryParseAssetName(asset.Name, out _, out var id) ? id : default),
                    publishedOnly: true);
                if (candidates.Count == 0)
                {
                    unobtainable = new InvalidOperationException(
                        $"Release {build} publishes no compatible llama.cpp payload. Available: {release.DescribeAssets()}");
                }
            }
            catch (Exception failure) when (failure is HttpRequestException or InvalidOperationException)
            {
                unobtainable = failure;
            }
        }

        if (candidates.Count > 0 && _accelerators().Count == 0
            && (!candidates[^1].IsAccelerated || _options.Variant is not null))
        {
            var only = candidates[^1];
            if (_payloads.Find(only, build) is { } installed)
            {
                return installed;
            }

            try
            {
                return await _payloads.InstallAsync(only, build, _options.PayloadProgress, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is not OperationCanceledException)
            {
                unobtainable = failure;
            }
        }
        else
        {
            var detected = string.Join(", ", _accelerators().Select(a => a.ToString()));

            for (var index = 0; index < candidates.Count; index++)
            {
                LlamaCppPayload payload;

                if (_payloads.Find(candidates[index], build) is { } installed)
                {
                    payload = installed;
                }
                else
                {
                    try
                    {
                        payload = await _payloads
                            .InstallAsync(candidates[index], build, _options.PayloadProgress, cancellationToken)
                            .ConfigureAwait(false);
                    }
                    catch (Exception failure) when (failure is not OperationCanceledException)
                    {
                        // The next candidate, not the end of the road. A candidate that cannot be
                        // obtained is the same situation as one that installs and then enumerates
                        // nothing, and that case already moves on.
                        unobtainable ??= failure;
                        continue;
                    }
                }

                if (!payload.Id.IsAccelerated || _options.Variant is not null)
                {
                    return payload;
                }

                var devices = await ListDevicesAsync(payload, cancellationToken).ConfigureAwait(false);
                if (devices.Count > 0)
                {
                    return payload;
                }

                // The one place this distinction is visible. A payload that installs, runs and
                // enumerates nothing on a machine where an accelerator WAS detected means a driver
                // too old for the build it was given — measured on a Quadro P620 with driver 516.40
                // and the CUDA 13.3 payload, which reported an empty device list with no error while
                // the Vulkan payload saw the card. Silently falling through is Foundry Local #792.
                RuntimeLog.PayloadSawNoDevices(_logger, candidates[index].ToString(), detected);
            }
        }

        // Nothing could be obtained at the requested build. An older payload that is already on this
        // machine is a worse answer than the newest one, and an enormously better answer than no
        // inference at all — which is what an upstream release carrying no assets used to mean, with
        // two perfectly good payloads sitting on disk.
        if (fallback is not null)
        {
            RuntimeLog.PayloadFallback(_logger, fallback.Build, build, Describe(unobtainable));
            return fallback;
        }

        throw unobtainable
            ?? new InvalidOperationException("No llama.cpp payload could be selected.");
    }

    private static string Describe(Exception? failure) => failure?.Message ?? "no candidate was available";

    private IReadOnlyList<LlamaCppPayloadId> InstalledCandidates(IReadOnlyList<LlamaCppPayloadId> candidates) =>
        _options.Variant is not null || _options.LocalPath is not null
            ? candidates
            : LlamaCppPayloadResolver.RefreshCandidates(candidates, _payloads.ListInstalledIds());

    private async Task WaitForInitializedAsync(
        HttpClient http,
        SupervisedChildProcess process,
        ModelLoadOptions options,
        LlamaServerMemoryReport memory,
        CancellationToken cancellationToken)
    {
        using var deadlineCts = new CancellationTokenSource(_options.ReadyTimeout, _timeProvider);
        using var startup = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, deadlineCts.Token);

        try
        {
            await WorkerReadiness.WaitAsync(
                process,
                "Worker",
                _options.ReadyTimeout,
                async ct =>
                {
                    try
                    {
                        using var response = await http.GetAsync(new Uri("health", UriKind.Relative), ct)
                            .ConfigureAwait(false);

                        // 503 means the model is still loading, which is expected and not a failure;
                        // only a 200 means the worker can serve.
                        return response.IsSuccessStatusCode;
                    }
                    catch (HttpRequestException)
                    {
                        // Not listening yet.
                        return false;
                    }
                },
                _timeProvider,
                startup.Token).ConfigureAwait(false);

            if (options.Speculation is not null)
            {
                await LlamaServerCapabilities.VerifySpeculationAsync(http, startup.Token).ConfigureAwait(false);
            }

            if (options.MoeExpertCache is not null)
            {
                await VerifyMoeCacheOrExitAsync(process, memory, startup.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && deadlineCts.IsCancellationRequested)
        {
            throw new TimeoutException($"Worker did not finish initialization within {_options.ReadyTimeout}.");
        }
    }

    private static async Task VerifyMoeCacheOrExitAsync(
        SupervisedChildProcess process,
        LlamaServerMemoryReport memory,
        CancellationToken cancellationToken)
    {
        var exitTask = process.WaitForExitAsync(CancellationToken.None);
        var verifyTask = memory.VerifyMoeCacheAsync(cancellationToken);

        var completed = await Task.WhenAny(verifyTask, exitTask).ConfigureAwait(false);
        if (completed == verifyTask)
        {
            await verifyTask.ConfigureAwait(false);
            return;
        }

        // The process exited while we were waiting for the MoE allocation confirmation.
        // Give stderr/stdout drains a chance to finish observing any trailing lines before failing.
        if (process.StderrDrain is not null)
        {
            await process.StderrDrain.Completion.WaitAsync(cancellationToken).ConfigureAwait(false);
        }

        if (process.StdoutDrain is not null)
        {
            await process.StdoutDrain.Completion.WaitAsync(cancellationToken).ConfigureAwait(false);
        }

        if (verifyTask.IsCompleted)
        {
            await verifyTask.ConfigureAwait(false);
            return;
        }

        var code = await exitTask.ConfigureAwait(false);
        throw new InvalidOperationException($"Worker exited with code {code} before confirming MoE expert cache allocation.");
    }
}
