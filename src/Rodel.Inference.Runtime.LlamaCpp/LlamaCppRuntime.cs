using System.Diagnostics;
using System.Net.Http.Headers;
using System.Net.Sockets;

using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>Settings for the llama.cpp backend.</summary>
public sealed class LlamaCppRuntimeOptions
{
    /// <summary>Where downloaded payloads are installed.</summary>
    public required string PayloadRootPath { get; init; }

    /// <summary>The upstream build to use. Null selects the newest at first use.</summary>
    public string? Build { get; init; }

    /// <summary>How long to wait for a launched worker to report ready.</summary>
    public TimeSpan ReadyTimeout { get; init; } = TimeSpan.FromMinutes(10);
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
    {
        ArgumentNullException.ThrowIfNull(payloads);
        ArgumentNullException.ThrowIfNull(options);
        _payloads = payloads;
        _options = options;
        // No proxy: this client only ever talks to a worker on 127.0.0.1, and .NET's environment
        // proxy has no implicit loopback exemption — with HTTP_PROXY or ALL_PROXY set it would
        // route the worker conversation through a corporate proxy and stop inference outright.
        // Written here rather than taken from Core because this project depends only on
        // Abstractions; the reasoning lives in LoopbackHttp.
        _clientFactory = clientFactory ?? (() => new HttpClient(new HttpClientHandler { UseProxy = false }));
        _accelerators = accelerators ?? AcceleratorProbe.Detect;
        _logger = logger ?? NullLogger.Instance;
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
        var candidates = LlamaCppPayloadResolver.Resolve(
            accelerators,
            architecture: AcceleratorProbe.ProcessArchitecture);

        var (totalMemory, freeMemory) = ReadSystemMemory();
        var installed = _payloads.FindAllInstalled(candidates, _options.Build);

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
    /// Reads host memory, which bounds what a partial offload can spill.
    /// </summary>
    /// <remarks>
    /// The runtime's own view is used rather than a platform API, so this stays portable and
    /// allocation-free. It reflects any container or job-object limit the process is under, which is
    /// the number that actually applies.
    /// </remarks>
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

        var build = _options.Build
            ?? await _payloads.GetLatestBuildAsync(cancellationToken).ConfigureAwait(false);

        var candidates = LlamaCppPayloadResolver.Resolve(
            _accelerators(),
            architecture: AcceleratorProbe.ProcessArchitecture);

        LlamaCppPayload payload;
        try
        {
            payload = await SelectPayloadAsync(candidates, build, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            // Logged here as well as reported to the caller. Everything up to this point happens
            // before there is a process to name, so a failure choosing or fetching the payload would
            // otherwise leave the backend's own log completely silent about a load that failed.
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);
            throw;
        }

        var port = ReservePort();

        // A fresh token per launch, so a worker that outlives its supervisor cannot be driven by
        // anything that saw an older one.
        var apiKey = Guid.NewGuid().ToString("N");
        var arguments = LlamaServerArguments.Build(
            artifacts.ModelPath,
            port,
            apiKey,
            options,
            artifacts.ProjectorPath);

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

        // Inside the guard, not before it. A Win32Exception here — the executable removed by an
        // anti-virus product, or a directory the service account cannot read — is as much a failed
        // worker start as a readiness timeout, and it used to fall between the payload-selection
        // guard above and the readiness guard below, leaving the backend's log with a "launching"
        // line and nothing after it.
        Process process;
        try
        {
            process = Process.Start(startInfo)
                ?? throw new InvalidOperationException($"Could not start '{payload.ServerPath}'.");
        }
        catch (Exception failure)
        {
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);
            throw;
        }

        var (job, jobFailure) = ProcessJob.Create();
        jobFailure ??= job?.Assign(process.Handle);

        if (jobFailure is { Length: > 0 })
        {
            RuntimeLog.WorkerNotSupervised(_logger, process.Id, jobFailure);
        }

        // Both pipes are drained: llama-server writes progress and diagnostics to stderr, and a
        // full pipe buffer would block the worker rather than merely losing the output. The lines
        // are parsed on the way past, which is what turns the pre-load estimate into a measurement.
        var memory = new LlamaServerMemoryReport();
        _ = DrainAsync(process.StandardError, memory);
        _ = DrainAsync(process.StandardOutput, memory);

        var http = _clientFactory();
        http.BaseAddress = new Uri($"http://127.0.0.1:{port}/");
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        http.Timeout = Timeout.InfiniteTimeSpan;

        var started = System.Diagnostics.Stopwatch.GetTimestamp();

        try
        {
            await WaitForReadyAsync(http, process, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure)
        {
            RuntimeLog.WorkerLaunchFailed(_logger, model.Name, failure);

            // A worker that never became ready must not be left running; it is holding whatever it
            // managed to allocate.
            try
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                }
            }
            catch (InvalidOperationException)
            {
                // Already gone.
            }

            process.Dispose();
            http.Dispose();
            job?.Dispose();
            throw;
        }

        var elapsed = (long)System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        RuntimeLog.WorkerReady(_logger, process.Id, model.Name, elapsed);

        return new LlamaServerWorker(model, options, process, http, http.BaseAddress, job, memory);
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

        using var process = Process.Start(startInfo);
        if (process is null)
        {
            return [];
        }

        // Reported, not discarded. The same rule the inference worker follows: a probe that escapes
        // its job survives an abnormal exit of this process, and a failure nobody is told about is
        // indistinguishable from a guarantee that held.
        var (job, jobFailure) = ProcessJob.Create();
        using var scopedJob = job;
        jobFailure ??= scopedJob?.Assign(process.Handle);

        if (jobFailure is { Length: > 0 })
        {
            RuntimeLog.WorkerNotSupervised(_logger, process.Id, jobFailure);
        }

        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(ProbeTimeout);

        var stdout = process.StandardOutput.ReadToEndAsync(timeout.Token);
        var stderr = process.StandardError.ReadToEndAsync(timeout.Token);

        try
        {
            await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
            return LlamaServerDeviceList.Parse(
                await stdout.ConfigureAwait(false) + await stderr.ConfigureAwait(false));
        }
        catch (OperationCanceledException)
        {
            // A probe that hangs is reported as "no devices" rather than stalling every caller
            // behind it. A driver that wedges on enumeration is a real failure mode, and it must not
            // become the control plane's failure mode.
            try
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                }
            }
            catch (InvalidOperationException)
            {
                // Already gone.
            }

            cancellationToken.ThrowIfCancellationRequested();
            return [];
        }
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
        Exception? unobtainable = null;

        if (_accelerators().Count == 0)
        {
            var only = candidates[^1];
            if (_payloads.Find(only, build) is { } installed)
            {
                return installed;
            }

            try
            {
                return await _payloads.InstallAsync(only, build, null, cancellationToken).ConfigureAwait(false);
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
                            .InstallAsync(candidates[index], build, null, cancellationToken)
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

                if (index == candidates.Count - 1)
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
        if (_payloads.FindBestInstalled(candidates, build: null) is { } fallback)
        {
            RuntimeLog.PayloadFallback(_logger, fallback.Build, build, Describe(unobtainable));
            return fallback;
        }

        throw unobtainable
            ?? new InvalidOperationException("No llama.cpp payload could be selected.");
    }

    private static string Describe(Exception? failure) => failure?.Message ?? "no candidate was available";

    private static int ReservePort()
    {
        using var listener = new TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        var port = ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    private async Task WaitForReadyAsync(HttpClient http, Process process, CancellationToken cancellationToken)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(_options.ReadyTimeout);

        while (!timeout.IsCancellationRequested)
        {
            if (process.HasExited)
            {
                throw new InvalidOperationException(
                    $"Worker exited with code {process.ExitCode} before becoming ready.");
            }

            try
            {
                using var response = await http.GetAsync(new Uri("health", UriKind.Relative), timeout.Token)
                    .ConfigureAwait(false);

                // 503 means the model is still loading, which is expected and not a failure; only a
                // 200 means the worker can serve.
                if (response.IsSuccessStatusCode)
                {
                    return;
                }
            }
            catch (HttpRequestException)
            {
                // Not listening yet.
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                break;
            }

            await Task.Delay(TimeSpan.FromMilliseconds(200), timeout.Token).ConfigureAwait(false);
        }

        cancellationToken.ThrowIfCancellationRequested();
        throw new TimeoutException($"Worker did not become ready within {_options.ReadyTimeout}.");
    }

    private static async Task DrainAsync(StreamReader reader, LlamaServerMemoryReport memory)
    {
        try
        {
            while (await reader.ReadLineAsync().ConfigureAwait(false) is { } line)
            {
                memory.Observe(line);
            }
        }
        catch (IOException)
        {
            // The pipe closed with the process.
        }
    }
}
