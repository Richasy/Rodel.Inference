using System.Diagnostics;
using System.Net.Http.Headers;
using System.Net.Sockets;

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
    private readonly LlamaCppPayloadStore _payloads;
    private readonly LlamaCppRuntimeOptions _options;
    private readonly Func<HttpClient> _clientFactory;

    /// <summary>Creates the runtime.</summary>
    /// <param name="payloads">Where payloads are installed.</param>
    /// <param name="options">Backend settings.</param>
    /// <param name="clientFactory">Creates clients for talking to workers.</param>
    public LlamaCppRuntime(
        LlamaCppPayloadStore payloads,
        LlamaCppRuntimeOptions options,
        Func<HttpClient>? clientFactory = null)
    {
        ArgumentNullException.ThrowIfNull(payloads);
        ArgumentNullException.ThrowIfNull(options);
        _payloads = payloads;
        _options = options;
        _clientFactory = clientFactory ?? (() => new HttpClient());
    }

    /// <inheritdoc />
    public string Id => "llama.cpp";

    /// <inheritdoc />
    public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
    {
        // Device enumeration lands with the scheduler, which is the only component that needs it.
        // Until then the CPU profile is reported honestly rather than guessed at.
        var profile = new HardwareProfile(
            [],
            0,
            0,
            LlamaCppPayloadId.Cpu(OperatingSystem.IsWindows() ? "win" : "ubuntu", "x64").ToString());

        return ValueTask.FromResult<HardwareProfile?>(profile);
    }

    /// <inheritdoc />
    public ValueTask<ModelInfo> InspectModelAsync(
        string modelPath,
        CancellationToken cancellationToken = default) =>
        throw new NotImplementedException("GGUF metadata parsing lands with the scheduler.");

    /// <inheritdoc />
    public MemoryEstimate EstimateMemory(
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware) =>
        throw new NotImplementedException("Memory estimation lands with the scheduler.");

    /// <inheritdoc />
    public async ValueTask<IInferenceWorker> StartWorkerAsync(
        ModelId model,
        string modelPath,
        ModelLoadOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(options);

        var build = _options.Build
            ?? await _payloads.GetLatestBuildAsync(cancellationToken).ConfigureAwait(false);

        var candidates = LlamaCppPayloadResolver.Resolve([]);
        var payload = _payloads.FindBest(candidates, build)
            ?? await _payloads.InstallAsync(candidates[^1], build, null, cancellationToken).ConfigureAwait(false);

        var port = ReservePort();

        // A fresh token per launch, so a worker that outlives its supervisor cannot be driven by
        // anything that saw an older one.
        var apiKey = Guid.NewGuid().ToString("N");
        var arguments = LlamaServerArguments.Build(modelPath, port, apiKey, options);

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

        var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Could not start '{payload.ServerPath}'.");

        var job = ProcessJob.Create();
        job?.Assign(process.Handle);

        // Both pipes are drained: llama-server writes progress and diagnostics to stderr, and a
        // full pipe buffer would block the worker rather than merely losing the output.
        _ = DrainAsync(process.StandardError);
        _ = DrainAsync(process.StandardOutput);

        var http = _clientFactory();
        http.BaseAddress = new Uri($"http://127.0.0.1:{port}/");
        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        http.Timeout = Timeout.InfiniteTimeSpan;

        try
        {
            await WaitForReadyAsync(http, process, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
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

        return new LlamaServerWorker(model, options, process, http, http.BaseAddress, job);
    }

    /// <summary>
    /// Reserves a free loopback port.
    /// </summary>
    /// <remarks>
    /// There is an unavoidable race between releasing the port and the worker binding it. Letting
    /// the operating system pick, then binding immediately, keeps the window small; a fixed port
    /// range would collide between concurrently loading models instead.
    /// </remarks>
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

    private static async Task DrainAsync(StreamReader reader)
    {
        try
        {
            while (await reader.ReadLineAsync().ConfigureAwait(false) is not null)
            {
                // Discarded for now; the scheduler will parse these lines for memory accounting.
            }
        }
        catch (IOException)
        {
            // The pipe closed with the process.
        }
    }
}
