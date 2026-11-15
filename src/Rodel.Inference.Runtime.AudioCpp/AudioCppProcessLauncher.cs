// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.ComponentModel;
using System.Diagnostics;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;

namespace Rodel.Inference.Runtime.AudioCpp;

internal sealed class AudioCppProcessLauncher(
    TimeSpan readyTimeout,
    ILogger logger) : IAudioCppWorkerLauncher
{
    public async ValueTask<IInferenceWorker> LaunchAsync(
        AudioCppPayload payload,
        AudioCppModelDescriptor descriptor,
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        var port = LoopbackPort.Reserve();
        var workerModelId = Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(32));
        var workingDirectory = Path.Combine(
            Path.GetTempPath(),
            "rin-audio-worker-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDirectory);

        var configPath = Path.Combine(workingDirectory, "server.json");
        var config = new AudioCppServerConfig
        {
            Port = port,
            Backend = payload.Variant is AudioCppVariant.Cuda ? "cuda" : "cpu",
            Threads = payload.Variant is AudioCppVariant.Cpu ? Math.Max(1, Environment.ProcessorCount) : 1,
            Models =
            [
                new AudioCppServerModelConfig
                {
                    Id = workerModelId,
                    Family = descriptor.Family,
                    Path = descriptor.LoadPath,
                    Task = descriptor.Task,
                },
            ],
        };

        await using (var file = new FileStream(configPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
        {
            await JsonSerializer
                .SerializeAsync(file, config, AudioCppJsonContext.Default.AudioCppServerConfig, cancellationToken)
                .ConfigureAwait(false);
        }

        var startInfo = new ProcessStartInfo
        {
            FileName = payload.ServerPath,
            WorkingDirectory = payload.Directory,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        startInfo.ArgumentList.Add("--config");
        startInfo.ArgumentList.Add(configPath);

        var process = new Process { StartInfo = startInfo, EnableRaisingEvents = true };
        ProcessJob? job = null;
        HttpClient? http = null;
        AudioCppLogTail? stderr = null;
        Task? stdoutDrain = null;
        Task? stderrDrain = null;
        var transferred = false;

        try
        {
            if (!process.Start())
            {
                throw new InvalidOperationException("Could not start audiocpp_server.");
            }

            var stdout = new AudioCppLogTail();
            stderr = new AudioCppLogTail();
            stdoutDrain = stdout.DrainAsync(process.StandardOutput);
            stderrDrain = stderr.DrainAsync(process.StandardError);

            var (createdJob, jobFailure) = ProcessJob.Create();
            job = createdJob;
            jobFailure ??= job?.Assign(process.Handle);
            if (jobFailure is { Length: > 0 })
            {
                AudioCppRuntimeLog.JobAssignmentFailed(logger, process.Id, jobFailure);
            }

            http = CreateHttpClient(port);
            await WaitForReadyAsync(
                    http,
                    process,
                    config.Backend,
                    workerModelId,
                    readyTimeout,
                    cancellationToken)
                .ConfigureAwait(false);

            transferred = true;
            return new AudioCppWorker(
                model,
                options,
                descriptor,
                workerModelId,
                process,
                job,
                http,
                workingDirectory,
                stdout,
                stderr,
                stdoutDrain,
                stderrDrain,
                logger);
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or IOException
            or HttpRequestException
            or JsonException
            or TimeoutException
            or Win32Exception)
        {
            var detail = stderr?.Snapshot();
            throw new InvalidOperationException(
                string.IsNullOrWhiteSpace(detail)
                    ? failure.Message
                    : $"{failure.Message} audio.cpp: {detail}",
                failure);
        }
        finally
        {
            if (!transferred)
            {
                await DiscardAsync(process, job, http, stdoutDrain, stderrDrain, workingDirectory)
                    .ConfigureAwait(false);
            }
        }
    }

    private static HttpClient CreateHttpClient(int port)
    {
        var handler = new SocketsHttpHandler { UseProxy = false };
        return new HttpClient(handler)
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}/"),
            Timeout = Timeout.InfiniteTimeSpan,
        };
    }

    private static async Task WaitForReadyAsync(
        HttpClient http,
        Process process,
        string backend,
        string workerModelId,
        TimeSpan readyTimeout,
        CancellationToken cancellationToken)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(readyTimeout);

        try
        {
            while (true)
            {
                timeout.Token.ThrowIfCancellationRequested();
                if (process.HasExited)
                {
                    throw new InvalidOperationException(
                        $"audiocpp_server exited with code {process.ExitCode} before becoming ready.");
                }

                try
                {
                    using var response = await http.GetAsync("health", timeout.Token).ConfigureAwait(false);
                    if (response.IsSuccessStatusCode)
                    {
                        var health = await response.Content
                            .ReadFromJsonAsync(AudioCppJsonContext.Default.AudioCppHealthDto, timeout.Token)
                            .ConfigureAwait(false);
                        if (health is { Status: "ok", Models: 1 }
                            && string.Equals(health.Backend, backend, StringComparison.Ordinal))
                        {
                            using var modelsResponse = await http
                                .GetAsync("v1/models", timeout.Token)
                                .ConfigureAwait(false);
                            if (modelsResponse.IsSuccessStatusCode)
                            {
                                var models = await modelsResponse.Content
                                    .ReadFromJsonAsync(AudioCppJsonContext.Default.AudioCppModelsDto, timeout.Token)
                                    .ConfigureAwait(false);
                                if (models?.Data is [{ Id: { } id }]
                                    && string.Equals(id, workerModelId, StringComparison.Ordinal))
                                {
                                    return;
                                }
                            }
                        }
                    }
                }
                catch (HttpRequestException)
                {
                }

                await Task.Delay(TimeSpan.FromMilliseconds(100), timeout.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            throw new TimeoutException($"audio.cpp worker did not become ready within {readyTimeout}.");
        }
    }

    private static async Task DiscardAsync(
        Process process,
        ProcessJob? job,
        HttpClient? http,
        Task? stdoutDrain,
        Task? stderrDrain,
        string workingDirectory)
    {
        try
        {
            if (process.Id != 0 && !process.HasExited)
            {
                process.Kill(entireProcessTree: true);
                await process.WaitForExitAsync().ConfigureAwait(false);
            }
        }
        catch (InvalidOperationException)
        {
        }

        if (stdoutDrain is not null)
        {
            await stdoutDrain.ConfigureAwait(false);
        }

        if (stderrDrain is not null)
        {
            await stderrDrain.ConfigureAwait(false);
        }

        http?.Dispose();
        job?.Dispose();
        process.Dispose();
        TryDelete(workingDirectory);
    }

    internal static void TryDelete(string directory)
    {
        try
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }
}

internal sealed class AudioCppLogTail
{
    private const int Capacity = 32;
    private readonly Queue<string> _lines = new(Capacity);
    private readonly Lock _sync = new();

    internal async Task DrainAsync(StreamReader reader)
    {
        string? line;
        while ((line = await reader.ReadLineAsync().ConfigureAwait(false)) is not null)
        {
            lock (_sync)
            {
                if (_lines.Count == Capacity)
                {
                    _lines.Dequeue();
                }

                _lines.Enqueue(line);
            }
        }
    }

    internal string Snapshot()
    {
        lock (_sync)
        {
            return string.Join(" | ", _lines);
        }
    }
}
