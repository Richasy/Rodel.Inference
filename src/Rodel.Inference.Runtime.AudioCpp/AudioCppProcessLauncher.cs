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
    ILogger logger,
    TimeProvider timeProvider) : IAudioCppWorkerLauncher
{
    private readonly TimeProvider _time = timeProvider;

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

        SupervisedChildProcess? process = null;
        HttpClient? http = null;
        var transferred = false;

        // Establish temp-dir ownership BEFORE the first filesystem operation so any failure or
        // cancellation during directory creation, server.json writing, spawn, or readiness always
        // removes the directory.
        try
        {
            Directory.CreateDirectory(workingDirectory);

            var configPath = Path.Combine(workingDirectory, "server.json");
            var config = new AudioCppServerConfig
            {
                Port = port,
                Backend = payload.Variant switch
                {
                    AudioCppVariant.Cuda => "cuda",
                    AudioCppVariant.Vulkan => "vulkan",
                    _ => "cpu",
                },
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

            process = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = true,
                    DrainStandardError = true,
                    StdoutTail = new DiagnosticTail(),
                    StderrTail = new DiagnosticTail(),
                });

            http = WorkerLoopbackHttp.Create(port);
            await WaitForReadyAsync(
                    http,
                    process,
                    config.Backend,
                    workerModelId,
                    readyTimeout,
                    _time,
                    cancellationToken)
                .ConfigureAwait(false);

            transferred = true;
            return new AudioCppWorker(
                model,
                options,
                descriptor,
                workerModelId,
                new SupervisedAudioCppWorkerProcess(process),
                http,
                workingDirectory,
                logger,
                AudioCppWorker.DefaultMaxResponseBytes,
                _time);
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or IOException
            or HttpRequestException
            or JsonException
            or TimeoutException
            or Win32Exception)
        {
            var detail = process?.StderrTail?.Snapshot();
            if (string.IsNullOrWhiteSpace(detail))
            {
                detail = process?.StdoutTail?.Snapshot();
            }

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
                await DiscardAsync(process, http, workingDirectory, logger).ConfigureAwait(false);
            }
        }
    }

    internal static ValueTask WaitForReadyAsync(
        HttpClient http,
        SupervisedChildProcess process,
        string backend,
        string workerModelId,
        TimeSpan readyTimeout,
        TimeProvider timeProvider,
        CancellationToken cancellationToken) =>
        WorkerReadiness.WaitAsync(
            process,
            "audiocpp_server",
            readyTimeout,
            token => ProbeReadyAsync(http, backend, workerModelId, token),
            timeProvider,
            cancellationToken);

    internal static async ValueTask<bool> ProbeReadyAsync(
        HttpClient http,
        string backend,
        string workerModelId,
        CancellationToken cancellationToken)
    {
        try
        {
            using var response = await http.GetAsync("health", cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                return false;
            }

            var health = await response.Content
                .ReadFromJsonAsync(AudioCppJsonContext.Default.AudioCppHealthDto, cancellationToken)
                .ConfigureAwait(false);
            if (health is not { Status: "ok", Models: 1 }
                || !string.Equals(health.Backend, backend, StringComparison.Ordinal))
            {
                return false;
            }

            using var modelsResponse = await http
                .GetAsync("v1/models", cancellationToken)
                .ConfigureAwait(false);
            if (!modelsResponse.IsSuccessStatusCode)
            {
                return false;
            }

            var models = await modelsResponse.Content
                .ReadFromJsonAsync(AudioCppJsonContext.Default.AudioCppModelsDto, cancellationToken)
                .ConfigureAwait(false);
            return models?.Data is [{ Id: { } id }]
                && string.Equals(id, workerModelId, StringComparison.Ordinal);
        }
        catch (HttpRequestException)
        {
            return false;
        }
    }

    private static async Task DiscardAsync(
        SupervisedChildProcess? process,
        HttpClient? http,
        string workingDirectory,
        ILogger logger)
    {
        if (process is not null)
        {
            await process.DisposeAsync().ConfigureAwait(false);
        }

        http?.Dispose();
        TryDelete(workingDirectory, logger);
    }

    internal static void TryDelete(string directory, ILogger logger)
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
            // Log structured failure type/HResult without path or audio content.
            AudioCppRuntimeLog.WorkingDirectoryCleanupFailed(logger, failure.GetType().Name, failure.HResult);
        }
    }
}
