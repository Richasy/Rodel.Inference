// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference;

/// <summary>
/// Hosts the control plane inside the calling process.
/// </summary>
/// <remarks>
/// <para>
/// "Embedded" is about where the <em>scheduling</em> lives. Inference still runs in a separate
/// worker process, and that is not an implementation detail to be optimised away later: an access
/// violation, a native assertion or a driver fault inside an inference kernel would otherwise take
/// the host application down with it. See ADR 0001 D2.
/// </para>
/// <para>
/// The scheduler is driven directly rather than through a loopback HTTP server started in-process.
/// Serialising a request only to parse it again in the same process buys nothing, and the real
/// objection is not the cost: a listening socket inside an application is reachable by anything else
/// on the machine, and it would race the real daemon for the same port. The two modes are kept
/// consistent instead by both producing the canonical event stream and sharing every layer above it.
/// </para>
/// </remarks>
internal sealed class EmbeddedSession : IInferenceSession
{
    private readonly HttpClient _http;
    private readonly ModelStore _store;
    private readonly ModelScheduler _scheduler;
    private readonly ConcurrentDictionary<string, (LocatedModel Model, ModelLoadOptions Options)> _localModels = new(StringComparer.Ordinal);

    internal EmbeddedSession(HttpClient http, ModelStore store, ModelScheduler scheduler)
    {
        _http = http;
        _store = store;
        _scheduler = scheduler;
    }

    /// <inheritdoc />
    public Uri? Endpoint => null;

    /// <summary>Builds the object graph an in-process engine needs.</summary>
    /// <param name="cancellationToken">Cancels reading the configuration file.</param>
    /// <returns>The session.</returns>
    /// <remarks>
    /// The store is located exactly the way the daemon and the CLI locate it, with no override on
    /// this API. An override could only ever apply in Embedded mode — a service owns its own store —
    /// and a setting honoured in one mode and silently ignored in the other is worse than not having
    /// one. An application that needs a different store sets <c>RODEL_INFERENCE_MODELS</c>, which
    /// every part of this project already reads.
    /// </remarks>
    public static async ValueTask<EmbeddedSession> CreateAsync(CancellationToken cancellationToken = default)
    {
        var configuration = await StorePaths
            .LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var paths = StorePaths.Resolve(configuration: configuration);

        // Only ever used to fetch a backend payload that is not installed yet, which is why the
        // timeout is measured in minutes. It is not the inference path.
        var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");

        var runtime = new LlamaCppRuntime(
            new LlamaCppPayloadStore(http, paths.LlamaCppPayloads),
            new LlamaCppRuntimeOptions
            {
                PayloadRootPath = paths.LlamaCppPayloads,
                Build = string.IsNullOrWhiteSpace(configuration?.LlamaCppBuild)
                    ? null
                    : configuration.LlamaCppBuild.Trim(),
                LocalPath = string.IsNullOrWhiteSpace(configuration?.LlamaCppPath)
                    ? null
                    : configuration.LlamaCppPath.Trim(),
                Variant = string.IsNullOrWhiteSpace(configuration?.LlamaCppVariant)
                    ? null
                    : configuration.LlamaCppVariant.Trim(),
            });

        // The ONNX backend, driven by the standalone rin-onnx-worker packed under the package's
        // runtimes/<rid>/native/. A consumer's own process cannot host the worker, so it never
        // self-relaunches; a missing worker fails at load naming the file to find, not by launching
        // the consumer's application.
        var onnx = new OnnxGenAiRuntime(
            new OnnxGenAiPayloadStore(http, paths.OnnxPayloads),
            new OnnxGenAiRuntimeOptions
            {
                Launch = OnnxGenAiWorkerLocator.ResolveConsumerLaunch(),
            });

        var audio = new AudioCppRuntime(
            new AudioCppPayloadStore(http, paths.AudioCppPayloads),
            new AudioCppRuntimeOptions());

        var scheduler = new ModelScheduler(new Dictionary<ModelArtifactFormat, IInferenceRuntime>
        {
            [ModelArtifactFormat.Gguf] = runtime,
            [ModelArtifactFormat.OnnxGenAiDirectory] = onnx,
            [ModelArtifactFormat.AudioCppDirectory] = audio,
        });

        return new EmbeddedSession(http, new ModelStore(paths.Models.Path), scheduler);
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default)
    {
        var models = new List<string>();
        foreach (var reference in _store.List())
        {
            if (await _store.ReadAsync(reference, cancellationToken).ConfigureAwait(false) is { IsDraft: false })
                models.Add(reference.ToString());
        }

        return models;
    }

    /// <summary>Binds caller-owned files to this engine without changing its shared model store.</summary>
    /// <param name="artifacts">Absolute local GGUF artifact paths.</param>
    /// <param name="options">Explicit caller load settings, not sampling parameters.</param>
    /// <param name="cancellationToken">Cancels file identity resolution.</param>
    /// <returns>An engine-local key retaining the exact artifact identity for this client.</returns>
    public async ValueTask<string> RegisterLocalModelAsync(
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        var model = await LocalModelFiles.ResolveAsync(artifacts, cancellationToken).ConfigureAwait(false);
        var (Artifacts, Options) = await DraftModelResolver.ResolveAsync(_store, model.Artifacts, options, cancellationToken).ConfigureAwait(false);
        return Register(model with { Artifacts = Artifacts }, Options);
    }

    /// <summary>Binds stored weights with explicit per-client load options without changing shared configuration.</summary>
    /// <param name="model">An available model reference.</param>
    /// <param name="options">Caller-supplied worker load settings.</param>
    /// <param name="cancellationToken">Cancels locating the stored model.</param>
    /// <returns>The engine-local binding key.</returns>
    public async ValueTask<string> RegisterModelAsync(string model, ModelLoadOptions options, CancellationToken cancellationToken)
    {
        var located = await LocateAsync(model, cancellationToken).ConfigureAwait(false);
        var (Artifacts, Options) = await DraftModelResolver.ResolveAsync(_store, located.Artifacts, options, cancellationToken).ConfigureAwait(false);
        return Register(located with { Artifacts = Artifacts }, Options);
    }

    private string Register(LocatedModel model, ModelLoadOptions options)
    {
        var captured = options with { DeviceIds = [.. options.DeviceIds] };
        var optionsHash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(
            JsonSerializer.Serialize(captured, ModelLoadJsonContext.Default.ModelLoadOptions))));
        var key = $"bound:{model.Id}@{optionsHash}:{model.Artifacts.ProjectorPath}";
        _localModels[key] = (model, captured);
        return key;
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var located = await LocateAsync(model, cancellationToken).ConfigureAwait(false);

        // Held for the whole response. Releasing it once generation started is what would let the
        // scheduler evict the worker out from under a stream that is still being read.
        using var lease = await _scheduler
            .AcquireAsync(located.Id, located.Artifacts,
                _localModels.TryGetValue(model, out var binding) ? binding.Options : new ModelLoadOptions(), cancellationToken)
            .ConfigureAwait(false);

        var events = lease.Worker.InferAsync(request, cancellationToken);
        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            yield return evt;
        }
    }

    /// <inheritdoc />
    public async ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        var located = await LocateAsync(model, cancellationToken).ConfigureAwait(false);

        // A separate worker from the chat one even for the same model: the backend is launched with
        // a flag that restricts the process to embeddings. See ADR 0006.
        using var lease = await _scheduler
            .AcquireAsync(
                located.Id,
                located.Artifacts,
                new ModelLoadOptions { Purpose = WorkerPurpose.Embed },
                cancellationToken)
            .ConfigureAwait(false);

        return await lease.Worker.EmbedAsync(request, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        string model,
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var located = await LocateAsync(model, cancellationToken).ConfigureAwait(false);

        ValidateSpeechRequest(request, located.Artifacts);

        using var lease = await _scheduler
            .AcquireAsync(
                located.Id,
                located.Artifacts,
                new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
                cancellationToken)
            .ConfigureAwait(false);

        return await lease.Worker.SynthesizeAsync(request, cancellationToken).ConfigureAwait(false);
    }

    internal static void ValidateSpeechRequest(
        SpeechSynthesisRequest request,
        ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(artifacts);

        string? rejection;
        try
        {
            rejection = AudioCppSpeechRequestPolicy.ValidateForModel(request, artifacts);
        }
        catch (Exception failure) when (failure is InvalidDataException
            or IOException
            or UnauthorizedAccessException)
        {
            throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.ModelLoadFailed,
                failure.Message));
        }

        if (rejection is not null)
        {
            throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.InvalidRequest,
                rejection));
        }
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        // The scheduler owns worker process trees, so this is what stops several gigabytes of device
        // memory outliving the application that asked for it.
        await _scheduler.DisposeAsync().ConfigureAwait(false);
        _http.Dispose();
    }

    private async ValueTask<LocatedModel> LocateAsync(string model, CancellationToken cancellationToken)
        => _localModels.TryGetValue(model, out var local) ? local.Model
            : await ModelLocator.LocateAsync(_store, model, cancellationToken).ConfigureAwait(false)
            ?? throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.ModelNotFound,
                $"'{model}' is not in the store. {ModelLocator.DescribeHowToGet(model)}"));
}

[JsonSerializable(typeof(ModelLoadOptions))]
internal sealed partial class ModelLoadJsonContext : JsonSerializerContext;
