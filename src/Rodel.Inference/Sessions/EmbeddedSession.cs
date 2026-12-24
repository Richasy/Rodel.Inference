// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;
using System.Runtime.CompilerServices;

namespace Rodel.Inference;

/// <summary>
/// Immutable client-owned binding carrying resolved artifacts, load settings, and optional profile
/// for an embedded chat client without retaining per-client state on <see cref="EmbeddedSession"/>.
/// </summary>
internal sealed record EmbeddedModelBinding(
    LocatedModel Model,
    ModelLoadOptions Options,
    InferenceProfile? Profile,
    string DisplayModel);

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
/// Target resolution, profile application, and worker-purpose validation share
/// <see cref="TargetLocator"/> and <see cref="InferenceTarget"/> with the HTTP daemon so both modes
/// enforce identical rules.
/// </para>
/// </remarks>
internal sealed class EmbeddedSession : IInferenceSession
{
    private readonly HttpClient _http;
    private readonly ModelStore _store;
    private readonly ProfileStore _profiles;
    private readonly ModelScheduler _scheduler;

    internal EmbeddedSession(HttpClient http, ModelStore store, ModelScheduler scheduler)
        : this(http, store, new ProfileStore(store.Layout.RootPath), scheduler)
    {
    }

    internal EmbeddedSession(
        HttpClient http,
        ModelStore store,
        ProfileStore profiles,
        ModelScheduler scheduler)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(profiles);
        ArgumentNullException.ThrowIfNull(scheduler);

        _http = http;
        _store = store;
        _profiles = profiles;
        _scheduler = scheduler;
    }

    /// <inheritdoc />
    public Uri? Endpoint => null;

    /// <summary>Builds the object graph an in-process engine needs.</summary>
    /// <param name="cancellationToken">Cancels reading the configuration file.</param>
    /// <returns>The session.</returns>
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

        var store = new ModelStore(paths.Models.Path);
        var profiles = new ProfileStore(paths.Models.Path);
        return new EmbeddedSession(http, store, profiles, scheduler);
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default)
    {
        var models = new List<string>();
        foreach (var reference in _store.List())
        {
            if (await _store.ReadAsync(reference, cancellationToken).ConfigureAwait(false) is { IsDraft: false })
            {
                models.Add(reference.ToString());
            }
        }

        var (profiles, _) = await _profiles.ListAsync(cancellationToken).ConfigureAwait(false);
        foreach (var profile in profiles)
        {
            models.Add(profile.Name);
        }

        return models;
    }

    /// <inheritdoc />
    public async ValueTask EnsureAvailableAsync(
        string model,
        WorkerPurpose purpose,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        _ = await ResolveTargetAsync(model, purpose, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Produces an immutable client-owned binding for caller-owned files without session retention.</summary>
    /// <param name="artifacts">Absolute local GGUF artifact paths.</param>
    /// <param name="options">Explicit caller load settings, not sampling parameters.</param>
    /// <param name="cancellationToken">Cancels file identity resolution.</param>
    /// <returns>An immutable client-owned binding retaining the exact artifact identity.</returns>
    public async ValueTask<EmbeddedModelBinding> RegisterLocalModelAsync(
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentNullException.ThrowIfNull(options);

        var model = await LocalModelFiles.ResolveAsync(artifacts, cancellationToken).ConfigureAwait(false);
        var (resolvedArtifacts, resolvedOptions) = await DraftModelResolver
            .ResolveAsync(_store, model.Artifacts, options, cancellationToken)
            .ConfigureAwait(false);
        var captured = resolvedOptions with { DeviceIds = [.. resolvedOptions.DeviceIds] };
        return new EmbeddedModelBinding(
            model with { Artifacts = resolvedArtifacts },
            captured,
            Profile: null,
            Path.GetFullPath(artifacts.ModelPath));
    }

    /// <summary>Produces an immutable client-owned binding for a stored target with explicit load options.</summary>
    /// <param name="model">An available model reference or profile name.</param>
    /// <param name="options">Caller-supplied worker load settings.</param>
    /// <param name="cancellationToken">Cancels locating the target.</param>
    /// <returns>An immutable client-owned binding.</returns>
    public async ValueTask<EmbeddedModelBinding> RegisterModelAsync(
        string model,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(options);

        var target = await ResolveTargetAsync(model, WorkerPurpose.Generate, cancellationToken).ConfigureAwait(false);
        var baseArtifacts = target.Model.Artifacts with { Draft = null };
        var (resolvedArtifacts, resolvedOptions) = await DraftModelResolver
            .ResolveAsync(_store, baseArtifacts, options, cancellationToken)
            .ConfigureAwait(false);
        var captured = resolvedOptions with { DeviceIds = [.. resolvedOptions.DeviceIds] };
        return new EmbeddedModelBinding(
            target.Model with { Artifacts = resolvedArtifacts },
            captured,
            target.Profile,
            model);
    }

    /// <inheritdoc />
    public IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        InferenceRequestValidator.Validate(request);
        return InferNamedCoreAsync(model, request, cancellationToken);
    }

    /// <summary>Runs one generation request against an immutable client-owned binding.</summary>
    public IAsyncEnumerable<InferenceEvent> InferAsync(
        EmbeddedModelBinding binding,
        InferenceRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(binding);
        InferenceRequestValidator.Validate(request);
        return InferBoundCoreAsync(binding, request, cancellationToken);
    }

    /// <inheritdoc />
    public async ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Inputs);

        var target = await ResolveTargetAsync(model, WorkerPurpose.Embed, cancellationToken).ConfigureAwait(false);

        using var lease = await _scheduler
            .AcquireAsync(
                target.Model.Id,
                target.Model.Artifacts,
                target.GetLoadOptions(WorkerPurpose.Embed),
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
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(request);

        var target = await ResolveTargetAsync(model, WorkerPurpose.Synthesize, cancellationToken).ConfigureAwait(false);

        ValidateSpeechRequest(request, target.Model.Artifacts);

        using var lease = await _scheduler
            .AcquireAsync(
                target.Model.Id,
                target.Model.Artifacts,
                target.GetLoadOptions(WorkerPurpose.Synthesize),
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
        await _scheduler.DisposeAsync().ConfigureAwait(false);
        _http.Dispose();
    }

    private async IAsyncEnumerable<InferenceEvent> InferNamedCoreAsync(
        string model,
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var target = await ResolveTargetAsync(model, WorkerPurpose.Generate, cancellationToken).ConfigureAwait(false);
        var effectiveRequest = target.Apply(request);

        using var lease = await _scheduler
            .AcquireAsync(
                target.Model.Id,
                target.Model.Artifacts,
                target.GetLoadOptions(WorkerPurpose.Generate),
                cancellationToken)
            .ConfigureAwait(false);

        await foreach (var evt in lease.Worker.InferAsync(effectiveRequest, cancellationToken)
            .WithCancellation(cancellationToken)
            .ConfigureAwait(false))
        {
            yield return evt;
        }
    }

    private async IAsyncEnumerable<InferenceEvent> InferBoundCoreAsync(
        EmbeddedModelBinding binding,
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var effectiveRequest = binding.Profile is { } profile
            ? ProfileApplication.Apply(profile, request)
            : request;

        using var lease = await _scheduler
            .AcquireAsync(
                binding.Model.Id,
                binding.Model.Artifacts,
                binding.Options,
                cancellationToken)
            .ConfigureAwait(false);

        await foreach (var evt in lease.Worker.InferAsync(effectiveRequest, cancellationToken)
            .WithCancellation(cancellationToken)
            .ConfigureAwait(false))
        {
            yield return evt;
        }
    }

    private async ValueTask<InferenceTarget> ResolveTargetAsync(
        string model,
        WorkerPurpose purpose,
        CancellationToken cancellationToken)
    {
        TargetFailure? failure = null;
        var found = await TargetLocator
            .LocateAsync(_profiles, _store, model, error => failure = error, cancellationToken)
            .ConfigureAwait(false);

        if (found is not { } target)
        {
            throw new ModelLoadException(new InferenceError(
                failure?.Invalid == true ? InferenceErrorKind.InvalidRequest : InferenceErrorKind.ModelNotFound,
                failure?.Message ?? $"'{model}' is not in the store. {ModelLocator.DescribeHowToGet(model)}"));
        }

        if (target.ValidatePurpose(purpose) is { } refusal)
        {
            throw new ModelLoadException(new InferenceError(InferenceErrorKind.InvalidRequest, refusal));
        }

        return target;
    }
}
