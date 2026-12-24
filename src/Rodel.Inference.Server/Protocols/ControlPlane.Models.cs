// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Hosting.WindowsServices;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>What the store holds, what the scheduler holds, and moving a model between them.</summary>
internal static partial class ControlPlane
{
    /// <summary>
    /// Answers the OpenAI model-retrieve endpoint.
    /// </summary>
    /// <remarks>
    /// Neither official SDK calls this before a completion, but application-layer clients probe a
    /// model-info endpoint and treat a failure as fatal — Cline's model picker refuses to render at
    /// all when its backend answers one with a 404, and LiteLLM shipped without this route until
    /// August 2025 for the same class of complaint. It costs a route and removes a whole category of
    /// "it works with ollama but not with yours".
    /// <para>
    /// It also replaces a bare 404 with an empty body, which is what the routing table produced
    /// before: a strict client asking for a model that is not here got nothing to parse.
    /// </para>
    /// </remarks>
    /// <summary>Lists what the store holds, in the OpenAI shape.</summary>
    /// <param name="http">The request.</param>
    /// <param name="context">The store to read.</param>
    /// <param name="cancellationToken">Cancels reading the manifests.</param>
    /// <returns>A task that completes when the list has been written.</returns>
    private static async Task ListModelsAsync(
        HttpContext http,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        var list = new ModelListDto();
        foreach (var reference in context.Store.List())
        {
            var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
            if (manifest is { IsDraft: true }) continue;
            list.Data.Add(new ModelDto
            {
                Id = reference.ToString(),
                Created = manifest?.PulledAt.ToUnixTimeSeconds() ?? 0,
            });
        }

        // Listed alongside the models, because a profile exists to be selected here: it is the only
        // way a client can ask for a context length, which no protocol has a field for. Marked in
        // owned_by rather than merged into the model list unmarked — ollama's derived models are
        // indistinguishable from pulled ones in the listing they share, and a client showing a
        // picker has no way to explain what it is offering.
        var (profiles, broken) = await context.Profiles.ListAsync(cancellationToken).ConfigureAwait(false);
        foreach (var profile in profiles)
        {
            list.Data.Add(new ModelDto
            {
                Id = profile.Name,
                Created = 0,
                OwnedBy = ProfileOwner,
            });
        }

        foreach (var failure in broken)
        {
            ServerLog.ProfileUnreadable(Log, failure.Name, failure.Describe());
        }

        await WriteJsonAsync(http, list, OpenAiJson.Models).ConfigureAwait(false);
    }

    /// <summary>What <c>owned_by</c> says for a profile, so a client can tell one from a model.</summary>
    internal const string ProfileOwner = "rodel-inference-profile";

    /// <summary>Reports what the scheduler is currently holding.</summary>
    /// <param name="http">The request.</param>
    /// <param name="scheduler">The scheduler to ask.</param>
    /// <param name="cancellationToken">Unused; present because a handler whose signature is exactly
    /// <c>RequestDelegate</c> cannot be intercepted by the route source generator.</param>
    /// <returns>A task that completes when the residency has been written.</returns>
    private static async Task ResidencyAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CancellationToken cancellationToken)
    {
        _ = cancellationToken;

        var residency = new DaemonResidency();
        foreach (var resident in scheduler.Residents)
        {
            residency.Models.Add(new ResidentModelReport
            {
                Model = resident.Model.Name,
                Digest = resident.Model.Digest,
                DeviceMemoryBytes = new Dictionary<string, ulong>(
                    resident.DeviceMemoryBytes,
                    StringComparer.Ordinal),
                ActiveRequests = resident.ActiveLeases,
                ContextLength = resident.LoadOptions.ContextLength,
                KeepAliveSeconds = resident.LoadOptions.KeepAlive.TotalSeconds,
                LastUsed = resident.LastUsed,
            });
        }

        await WriteJsonAsync(http, residency, DaemonJson.Residency).ConfigureAwait(false);
    }

    private static async Task RetrieveModelAsync(
        HttpContext http,
        CommandContext context,
        string id,
        CancellationToken cancellationToken)
    {
        TargetFailure? failure = null;
        var found = await TargetLocator
            .LocateAsync(context.Profiles, context.Store, id, error => failure = error, cancellationToken)
            .ConfigureAwait(false);

        if (found is not { } target)
        {
            await WriteErrorAsync(
                http,
                failure?.Invalid == true ? InferenceErrorKind.InvalidRequest : InferenceErrorKind.ModelNotFound,
                failure?.Message ?? $"'{id}' is not in the store.").ConfigureAwait(false);
            return;
        }

        // A profile answers under its own name, because that is the name the caller must keep
        // sending: resolving it to the model underneath would hand back an id that loses every
        // setting the profile carries.
        if (target.Profile is { } profile)
        {
            await WriteJsonAsync(
                http,
                new ModelDto { Id = profile.Name, Created = 0, OwnedBy = ProfileOwner },
                OpenAiJson.Model).ConfigureAwait(false);
            return;
        }

        var model = target.Model;

        // Parsed back from the store's own spelling rather than from what the caller typed, so a
        // short name and its qualified form report the same creation time.
        var manifest = ModelReference.TryParse(model.Id.Name, out var reference)
            ? await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false)
            : null;

        await WriteJsonAsync(
            http,
            new ModelDto
            {
                // The store's own spelling, not the caller's. A client that asked by a short name
                // gets back the qualified reference it should use from then on.
                Id = model.Id.Name,
                Created = manifest?.PulledAt.ToUnixTimeSeconds() ?? 0,
            },
            OpenAiJson.Model).ConfigureAwait(false);
    }

    /// <summary>
    /// Loads a model before anything asks for it.
    /// </summary>
    /// <remarks>
    /// The lease is taken and released immediately: that is what "load" means here, because
    /// residency belongs to the scheduler and keep-alive already governs how long it lasts. A caller
    /// wanting it held longer sends a request; a caller wanting it gone sends the other route.
    /// </remarks>
    private static async Task LoadModelAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        var body = await ReadModelRequestAsync(http, cancellationToken).ConfigureAwait(false);
        if (body is not { Model.Length: > 0 } request)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        TargetFailure? failure = null;
        var found = await TargetLocator
            .LocateAsync(context.Profiles, context.Store, request.Model, error => failure = error, cancellationToken)
            .ConfigureAwait(false);

        if (found is not { } target)
        {
            await WriteErrorAsync(
                http,
                failure?.Invalid == true ? InferenceErrorKind.InvalidRequest : InferenceErrorKind.ModelNotFound,
                failure?.Message ?? $"'{request.Model}' is not in the store.").ConfigureAwait(false);
            return;
        }

        var model = target.Model;
        var purpose = LoadPurpose(model.Artifacts);
        if (target.ValidatePurpose(purpose) is { } purposeRefusal)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, purposeRefusal)
                .ConfigureAwait(false);
            return;
        }

        try
        {
            // The profile's options, not the defaults. Loading ahead of time and then serving the
            // first real request from a worker built differently would make this route actively
            // misleading — it exists to have the model ready, and ready means ready as configured.
            var lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, target.GetLoadOptions(purpose), cancellationToken)
                .ConfigureAwait(false);

            lease.Dispose();
        }

        catch (ModelLoadException loadFailure)
        {
            await WriteErrorAsync(http, loadFailure.Error).ConfigureAwait(false);
            return;
        }

        await WriteJsonAsync(
            http,
            new ModelOperationDto { Model = target.Name, Loaded = true },
            DaemonJson.ModelOperation).ConfigureAwait(false);
    }

    internal static WorkerPurpose LoadPurpose(ModelArtifacts artifacts)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        return artifacts.Format == ModelArtifactFormat.AudioCppDirectory
            ? WorkerPurpose.Synthesize
            : WorkerPurpose.Generate;
    }

    /// <summary>
    /// Unloads a model, giving back what it holds.
    /// </summary>
    /// <remarks>
    /// Keep-alive already returns the memory eventually; this is for wanting it back now. Without a
    /// route for it the only lever is stopping the daemon, which is ollama
    /// <see href="https://github.com/ollama/ollama/issues/4077">#4077</see> — whose answer remains a
    /// chat request carrying <c>keep_alive: 0</c> and an empty prompt.
    /// <para>
    /// Unloading something that is not loaded is a success reporting <c>false</c>, not an error: the
    /// caller asked for the memory to be free and it is.
    /// </para>
    /// </remarks>
    private static async Task UnloadModelAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CancellationToken cancellationToken)
    {
        var body = await ReadModelRequestAsync(http, cancellationToken).ConfigureAwait(false);
        if (body is not { Model.Length: > 0 } request || string.IsNullOrWhiteSpace(request.Model))
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        // Matched against what is resident (using canonical :latest matching) rather than against
        // the store, so a model that has since been removed from disk can still be unloaded.
        // Scheduler-owned WorkerRetirement guarantees that if this HTTP caller disconnects while
        // waiting for a busy worker to drain, the caller exits promptly and retirement still finishes.
        var unloaded = await scheduler
            .UnloadAsync(new ModelId { Name = request.Model }, cancellationToken)
            .ConfigureAwait(false) > 0;

        await WriteJsonAsync(
            http,
            new ModelOperationDto { Model = request.Model, Unloaded = unloaded },
            DaemonJson.ModelOperation).ConfigureAwait(false);
    }

    private static async Task<ModelOperationRequestDto?> ReadModelRequestAsync(
        HttpContext http,
        CancellationToken cancellationToken)
    {
        try
        {
            return await JsonSerializer
                .DeserializeAsync(http.Request.Body, DaemonJson.ModelOperationRequest, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
