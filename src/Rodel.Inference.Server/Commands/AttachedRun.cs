// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference.Server;

internal enum AttachedDiscoveryStatus
{
    Attached,
    NoService,
    ServiceDoesNotServeModel,
    Failed,
}

/// <summary>
/// Outcome of probing for a running service before local model preparation begins.
/// </summary>
internal sealed class AttachedDiscovery : IAsyncDisposable
{
    private AttachedDiscovery(
        AttachedDiscoveryStatus status,
        Uri? endpoint,
        InferenceEngine? engine,
        IChatClient? chatClient,
        string? failureMessage,
        string? failureDetail)
    {
        Status = status;
        Endpoint = endpoint;
        Engine = engine;
        ChatClient = chatClient;
        FailureMessage = failureMessage;
        FailureDetail = failureDetail;
    }

    public AttachedDiscoveryStatus Status { get; }

    public Uri? Endpoint { get; }

    public InferenceEngine? Engine { get; }

    public IChatClient? ChatClient { get; }

    public string? FailureMessage { get; }

    public string? FailureDetail { get; }

    public static AttachedDiscovery Attached(InferenceEngine engine, Uri endpoint, IChatClient chatClient) =>
        new(AttachedDiscoveryStatus.Attached, endpoint, engine, chatClient, null, null);

    public static AttachedDiscovery NoService() =>
        new(AttachedDiscoveryStatus.NoService, null, null, null, null, null);

    public static AttachedDiscovery ServiceDoesNotServeModel(Uri endpoint) =>
        new(AttachedDiscoveryStatus.ServiceDoesNotServeModel, endpoint, null, null, null, null);

    public static AttachedDiscovery Failed(string message, string? detail = null) =>
        new(AttachedDiscoveryStatus.Failed, null, null, null, message, detail);

    public async ValueTask DisposeAsync()
    {
        ChatClient?.Dispose();

        if (Engine is not null)
        {
            await Engine.DisposeAsync().ConfigureAwait(false);
        }
    }
}

/// <summary>
/// The half of <c>rin run</c> that talks to a service instead of owning a worker.
/// </summary>
/// <remarks>
/// <para>
/// Built on the published package rather than on a second copy of its wire handling. Discovery runs
/// through <see cref="InferenceEngine.CreateAsync"/> and acquires the chat client once through
/// <see cref="InferenceEngine.GetChatClientAsync"/> so model matching, auth handling and endpoint
/// normalization stay in one place.
/// </para>
/// </remarks>
internal static class AttachedRun
{
    /// <summary>
    /// Discovers an eligible running service and acquires a chat client for <paramref name="model"/>
    /// in a single lookup, before any local acquisition or hardware probe occurs.
    /// </summary>
    public static Task<AttachedDiscovery> DiscoverAsync(
        string model,
        InferenceEngineOptions? options,
        CancellationToken cancellationToken) =>
        DiscoverCoreAsync(
            model,
            token => InferenceEngine.CreateAsync(options, token),
            cancellationToken);

    internal static async Task<AttachedDiscovery> DiscoverCoreAsync(
        string model,
        Func<CancellationToken, Task<InferenceEngine>> createEngine,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(createEngine);

        InferenceEngine engine;
        try
        {
            engine = await createEngine(cancellationToken).ConfigureAwait(false);
        }
        catch (InvalidOperationException failure)
        {
            // Auth rejection during /health, an unusable configured endpoint, an unreachable
            // explicit endpoint, or an unexpected service error must fail loudly rather than
            // quietly falling back to private local execution.
            return AttachedDiscovery.Failed(failure.Message);
        }

        if (engine.Mode is not InferenceMode.Client)
        {
            await engine.DisposeAsync().ConfigureAwait(false);
            return AttachedDiscovery.NoService();
        }

        var endpoint = DaemonEndpoint.Normalize(engine.Endpoint!);
        var isExplicit = engine.Resolution.Endpoint?.IsExplicit == true;

        try
        {
            var chat = await engine.GetChatClientAsync(model, cancellationToken).ConfigureAwait(false);
            return AttachedDiscovery.Attached(engine, endpoint, chat);
        }
        catch (ModelLoadException failure) when (
            failure.Error.Kind is InferenceErrorKind.ModelNotFound && !isExplicit)
        {
            await engine.DisposeAsync().ConfigureAwait(false);
            return AttachedDiscovery.ServiceDoesNotServeModel(endpoint);
        }
        catch (ModelLoadException failure)
        {
            await engine.DisposeAsync().ConfigureAwait(false);
            return AttachedDiscovery.Failed(failure.Message, failure.Error.Detail);
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException or InvalidOperationException)
        {
            await engine.DisposeAsync().ConfigureAwait(false);
            return AttachedDiscovery.Failed(failure.Message);
        }
        catch
        {
            // Dispose before propagating cancellation or unexpected errors so the engine never
            // leaks before ownership transfers to AttachedDiscovery.
            await engine.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    /// <summary>
    /// Reports what the service currently holds for this model.
    /// </summary>
    public static Task ShowResidencyAsync(
        ConsoleReporter reporter,
        Uri endpoint,
        string model,
        string? apiKey,
        CancellationToken cancellationToken) =>
        ShowResidencyAsync(reporter, endpoint, model, apiKey, httpClient: null, cancellationToken);

    internal static async Task ShowResidencyAsync(
        ConsoleReporter reporter,
        Uri endpoint,
        string model,
        string? apiKey,
        HttpClient? httpClient,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(reporter);
        ArgumentNullException.ThrowIfNull(endpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);

        var normalized = DaemonEndpoint.Normalize(endpoint);

        try
        {
            using var owned = httpClient is null
                ? LoopbackHttp.For(normalized, TimeSpan.FromSeconds(10))
                : null;
            var client = httpClient ?? owned!;

            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(normalized, "ps"));
            if (apiKey is { Length: > 0 } token)
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            }

            using var response = await client
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);

            if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
            {
                reporter.Detail("the service rejected authentication when reporting its residency");
                return;
            }

            if (!response.IsSuccessStatusCode)
            {
                reporter.Detail("the service did not report its residency");
                return;
            }

            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);

            DaemonResidency? residency;
            await using (stream.ConfigureAwait(false))
            {
                residency = await JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Residency, cancellationToken)
                    .ConfigureAwait(false);
            }

            var resident = residency?.Models.Find(entry => MatchesResidentModel(model, entry.Model));

            if (resident is null)
            {
                reporter.Detail("not loaded yet; the service loads it on the first message");
                return;
            }

            foreach (var (device, bytes) in resident.DeviceMemoryBytes.OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                reporter.Detail($"{device} holds {ConsoleReporter.Format((long)bytes)} in the service");
            }
        }
        catch (Exception failure) when (failure is HttpRequestException
            or JsonException
            or IOException
            or TaskCanceledException)
        {
            reporter.Detail("the service did not report its residency");
        }
    }

    /// <summary>
    /// Builds the exchange that sends one turn to a service.
    /// </summary>
    public static ChatExchange Exchange(
        IChatClient chat,
        ThinkingDisplay thinking,
        string spinnerLabel,
        TextWriter output,
        bool interactive) => async (history, capture, cancellationToken) =>
    {
        using var writer = new AnswerWriter(
            output,
            interactive,
            ThinkingDisplayPolicy.ShouldShow(thinking, interactive),
            spinnerLabel);
        writer.Begin();

        InferenceUsage? usage = null;

        try
        {
            await foreach (var update in chat
                .GetStreamingResponseAsync(Translate(history), cancellationToken: cancellationToken)
                .ConfigureAwait(false))
            {
                foreach (var content in update.Contents)
                {
                    switch (content)
                    {
                        case TextReasoningContent reasoning:
                            writer.Reasoning(reasoning.Text ?? string.Empty);
                            break;

                        case TextContent text when text.Text.Length > 0:
                            writer.Text(text.Text);
                            capture?.Append(text.Text);
                            break;

                        case FunctionCallContent call:
                            writer.Tool(call.Name);
                            break;

                        // The library has no usage property on an update, so the counts arrive as
                        // content or not at all — and the durations behind a throughput figure ride
                        // in AdditionalCounts, which is the only channel it offers for a
                        // measurement that is not one of its three token counts.
                        case UsageContent counted:
                            usage = counted.Details.ToInferenceUsage();
                            break;
                    }
                }
            }

            writer.Complete();
            return TurnOutcome.Answered(usage);
        }
        catch (ModelLoadException failure)
        {
            writer.Complete();
            output.WriteLine($"  x {failure.Error.Kind}: {failure.Error.Message}");

            // Same rule as the private path in RunCommand: the service's reason for refusing a
            // load is the whole diagnostic, and it is the only one an attached run ever gets.
            if (failure.Error.Detail is { Length: > 0 } detail)
            {
                output.WriteLine($"    {detail}");
            }

            return TurnOutcome.Broken;
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            // The service went away between turns. Attaching makes this reachable in a way a
            // private worker never was — the engine is a separate process that can be stopped,
            // upgraded or uninstalled mid-conversation — so it ends the turn rather than the
            // session, and the history stays consistent with what the model actually saw.
            writer.Complete();
            output.WriteLine($"  x the service stopped answering: {failure.Message}");
            return TurnOutcome.Broken;
        }
    };

    private static bool MatchesResidentModel(string requested, string candidate)
    {
        if (string.Equals(requested, candidate, StringComparison.Ordinal))
        {
            return true;
        }

        if (!ModelReference.TryParse(requested, out var requestedReference)
            || !ModelReference.TryParse(candidate, out var candidateReference))
        {
            return false;
        }

        return requestedReference.Source == candidateReference.Source
            && string.Equals(requestedReference.Name, candidateReference.Name, StringComparison.Ordinal)
            && string.Equals(
                requestedReference.Tag ?? "latest",
                candidateReference.Tag ?? "latest",
                StringComparison.Ordinal);
    }

    private static List<MeaiChatMessage> Translate(IReadOnlyList<ChatMessage> history)
    {
        var translated = new List<MeaiChatMessage>(history.Count);
        foreach (var message in history)
        {
            var text = new StringBuilder();
            foreach (var part in message.Content)
            {
                if (part is ContentPart.Text piece)
                {
                    text.Append(piece.Value);
                }
            }

            translated.Add(new MeaiChatMessage(
                message.Role switch
                {
                    ChatRole.System => MeaiChatRole.System,
                    ChatRole.Assistant => MeaiChatRole.Assistant,
                    ChatRole.Tool => MeaiChatRole.Tool,
                    _ => MeaiChatRole.User,
                },
                text.ToString()));
        }

        return translated;
    }
}
