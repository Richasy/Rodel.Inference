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

/// <summary>How the control plane listens.</summary>
/// <param name="Address">The interface to bind.</param>
/// <param name="Port">The TCP port.</param>
/// <param name="ApiKey">A bearer token callers must present, or null to accept anyone.</param>
internal sealed record ControlPlaneOptions(IPAddress Address, int Port, string? ApiKey)
{
    /// <summary>Whether this binding is reachable from outside the machine.</summary>
    public bool IsExposed => !IsLoopbackAddress(Address);

    internal static bool IsLoopbackAddress(IPAddress address)
    {
        ArgumentNullException.ThrowIfNull(address);
        return IPAddress.IsLoopback(address.IsIPv4MappedToIPv6 ? address.MapToIPv4() : address);
    }

    /// <summary>The address as a URL the host binds and the CLI prints.</summary>
    public string Url => Address.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6
        ? string.Create(CultureInfo.InvariantCulture, $"http://[{Address}]:{Port}")
        : string.Create(CultureInfo.InvariantCulture, $"http://{Address}:{Port}");

    /// <summary>Where a client on this machine should connect.</summary>
    /// <remarks>
    /// Not the same value as <see cref="Url"/>, and computed here — at the moment the binding is
    /// decided — so nothing downstream has to remember that <c>0.0.0.0</c> can be listened on but
    /// not dialled. See <see cref="DaemonEndpoint"/> for the three upstream projects that learned
    /// this the other way round.
    /// </remarks>
    public Uri ConnectableEndpoint => DaemonEndpoint.ToConnectable(Address, Port);
}

/// <summary>
/// The HTTP surface: an OpenAI-compatible API in front of the scheduler.
/// </summary>
/// <remarks>
/// <para>
/// The daemon holds exactly one <see cref="ModelScheduler"/>. That is what makes residency mean
/// anything: a model loaded by one request is still loaded for the next, whoever sent it.
/// </para>
/// <para>
/// Every response is rendered from the canonical event stream rather than proxied from the worker.
/// Forwarding the worker's own SSE would be less code and would tie the API to one backend's
/// wire format; see ADR 0001 D5.
/// </para>
/// </remarks>
internal static partial class ControlPlane
{
    private static readonly string? Version = typeof(ControlPlane).Assembly
        .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
        .OfType<System.Reflection.AssemblyInformationalVersionAttribute>()
        .FirstOrDefault()?.InformationalVersion;

    /// <summary>
    /// What the backend reported it can see, or null while the probe has not finished or failed.
    /// </summary>
    /// <remarks>
    /// One daemon per process, so one value. An empty list means "asked, and there are none", which
    /// is a different answer from null's "have not been able to ask" — and the difference is exactly
    /// what a user staring at CPU-speed inference needs to see.
    /// </remarks>
    private static IReadOnlyList<string>? Accelerators { get; set; }

    /// <summary>
    /// Where this daemon reports what it is doing.
    /// </summary>
    /// <remarks>
    /// Static for the same reason <see cref="Accelerators"/> is: there is one control plane per
    /// process. It is what lets every failure be reported from the one place they all funnel
    /// through, rather than by threading a logger through eight handlers that would each have to
    /// remember to use it.
    /// </remarks>
    private static ILogger Log { get; set; } = NullLogger.Instance;

    /// <summary>
    /// The wire protocols this build serves, in the order they were added.
    /// </summary>
    /// <remarks>
    /// Named for the specification each one implements rather than for the route that carries it,
    /// because a client asking this question is asking which client library will work.
    /// </remarks>
    private static readonly string[] ProtocolSurfaces =
    [
        "openai-chat-completions",
        "openai-embeddings",
        "anthropic-messages",
        "openai-responses",
        "jina-rerank",
        "openai-audio-speech",
    ];

    private static DaemonIdentity Identity => new()
    {
        Version = Version,
        Accelerators = Accelerators,
        Protocols = ProtocolSurfaces,
    };

    /// <summary>
    /// Registers every route the daemon answers, in the order they are declared.
    /// </summary>
    /// <remarks>
    /// Internal rather than private so a test can read the resulting endpoint table back. The set
    /// of routes, their patterns and their order are a contract with every client, and neither
    /// upstream reference project has anything that fails when a route disappears — ollama
    /// <see href="https://github.com/ollama/ollama/issues/3053">#3053</see> is an endpoint that
    /// silently stopped answering, and llama.cpp's own router has no compile-time check that a
    /// declared handler was actually wired.
    /// </remarks>
    /// <param name="app">The application to register on.</param>
    /// <param name="scheduler">The scheduler handlers lease workers from.</param>
    /// <param name="runtime">The backend handlers inspect models with.</param>
    /// <param name="context">The store and paths handlers read.</param>
    internal static void MapRoutes(
        WebApplication app,
        ModelScheduler scheduler,
        LlamaCppRuntime runtime,
        CommandContext context)
    {
        // Answering with an identity rather than an empty 200. A client probing this port has to be
        // able to tell a live daemon of ours from any other process that happens to hold the port,
        // because getting that wrong in either direction is expensive: attaching to a stranger, or
        // hosting a second engine and loading the same weights twice.
        app.MapGet("/health", async (HttpContext http, CancellationToken token) =>
            await WriteJsonAsync(http, Identity, DaemonJson.Identity).ConfigureAwait(false));

        app.MapGet("/v1/models", async (HttpContext http, CancellationToken token) =>
            await ListModelsAsync(http, context, token).ConfigureAwait(false));

        // A catch-all segment, not `{id}`. A model reference here is `hf:owner/repo:quant` — it
        // contains both slashes and colons, so a single-segment parameter would match only the
        // shortest names and 404 every real one.
        app.MapGet("/v1/models/{*id}", async (HttpContext http, string id, CancellationToken token) =>
            await RetrieveModelAsync(http, context, id, token).ConfigureAwait(false));

        // The cancellation token is taken by every handler, including those that do not await on
        // it: a handler whose signature is exactly RequestDelegate cannot be intercepted by the
        // route source generator, and the failure reads as an unrelated CS9144.
        app.MapGet("/ps", async (HttpContext http, CancellationToken token) =>
            await ResidencyAsync(http, scheduler, token).ConfigureAwait(false));

        app.MapPost("/v1/chat/completions", (HttpContext http, CancellationToken token) =>
            ChatAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/messages", (HttpContext http, CancellationToken token) =>
            MessagesAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/responses", (HttpContext http, CancellationToken token) =>
            ResponsesAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/embeddings", (HttpContext http, CancellationToken token) =>
            EmbedAsync(http, scheduler, context, token));

        app.MapPost("/v1/audio/speech", (HttpContext http, CancellationToken token) =>
            SpeechAsync(http, scheduler, context, token));

        // Both spellings, because clients disagree and neither is wrong: llama-server registers
        // four aliases, Jina publishes `/v1/rerank`, and Text Embeddings Inference serves `/rerank`.
        app.MapPost("/v1/rerank", (HttpContext http, CancellationToken token) =>
            RerankAsync(http, scheduler, runtime, context, token));

        app.MapPost("/rerank", (HttpContext http, CancellationToken token) =>
            RerankAsync(http, scheduler, runtime, context, token));

        // Management, not scheduling — ADR 0004 deferred exactly these to `serve`. The shape follows
        // llama-server's router mode, which is the only upstream convention there is: OpenAI's
        // `/v1/models` is read-only, and ollama, LM Studio and llama.cpp otherwise agree on nothing.
        // They sit beside `GET /ps` at the root rather than under `/v1`, because `/v1` is the
        // OpenAI-compatible surface and neither of these is in it.
        app.MapPost("/models/load", (HttpContext http, CancellationToken token) =>
            LoadModelAsync(http, scheduler, context, token));

        app.MapPost("/models/unload", (HttpContext http, CancellationToken token) =>
            UnloadModelAsync(http, scheduler, token));
    }
}
