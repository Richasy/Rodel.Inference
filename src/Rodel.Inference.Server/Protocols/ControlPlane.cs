using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>How the control plane listens.</summary>
/// <param name="Address">The interface to bind.</param>
/// <param name="Port">The TCP port.</param>
/// <param name="ApiKey">A bearer token callers must present, or null to accept anyone.</param>
internal sealed record ControlPlaneOptions(IPAddress Address, int Port, string? ApiKey)
{
    /// <summary>Whether this binding is reachable from outside the machine.</summary>
    public bool IsExposed => !IPAddress.IsLoopback(Address);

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
internal static class ControlPlane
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

    private static DaemonIdentity Identity => new()
    {
        Version = Version,
        Accelerators = Accelerators,
    };

    /// <summary>
    /// Builds and runs the control plane until cancelled.
    /// </summary>
    /// <param name="options">How to listen.</param>
    /// <param name="context">Store and payload services.</param>
    /// <param name="cancellationToken">Stops the server.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> RunAsync(
        ControlPlaneOptions options,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        var runtime = new LlamaCppRuntime(
            context.Payloads,
            new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.Runtimes.Path });

        await using var scheduler = new ModelScheduler(runtime);

        // Slim rather than the default builder: the daemon needs Kestrel, routing and logging and
        // none of the MVC, Razor or configuration providers the default host wires up, which cost
        // startup time and drag reflection into a NativeAOT publish.
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.ConfigureKestrel(kestrel => kestrel.Listen(options.Address, options.Port));
        builder.Logging.SetMinimumLevel(LogLevel.Warning);

        // Services, not Host: builder.Host.UseWindowsService() throws under minimal hosting, which
        // is dotnet/runtime#69212, and the supported replacement landed in .NET 8. It is a no-op
        // when the process was not launched by the Service Control Manager, so the same binary is
        // still the foreground `rin serve`.
        builder.Services.AddWindowsService(service => service.ServiceName = WindowsServiceHost.ServiceName);

        var app = builder.Build();

        if (options.ApiKey is { Length: > 0 } key)
        {
            app.Use(async (http, next) =>
            {
                if (!IsAuthorized(http, key))
                {
                    await WriteErrorAsync(
                        http,
                        InferenceErrorKind.Unauthorized,
                        "A valid bearer token is required.").ConfigureAwait(false);

                    return;
                }

                await next(http).ConfigureAwait(false);
            });
        }

        MapRoutes(app, scheduler, context);

        // Started first, probed after. Anything slow before the host signals "running" is what the
        // Service Control Manager kills at thirty seconds with Error 1053 (dotnet/runtime#77861),
        // and probing devices launches a child process.
        await app.StartAsync(cancellationToken).ConfigureAwait(false);

        var probe = ProbeAcceleratorsAsync(runtime, cancellationToken);

        // The note is written after the routes exist and removed on the way out, so a client that
        // finds it is looking at something that was at least intended to answer. Liveness is still
        // the handshake's job, which is why nothing here tries to detect a stale file.
        await DaemonRegistration.WriteAsync(options.ConnectableEndpoint, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        try
        {
            await app.WaitForShutdownAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            DaemonRegistration.Delete();
            await probe.ConfigureAwait(false);
        }

        return 0;
    }

    /// <summary>
    /// Asks the backend what it can actually see, once, in the background.
    /// </summary>
    /// <remarks>
    /// Reported rather than assumed. A service runs in session 0, and whether a WDDM accelerator is
    /// reachable from there is the reason both comparable products avoid running as a service at
    /// all. It was measured to work here — including from a least-privilege account — but the case
    /// where nobody is logged on cannot be measured, and a machine that silently drops to the CPU
    /// would otherwise present as an unexplained tenfold slowdown.
    /// </remarks>
    private static async Task ProbeAcceleratorsAsync(LlamaCppRuntime runtime, CancellationToken cancellationToken)
    {
        // Yielded so the caller reaches its wait immediately: this probe must never be between the
        // host starting and the SCM being told the service is running.
        await Task.Yield();

        try
        {
            var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false);
            Accelerators = hardware is { Devices.Count: > 0 }
                ? [.. hardware.Devices.Select(device => $"{device.Id}: {device.Name}")]
                : [];
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            // A probe that cannot run is not a reason to refuse to serve; it is a reason to say the
            // accelerator is unknown rather than to claim there is none.
            Accelerators = null;
        }
    }

    private static void MapRoutes(WebApplication app, ModelScheduler scheduler, CommandContext context)
    {
        // Answering with an identity rather than an empty 200. A client probing this port has to be
        // able to tell a live daemon of ours from any other process that happens to hold the port,
        // because getting that wrong in either direction is expensive: attaching to a stranger, or
        // hosting a second engine and loading the same weights twice.
        app.MapGet("/health", async (HttpContext http, CancellationToken token) =>
            await WriteJsonAsync(http, Identity, DaemonJson.Identity).ConfigureAwait(false));

        app.MapGet("/v1/models", async (HttpContext http, CancellationToken token) =>
        {
            var list = new ModelListDto();
            foreach (var reference in context.Store.List())
            {
                var manifest = await context.Store.ReadAsync(reference, token).ConfigureAwait(false);
                list.Data.Add(new ModelDto
                {
                    Id = reference.ToString(),
                    Created = manifest?.PulledAt.ToUnixTimeSeconds() ?? 0,
                });
            }

            await WriteJsonAsync(http, list, OpenAiJson.Models).ConfigureAwait(false);
        });

        // The cancellation token is taken by every handler, including those that do not await on
        // it: a handler whose signature is exactly RequestDelegate cannot be intercepted by the
        // route source generator, and the failure reads as an unrelated CS9144.
        app.MapGet("/ps", async (HttpContext http, CancellationToken token) =>
        {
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
        });

        app.MapPost("/v1/chat/completions", (HttpContext http, CancellationToken token) =>
            ChatAsync(http, scheduler, context, token));

        app.MapPost("/v1/embeddings", (HttpContext http, CancellationToken token) =>
            EmbedAsync(http, scheduler, context, token));
    }

    private static async Task EmbedAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        EmbeddingsRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, EmbeddingsJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body?.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, format, rejection) = OpenAiEmbeddingsTranslator.Read(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. Pull it first with: rin run {modelName}")
                .ConfigureAwait(false);
            return;
        }

        // A different worker from the chat one, even for the same model: the backend is launched
        // with a flag that restricts the process to embeddings.
        var options = new ModelLoadOptions { Purpose = WorkerPurpose.Embed };

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Path, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error.Kind, failure.Error.Message).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            EmbeddingResult result;
            try
            {
                result = await lease.Worker.EmbedAsync(request, cancellationToken).ConfigureAwait(false);
            }
            catch (InvalidOperationException failure)
            {
                await WriteErrorAsync(http, InferenceErrorKind.Internal, failure.Message).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(
                http,
                OpenAiEmbeddingsTranslator.Write(result, modelName, format),
                EmbeddingsJson.Response).ConfigureAwait(false);
        }
    }

    private static async Task ChatAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        ChatCompletionRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(
                    http.Request.Body,
                    OpenAiJson.Request,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "A request body is required.")
                .ConfigureAwait(false);
            return;
        }

        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. Pull it first with: rin run {modelName}")
                .ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Path, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error.Kind, failure.Error.Message).ConfigureAwait(false);
            return;
        }

        // The lease is held for the whole response, which is what stops the scheduler evicting the
        // worker out from under a request that is still streaming.
        using (lease)
        {
            var responseId = "chatcmpl-" + Guid.NewGuid().ToString("N");
            var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (body.Stream)
            {
                await StreamAsync(http, lease, request, body, responseId, modelName, created, cancellationToken)
                    .ConfigureAwait(false);
                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (completion, failure) = OpenAiChatTranslator.ToCompletion(events, responseId, modelName, created);
            if (failure is not null || completion is null)
            {
                await WriteErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, completion, OpenAiJson.Completion)
                .ConfigureAwait(false);
        }
    }

    private static async Task StreamAsync(
        HttpContext http,
        ModelLease lease,
        InferenceRequest request,
        ChatCompletionRequestDto body,
        string responseId,
        string modelName,
        long created,
        CancellationToken cancellationToken)
    {
        http.Response.ContentType = "text/event-stream";

        // Proxies and browsers buffer by default, which turns a token stream into one delivery at
        // the end and looks exactly like the server not streaming at all.
        http.Response.Headers.CacheControl = "no-cache";
        http.Response.Headers["X-Accel-Buffering"] = "no";

        var writer = new StreamWriter(http.Response.Body, new UTF8Encoding(false));
        await using (writer.ConfigureAwait(false))
        {
            var events = lease.Worker.InferAsync(request, cancellationToken);
            var includeUsage = body.StreamOptions?.IncludeUsage ?? false;

            await foreach (var frame in OpenAiChatTranslator
                .ToStream(events, responseId, modelName, created, includeUsage, cancellationToken)
                .ConfigureAwait(false))
            {
                await writer.WriteAsync(frame).ConfigureAwait(false);

                // Flushed per frame: buffering is what makes a stream arrive all at once.
                await writer.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static bool IsAuthorized(HttpContext http, string key)
    {
        var header = http.Request.Headers.Authorization.ToString();
        const string Prefix = "Bearer ";

        return header.StartsWith(Prefix, StringComparison.Ordinal)
            && CryptographicEquals(header[Prefix.Length..], key);
    }

    private static bool CryptographicEquals(string left, string right)
        => System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
            Encoding.UTF8.GetBytes(left),
            Encoding.UTF8.GetBytes(right));

    private static async Task WriteErrorAsync(HttpContext http, InferenceErrorKind kind, string message)
        => await WriteErrorAsync(http, new InferenceError(kind, message)).ConfigureAwait(false);

    private static async Task WriteErrorAsync(HttpContext http, InferenceError error)
    {
        http.Response.StatusCode = OpenAiError.StatusOf(error.Kind);
        http.Response.ContentType = "application/json";

        await JsonSerializer.SerializeAsync(
            http.Response.Body,
            OpenAiError.Envelope(error),
            OpenAiJson.Failure).ConfigureAwait(false);
    }

    private static async Task WriteJsonAsync<T>(
        HttpContext http,
        T value,
        System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
    {
        http.Response.ContentType = "application/json";
        await JsonSerializer.SerializeAsync(http.Response.Body, value, typeInfo).ConfigureAwait(false);
    }
}
