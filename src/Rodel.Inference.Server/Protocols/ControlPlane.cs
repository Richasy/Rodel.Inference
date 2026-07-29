using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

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
    ];

    private static DaemonIdentity Identity => new()
    {
        Version = Version,
        Accelerators = Accelerators,
        Protocols = ProtocolSurfaces,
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
        // Slim rather than the default builder: the daemon needs Kestrel, routing and logging and
        // none of the MVC, Razor or configuration providers the default host wires up, which cost
        // startup time and drag reflection into a NativeAOT publish.
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.ConfigureKestrel(kestrel =>
        {
            kestrel.Listen(options.Address, options.Port);

            // Kestrel's default is 30,000,000 bytes, and base64 inflates an image by a third — so a
            // 22 MB photograph is already over the line, and a multi-turn conversation replays
            // every earlier image on every request. The failure is a bare 413 that names nothing.
            // A local server has no reason to be stingy here: this is loopback by default, and the
            // body is read straight into a request that was going to hold it anyway.
            kestrel.Limits.MaxRequestBodySize = MaxRequestBodyBytes;
        });

        // Information, not Warning. Everything below was already wired to a source that never spoke:
        // the console provider comes with the slim builder, and AddWindowsService brings the Windows
        // event log in service mode. What was missing was anything to say and a file to say it in.
        builder.Logging.SetMinimumLevel(LogLevel.Information);

        // Kestrel is deliberately quieter than the daemon. Its per-request information events say
        // nothing a support ticket needs and would push the interesting lines out of a capped file.
        builder.Logging.AddFilter("Microsoft.AspNetCore", LogLevel.Warning);

        var isService = WindowsServiceHelpers.IsWindowsService();
        var fileLog = new FileLoggerProvider(new FileLogOptions { Path = LogPaths.FileFor(isService) });
        builder.Logging.AddProvider(fileLog);

        // ETW, measured at 42.5 KB of the published binary and verified to carry these messages out
        // of a NativeAOT build under dotnet-trace. No custom EventSource: the built-in provider
        // already carries every ILogger message, so a second one would be a second name for the
        // same events.
        builder.Logging.AddEventSourceLogger();

        // Services, not Host: builder.Host.UseWindowsService() throws under minimal hosting, which
        // is dotnet/runtime#69212, and the supported replacement landed in .NET 8. It is a no-op
        // when the process was not launched by the Service Control Manager, so the same binary is
        // still the foreground `rin serve`. It also brings the Windows event log with it, which is
        // why there is no AddEventLog call here.
        builder.Services.AddWindowsService(service => service.ServiceName = WindowsServiceHost.ServiceName);

        var app = builder.Build();
        var factory = app.Services.GetRequiredService<ILoggerFactory>();
        var log = factory.CreateLogger("Rodel.Inference");
        Log = log;

        if (fileLog.Failure is { Length: > 0 } logFailure)
        {
            ServerLog.LogFileUnavailable(log, fileLog.Path, logFailure);
        }

        ServerLog.Starting(
            log,
            Version ?? "unknown",
            isService ? "a Windows service" : "a foreground process",
            options.Url);

        var models = context.Paths.Models.ToString();
        var runtimes = context.Paths.Runtimes.ToString();
        ServerLog.Paths(log, models, runtimes, fileLog.Path);

        var runtime = new LlamaCppRuntime(
            context.Payloads,
            new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads },
            logger: factory.CreateLogger("Rodel.Inference.Backend"));

        await using var scheduler = new ModelScheduler(runtime);

        if (options.ApiKey is { Length: > 0 } key)
        {
            app.Use(async (http, next) =>
            {
                if (!IsAuthorized(http, key))
                {
                    await WriteUnauthorizedAsync(http).ConfigureAwait(false);
                    return;
                }

                await next(http).ConfigureAwait(false);
            });
        }

        MapRoutes(app, scheduler, runtime, context);

        // Started first, probed after. Anything slow before the host signals "running" is what the
        // Service Control Manager kills at thirty seconds with Error 1053 (dotnet/runtime#77861),
        // and probing devices launches a child process.
        await app.StartAsync(cancellationToken).ConfigureAwait(false);

        var probe = ProbeAcceleratorsAsync(runtime, log, cancellationToken);

        // The note is written after the routes exist and removed on the way out, so a client that
        // finds it is looking at something that was at least intended to answer. Liveness is still
        // the handshake's job, which is why nothing here tries to detect a stale file.
        //
        // The result is reported. Writing it can legitimately fail — an unprivileged foreground run
        // on a machine where %ProgramData% has not been prepared — and the daemon serves perfectly
        // well without it, but a client on a non-default port then finds nothing, concludes nothing
        // is running, and loads a second copy of the same weights. Silence here costs device memory
        // somewhere else.
        if (!await DaemonRegistration
            .WriteAsync(options.ConnectableEndpoint, cancellationToken: cancellationToken)
            .ConfigureAwait(false))
        {
            ServerLog.DiscoveryNoteUnavailable(log, DaemonRegistration.DefaultPath);
        }

        try
        {
            await app.WaitForShutdownAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            ServerLog.Stopping(log);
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
    private static async Task ProbeAcceleratorsAsync(
        LlamaCppRuntime runtime,
        ILogger log,
        CancellationToken cancellationToken)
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

            ServerLog.Accelerators(log, Accelerators.Count == 0 ? "none" : string.Join(", ", Accelerators));
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            // A probe that cannot run is not a reason to refuse to serve; it is a reason to say the
            // accelerator is unknown rather than to claim there is none.
            Accelerators = null;
            ServerLog.AcceleratorProbeFailed(log, failure);
        }
    }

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

        // A catch-all segment, not `{id}`. A model reference here is `hf:owner/repo:quant` — it
        // contains both slashes and colons, so a single-segment parameter would match only the
        // shortest names and 404 every real one.
        app.MapGet("/v1/models/{*id}", async (HttpContext http, string id, CancellationToken token) =>
            await RetrieveModelAsync(http, context, id, token).ConfigureAwait(false));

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
            ChatAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/messages", (HttpContext http, CancellationToken token) =>
            MessagesAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/responses", (HttpContext http, CancellationToken token) =>
            ResponsesAsync(http, scheduler, runtime, context, token));

        app.MapPost("/v1/embeddings", (HttpContext http, CancellationToken token) =>
            EmbedAsync(http, scheduler, context, token));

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
    private static async Task RetrieveModelAsync(
        HttpContext http,
        CommandContext context,
        string id,
        CancellationToken cancellationToken)
    {
        var located = await ModelLocator.LocateAsync(context.Store, id, cancellationToken).ConfigureAwait(false);
        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{id}' is not in the store. Pull it first with: rin pull {id}").ConfigureAwait(false);
            return;
        }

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

        var located = await ModelLocator
            .LocateAsync(context.Store, request.Model, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{request.Model}' is not in the store. Pull it first with: rin pull {request.Model}")
                .ConfigureAwait(false);
            return;
        }

        try
        {
            var lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);

            lease.Dispose();
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        await WriteJsonAsync(
            http,
            new ModelOperationDto { Model = model.Id.Name, Loaded = true },
            DaemonJson.ModelOperation).ConfigureAwait(false);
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
        if (body is not { Model.Length: > 0 } request)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        // Matched against what is resident rather than against the store, so a model that has since
        // been removed from disk can still be unloaded out of memory.
        var resident = scheduler.Residents
            .FirstOrDefault(model => string.Equals(
                model.Model.Name,
                request.Model,
                StringComparison.OrdinalIgnoreCase));

        var unloaded = resident is not null
            && await scheduler.UnloadAsync(resident.Model, cancellationToken).ConfigureAwait(false) > 0;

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

    /// <summary>
    /// Serves the rerank surface.
    /// </summary>
    /// <remarks>
    /// The one capability ollama does not have at all — ollama/ollama#3368 has run for two years
    /// with no implementation, and applications that need a reranker switch backends for it. The
    /// backend does have one, behind a flag that makes a reranking process a third kind of worker.
    /// </remarks>
    private static async Task RerankAsync(
        HttpContext http,
        ModelScheduler scheduler,
        LlamaCppRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        RerankRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, RerankJson.Request, cancellationToken)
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

        var (request, rejection) = RerankTranslator.Read(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. Pull it first with: rin pull {modelName}")
                .ConfigureAwait(false);
            return;
        }

        // Refused before a worker is launched, because the failure otherwise is not a failure: a
        // model with no classification head still produces a number for every document, and the
        // caller cannot tell that its ranking is noise. This is the whole reason the capability is
        // detected from the tensor names rather than assumed.
        var info = await runtime.InspectModelAsync(model.Artifacts, cancellationToken).ConfigureAwait(false);
        if (!info.Capabilities.HasFlag(ModelCapabilities.Reranking))
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.InvalidRequest,
                $"'{modelName}' is not a reranker: it carries no classification head, so any score "
                    + "it produced would be meaningless. Use a cross-encoder such as "
                    + "bge-reranker-v2-m3.").ConfigureAwait(false);
            return;
        }

        // A third residency for the same model, for the same reason an embedding worker is a second
        // one: the backend flag restricts the process to this job.
        var options = new ModelLoadOptions { Purpose = WorkerPurpose.Rerank };

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            RerankResult result;
            try
            {
                result = await lease.Worker.RerankAsync(request, cancellationToken).ConfigureAwait(false);
            }
            catch (InvalidOperationException failure)
            {
                await WriteErrorAsync(http, InferenceErrorKind.Internal, failure.Message).ConfigureAwait(false);
                return;
            }

            if (body.IsTextEmbeddingsInference)
            {
                await WriteJsonAsync(
                    http,
                    RerankTranslator.WriteTei(result, body),
                    RerankJson.TeiResponse).ConfigureAwait(false);

                return;
            }

            await WriteJsonAsync(
                http,
                RerankTranslator.Write(result, body, modelName),
                RerankJson.Response).ConfigureAwait(false);
        }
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

        http.Items[ModelKey] = modelName;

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
                .AcquireAsync(model.Id, model.Artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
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

    /// <summary>
    /// Refuses media a model cannot accept, before a worker is launched.
    /// </summary>
    /// <param name="request">The canonical request, already parsed.</param>
    /// <param name="model">The stored model, with the projector it was pulled with.</param>
    /// <param name="runtime">The backend, which knows how to read a model's modalities.</param>
    /// <param name="cancellationToken">Cancels the inspection.</param>
    /// <returns>The refusal, or null when the request may proceed.</returns>
    /// <remarks>
    /// <para>
    /// Refused here rather than downstream, for the same reason a rerank request for a model with
    /// no classification head is: by the time the worker answers, several seconds and a device
    /// allocation have been spent on a request that was never going to work. Upstream's own answer
    /// is worse than late — <c>llama-server</c> reports "image input is not supported" as HTTP
    /// <b>500</b> <c>server_error</c>, which tells a client its own request was the server's fault.
    /// </para>
    /// <para>
    /// The inspection happens only when the request actually carries media, so a text conversation
    /// pays nothing for this.
    /// </para>
    /// </remarks>
    private static async Task<string?> RefuseUnsupportedMediaAsync(
        InferenceRequest request,
        LocatedModel model,
        IInferenceRuntime runtime,
        CancellationToken cancellationToken)
    {
        var images = false;
        var audio = false;

        foreach (var message in request.Messages)
        {
            foreach (var part in message.Content)
            {
                images |= part is ContentPart.Image;
                audio |= part is ContentPart.Audio;
            }
        }

        if (!images && !audio)
        {
            return null;
        }

        var info = await runtime.InspectModelAsync(model.Artifacts, cancellationToken).ConfigureAwait(false);

        if (images && !info.Capabilities.HasFlag(ModelCapabilities.Vision))
        {
            return model.Artifacts.HasProjector
                ? $"'{model.Id.Name}' has a projector, but it carries no vision encoder, so it "
                    + "cannot read an image."
                : $"'{model.Id.Name}' cannot read images: it was pulled without a multimodal "
                    + "projector. Pull a repository that publishes an 'mmproj-*.gguf' beside its "
                    + "weights.";
        }

        if (audio && !info.Capabilities.HasFlag(ModelCapabilities.Audio))
        {
            return model.Artifacts.HasProjector
                ? $"'{model.Id.Name}' has a projector, but it carries no audio encoder, so it "
                    + "cannot listen to a recording."
                : $"'{model.Id.Name}' cannot accept audio: it was pulled without a multimodal "
                    + "projector.";
        }

        return null;
    }

    private static async Task ChatAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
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

        http.Items[ModelKey] = modelName;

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

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported).ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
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
                await StreamAsync(
                    http,
                    OpenAiChatTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        responseId,
                        modelName,
                        created,
                        body.StreamOptions?.IncludeUsage ?? false,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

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

    /// <summary>
    /// Writes an SSE response, one frame at a time.
    /// </summary>
    /// <param name="http">The response to write to.</param>
    /// <param name="frames">Already-terminated frames, produced by a protocol translator.</param>
    /// <param name="cancellationToken">Stops writing when the client goes away.</param>
    /// <returns>A task that completes when the stream ends.</returns>
    /// <remarks>
    /// Takes a frame sequence rather than a request, so every protocol surface streams through one
    /// implementation. The parts that are easy to get wrong — flushing per frame, and the buffering
    /// header — are then got wrong or right once rather than once per protocol.
    /// </remarks>
    private static async Task StreamAsync(
        HttpContext http,
        IAsyncEnumerable<string> frames,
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
            await foreach (var frame in frames.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                await writer.WriteAsync(frame).ConfigureAwait(false);

                // Flushed per frame: buffering is what makes a stream arrive all at once.
                await writer.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Serves the Anthropic Messages surface.
    /// </summary>
    /// <remarks>
    /// Deliberately a sibling of <see cref="ChatAsync"/> rather than a conversion into it.
    /// llama.cpp rewrites an Anthropic request into an OpenAI one and renders the result back,
    /// which makes every Anthropic behaviour a function of what survives a round trip through a
    /// second wire format. Both surfaces here read into the canonical request and render from the
    /// canonical stream, so neither is defined in terms of the other.
    /// </remarks>
    private static async Task MessagesAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        AnthropicMessagesRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, AnthropicJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message)
                .ConfigureAwait(false);
            return;
        }

        if (body is null)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, "A request body is required.")
                .ConfigureAwait(false);
            return;
        }

        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(body);
        if (rejection is not null || request is null)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteMessagesErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. Pull it first with: rin pull {modelName}")
                .ConfigureAwait(false);
            return;
        }

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported)
                .ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteMessagesErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            var responseId = "msg_" + Guid.NewGuid().ToString("N");

            if (body.Stream)
            {
                await StreamAsync(
                    http,
                    AnthropicMessagesTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        responseId,
                        modelName,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (message, failure) = AnthropicMessagesTranslator.ToMessage(events, responseId, modelName);
            if (failure is not null || message is null)
            {
                await WriteMessagesErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, message, AnthropicJson.Message).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Serves the OpenAI Responses surface.
    /// </summary>
    /// <remarks>
    /// A third sibling of <see cref="ChatAsync"/> and <see cref="MessagesAsync"/>, reading into the
    /// canonical request and rendering from the canonical stream. llama.cpp implements this surface
    /// by rewriting the request into a Chat one and rendering the Chat result back
    /// (<c>server_chat_convert_responses_to_chatcmpl</c>), which is why the four fields the
    /// specification requires on every streamed event have nowhere to come from.
    /// </remarks>
    private static async Task ResponsesAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        ResponsesRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, ResponsesJson.Request, cancellationToken)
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

        // Required here even though the specification leaves it optional: the hosted API can infer
        // a model from a stored conversation, and a local daemon serving whatever is in its store
        // has nothing to infer from.
        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var responseId = "resp_" + Guid.NewGuid().ToString("N");
        var createdAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        var (request, envelope, rejection) = ResponsesTranslator
            .ToInferenceRequest(body, responseId, createdAt);

        if (rejection is not null || request is null || envelope is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. Pull it first with: rin pull {modelName}")
                .ConfigureAwait(false);
            return;
        }

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported).ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            if (body.Stream)
            {
                await StreamAsync(
                    http,
                    ResponsesTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        envelope,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (response, failure) = ResponsesTranslator.ToResponse(events, envelope);
            if (failure is not null || response is null)
            {
                await WriteErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, response, ResponsesJson.Response).ConfigureAwait(false);
        }
    }

    /// <summary>Decides whether a request carries the configured key, in either spelling.</summary>
    /// <remarks>Internal so a test can pin both spellings; the daemon calls it from middleware.</remarks>
    /// <param name="http">The request.</param>
    /// <param name="key">The configured key.</param>
    /// <returns><see langword="true"/> when the request is authorized.</returns>
    internal static bool IsAuthorized(HttpContext http, string key)
    {
        // Two spellings of one secret. The Anthropic SDKs authenticate with x-api-key and never
        // send an Authorization header, so a daemon that only reads the bearer token would answer
        // every request from an official client with 401 while the key was correct.
        if (http.Request.Headers.TryGetValue("x-api-key", out var apiKey)
            && CryptographicEquals(apiKey.ToString(), key))
        {
            return true;
        }

        var header = http.Request.Headers.Authorization.ToString();
        const string Prefix = "Bearer ";

        return header.StartsWith(Prefix, StringComparison.Ordinal)
            && CryptographicEquals(header[Prefix.Length..], key);
    }

    /// <summary>
    /// Refuses an unauthenticated request in the shape the route it addressed would have used.
    /// </summary>
    /// <remarks>
    /// The envelopes differ, and a rejection is exactly the response a client is least able to
    /// recover from misparsing: an Anthropic SDK handed the OpenAI shape finds no <c>error.type</c>
    /// where it looks for one.
    /// </remarks>
    /// <param name="http">The request to refuse.</param>
    /// <returns>A task that completes when the refusal has been written.</returns>
    internal static async Task WriteUnauthorizedAsync(HttpContext http)
    {
        const string Message = "A valid API key is required, as 'x-api-key' or a bearer token.";

        if (IsMessagesRoute(http))
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.Unauthorized, Message).ConfigureAwait(false);
            return;
        }

        await WriteErrorAsync(http, InferenceErrorKind.Unauthorized, Message).ConfigureAwait(false);
    }

    private static bool IsMessagesRoute(HttpContext http)
        => http.Request.Path.StartsWithSegments("/v1/messages", StringComparison.Ordinal);

    private static async Task WriteMessagesErrorAsync(
        HttpContext http,
        InferenceErrorKind kind,
        string message)
        => await WriteMessagesErrorAsync(http, new InferenceError(kind, message)).ConfigureAwait(false);

    private static async Task WriteMessagesErrorAsync(HttpContext http, InferenceError error)
    {
        ServerLog.RequestFailed(
            Log,
            http.Request.Path.Value ?? "/",
            http.Items.TryGetValue(ModelKey, out var model) ? model as string ?? "-" : "-",
            error.Kind,
            Explain(error));

        http.Response.StatusCode = AnthropicError.StatusOf(error.Kind);
        http.Response.ContentType = "application/json";

        await JsonSerializer.SerializeAsync(
            http.Response.Body,
            AnthropicError.Envelope(error),
            AnthropicJson.Failure).ConfigureAwait(false);
    }

    /// <summary>Where a handler records the model it resolved, so a failure can name it.</summary>
    private const string ModelKey = "rodel.model";

    /// <summary>How large a request body may be, in bytes.</summary>
    /// <remarks>
    /// Kestrel's own default is 30,000,000, which an image conversation passes almost immediately:
    /// base64 costs a third on top of the file, and a multi-turn exchange replays every earlier
    /// picture on every request. 256 MB is chosen to sit above OpenAI's documented per-image
    /// limits with room for a conversation of them, and below anything that would let one caller
    /// exhaust a machine's memory by accident.
    /// </remarks>
    private const long MaxRequestBodyBytes = 256L * 1024 * 1024;

    /// <summary>
    /// The full explanation of a failure, for the log rather than for the caller.
    /// </summary>
    /// <remarks>
    /// The detail is folded in, and bounded. Dropping it is how a load failure came to be logged as
    /// <c>'…' failed to start.</c> while the backend had already said exactly which release asset
    /// was missing — the same defect this project already fixed once for the client-facing envelope,
    /// repeated on the channel whose entire job is to explain.
    /// </remarks>
    private static string Explain(InferenceError error)
    {
        const int Limit = 600;

        if (error.Detail is not { Length: > 0 } detail)
        {
            return error.Message;
        }

        var single = detail.ReplaceLineEndings(" ").Trim();
        return $"{error.Message} {(single.Length <= Limit ? single : single[..Limit] + "...")}";
    }

    private static bool CryptographicEquals(string left, string right)
        => System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
            Encoding.UTF8.GetBytes(left),
            Encoding.UTF8.GetBytes(right));

    private static async Task WriteErrorAsync(HttpContext http, InferenceErrorKind kind, string message)
        => await WriteErrorAsync(http, new InferenceError(kind, message)).ConfigureAwait(false);

    private static async Task WriteErrorAsync(HttpContext http, InferenceError error)
    {
        ServerLog.RequestFailed(
            Log,
            http.Request.Path.Value ?? "/",
            http.Items.TryGetValue(ModelKey, out var model) ? model as string ?? "-" : "-",
            error.Kind,
            Explain(error));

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
