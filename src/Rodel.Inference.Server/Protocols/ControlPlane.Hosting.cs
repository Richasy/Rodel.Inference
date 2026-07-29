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

/// <summary>Bringing the daemon up: the host, its middleware, the accelerator probe and the discovery note.</summary>
internal static partial class ControlPlane
{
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

    /// <summary>How large a request body may be, in bytes.</summary>
    /// <remarks>
    /// Kestrel's own default is 30,000,000, which an image conversation passes almost immediately:
    /// base64 costs a third on top of the file, and a multi-turn exchange replays every earlier
    /// picture on every request. 256 MB is chosen to sit above OpenAI's documented per-image
    /// limits with room for a conversation of them, and below anything that would let one caller
    /// exhaust a machine's memory by accident.
    /// </remarks>
    private const long MaxRequestBodyBytes = 256L * 1024 * 1024;
}
