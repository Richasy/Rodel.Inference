// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Hosting.WindowsServices;
using Microsoft.Extensions.Logging;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using System.Diagnostics.CodeAnalysis;
using System.Net;

namespace Rodel.Inference.Server;

/// <summary>Explains why a requested daemon listener binding cannot be used.</summary>
/// <param name="Summary">Short user-facing reason.</param>
/// <param name="Details">Actionable follow-up hints.</param>
internal sealed record ControlPlaneBindingFailure(string Summary, IReadOnlyList<string> Details);

/// <summary>Bringing the daemon up: the host, its middleware, the accelerator probe and the discovery note.</summary>
internal static partial class ControlPlane
{
    /// <summary>
    /// Validates listener binding inputs for both foreground <c>rin serve</c> and Windows service
    /// installation, returning normalized <see cref="ControlPlaneOptions"/> or an actionable failure.
    /// </summary>
    internal static bool TryValidateBinding(
        string? host,
        int port,
        string? apiKey,
        bool allowDynamicPort,
        [NotNullWhen(true)] out ControlPlaneOptions? options,
        [NotNullWhen(false)] out ControlPlaneBindingFailure? failure)
    {
        options = null;

        if (!TryParseBindAddress(host, out var address))
        {
            failure = new ControlPlaneBindingFailure(
                $"'{host}' is not an IP address to bind.",
                ["use 127.0.0.1 for this machine only, or 0.0.0.0 for every interface"]);
            return false;
        }

        var minPort = allowDynamicPort ? 0 : 1;
        if (port < minPort || port > 65535)
        {
            failure = new ControlPlaneBindingFailure(
                $"port {port} is out of range.",
                [allowDynamicPort
                    ? "choose a TCP port between 0 and 65535 (0 lets the OS pick an ephemeral port)"
                    : "choose a TCP port between 1 and 65535"]);
            return false;
        }

        if (apiKey is { Length: > 0 } && string.IsNullOrWhiteSpace(apiKey))
        {
            failure = new ControlPlaneBindingFailure(
                "API key must not be blank whitespace.",
                ["pass a non-empty token with --api-key, or omit it when binding loopback"]);
            return false;
        }

        var normalizedKey = apiKey is { Length: > 0 } ? apiKey : null;
        var candidate = new ControlPlaneOptions(address, port, normalizedKey);

        // A daemon reachable from the network with no token is an open inference endpoint on
        // whatever the machine can see. Refusing is the only answer that cannot be missed; a
        // warning in a log scrolls past.
        if (candidate.IsExposed && candidate.ApiKey is null)
        {
            failure = new ControlPlaneBindingFailure(
                "refusing to listen beyond this machine without an API key.",
                [
                    $"binding {address} exposes every stored model to the network",
                    "pass --api-key <token>, or bind 127.0.0.1 instead",
                ]);
            return false;
        }

        options = candidate;
        failure = null;
        return true;
    }

    /// <summary>Validates an already constructed <see cref="ControlPlaneOptions"/>.</summary>
    internal static ControlPlaneBindingFailure? ValidateOptions(
        ControlPlaneOptions options,
        bool allowDynamicPort)
    {
        ArgumentNullException.ThrowIfNull(options);

        return TryValidateBinding(
            options.Address.ToString(),
            options.Port,
            options.ApiKey,
            allowDynamicPort,
            out _,
            out var failure)
            ? null
            : failure;
    }

    /// <summary>
    /// Resolves the effective bound port after Kestrel starts so <c>port == 0</c> registers the
    /// actual OS-assigned TCP port rather than <c>:0</c>.
    /// </summary>
    internal static ControlPlaneOptions ResolveBoundOptions(
        ControlPlaneOptions requested,
        IEnumerable<string> boundAddresses)
    {
        ArgumentNullException.ThrowIfNull(requested);
        ArgumentNullException.ThrowIfNull(boundAddresses);

        if (requested.Port > 0)
        {
            return requested;
        }

        foreach (var raw in boundAddresses)
        {
            if (Uri.TryCreate(raw, UriKind.Absolute, out var uri) && uri.Port is > 0 and <= 65535)
            {
                return requested with { Port = uri.Port };
            }
        }

        throw new InvalidOperationException(
            $"Kestrel started for '{requested.Url}' without reporting a bound TCP port.");
    }

    private static bool TryParseBindAddress(string? host, out IPAddress address)
    {
        if (host is not { Length: > 0 })
        {
            address = IPAddress.Loopback;
            return true;
        }

        var candidate = host.Trim();
        if (candidate.Length == 0)
        {
            address = IPAddress.None;
            return false;
        }

        if (candidate.StartsWith('[') && candidate.EndsWith(']'))
        {
            candidate = candidate[1..^1];
        }

        // Reject stray brackets so forms like "[::1]:11922" (which IPAddress.TryParse silently
        // strips the port from) are refused cleanly instead of binding an unintended address.
        if (candidate.Contains('[', StringComparison.Ordinal) || candidate.Contains(']', StringComparison.Ordinal))
        {
            address = IPAddress.None;
            return false;
        }

        return IPAddress.TryParse(candidate, out address!);
    }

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
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(context);

        if (ValidateOptions(options, allowDynamicPort: true) is { } bindingFailure)
        {
            throw new ArgumentException(bindingFailure.Summary, nameof(options));
        }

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

        var models = context.Paths.Models.ToString();
        var runtimes = context.Paths.Runtimes.ToString();
        ServerLog.Paths(log, models, runtimes, fileLog.Path);

        var runtimeRegistry = context.CreateRuntimes(factory);
        var runtime = (LlamaCppRuntime)runtimeRegistry[ModelArtifactFormat.Gguf];

        await using var scheduler = new ModelScheduler(runtimeRegistry);

        app.Use((http, next) => GuardRequestAsync(http, next, !options.IsExposed, options.ApiKey));

        MapRoutes(app, scheduler, runtime, context);

        // Started first, probed after. Anything slow before the host signals "running" is what the
        // Service Control Manager kills at thirty seconds with Error 1053 (dotnet/runtime#77861),
        // and probing devices launches a child process.
        await app.StartAsync(cancellationToken).ConfigureAwait(false);

        var addresses = app.Services
            .GetRequiredService<IServer>()
            .Features
            .Get<IServerAddressesFeature>()?.Addresses ?? app.Urls;
        var boundOptions = ResolveBoundOptions(options, addresses);

        ServerLog.Starting(
            log,
            Version ?? "unknown",
            isService ? "a Windows service" : "a foreground process",
            boundOptions.Url);

        var probe = ProbeAcceleratorsAsync(runtime, log, cancellationToken);

        try
        {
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
                .WriteAsync(boundOptions.ConnectableEndpoint, cancellationToken: cancellationToken)
                .ConfigureAwait(false))
            {
                ServerLog.DiscoveryNoteUnavailable(log, DaemonRegistration.DefaultPath);
            }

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
