// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.Versioning;

namespace Rodel.Inference.Server;

/// <summary>
/// Registers the daemon with the Service Control Manager, and removes it again.
/// </summary>
/// <remarks>
/// <para>
/// Installing is an explicit act, and that is the whole defence against the reaction an
/// automatically installed background process provokes: ollama's
/// <a href="https://github.com/ollama/ollama/issues/8783">#8783</a>, "Auto-Starts on Windows Without
/// User Permission", was closed and then reopened as
/// <a href="https://github.com/ollama/ollama/issues/14237">#14237</a> because people kept asking.
/// Nothing here runs unless somebody types it.
/// </para>
/// <para>
/// There is no <c>start</c> or <c>stop</c> command. <c>Start-Service</c> and <c>Stop-Service</c>
/// already exist, work on this service, and are what a Windows administrator already knows; a
/// wrapper would save one line of typing and add two commands to keep working. Installation prints
/// them instead. There is no <c>status</c> command either — <c>rin doctor</c> already answers "what
/// is the state of this machine", and that is where service state belongs.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class ServiceCommand
{
    /// <summary>
    /// Validates listener binding settings for service installation using the shared control-plane
    /// policy (static ports 1..65535 only, rejecting unauthenticated exposed binds).
    /// </summary>
    internal static bool TryValidateInstallBinding(
        string? host,
        int port,
        string? apiKey,
        [NotNullWhen(true)] out ControlPlaneOptions? options,
        [NotNullWhen(false)] out ControlPlaneBindingFailure? failure) =>
        ControlPlane.TryValidateBinding(
            host,
            port,
            apiKey,
            allowDynamicPort: false,
            out options,
            out failure);

    /// <summary>
    /// Registers the service, pinned to the paths this user resolves right now.
    /// </summary>
    /// <param name="host">The interface the service should bind.</param>
    /// <param name="port">The port it should listen on.</param>
    /// <param name="apiKey">A token callers must present, if any.</param>
    /// <param name="cancellationToken">Cancels reading the configuration.</param>
    /// <returns>The process exit code.</returns>
    public static Task<int> InstallAsync(
        string? host,
        int port,
        string? apiKey,
        CancellationToken cancellationToken) =>
        InstallCoreAsync(
            host,
            port,
            apiKey,
            new ConsoleReporter(Console.Out, !Console.IsOutputRedirected),
            cancellationToken);

    internal static async Task<int> InstallCoreAsync(
        string? host,
        int port,
        string? apiKey,
        ConsoleReporter reporter,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(reporter);

        if (!OperatingSystem.IsWindows())
        {
            reporter.Failure("services are a Windows feature; run `rin serve` instead.");
            return 2;
        }

        // Refuse invalid hosts, out-of-range/dynamic ports, blank API keys, and unauthenticated
        // network-exposed bindings before touching ACLs, directories, the registry or SCM.
        if (!TryValidateInstallBinding(host, port, apiKey, out var binding, out var bindingFailure))
        {
            reporter.Failure(bindingFailure.Summary);
            foreach (var detail in bindingFailure.Details)
            {
                reporter.Detail(detail);
            }

            return 2;
        }

        if (!IsElevated())
        {
            reporter.Failure("registering a service needs an elevated prompt.");
            reporter.Detail("run this from a terminal started as administrator");
            return 2;
        }

        if (ServiceControl.Describe(WindowsServiceHost.ServiceName) is not null)
        {
            reporter.Failure($"{WindowsServiceHost.ServiceName} is already registered.");
            reporter.Detail("remove it first with: rin service uninstall");
            return 1;
        }

        using var context = await CommandContext
            .CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var executable = Environment.ProcessPath;
        if (executable is null)
        {
            reporter.Failure("could not determine this executable's path.");
            return 1;
        }

        var settings = new ServiceSettings(
            binding.Address.ToString(),
            binding.Port,
            context.Paths.Models.Path,
            context.Paths.Runtimes.Path,
            binding.ApiKey);

        // Checked before anything is registered. A service account cannot read inside a user
        // profile, so an executable left there registers cleanly and then fails to start with
        // "Access is denied" and nothing naming the file it could not read.
        if (WindowsServiceHost.IsInsideUserProfile(executable))
        {
            reporter.Failure("this executable is inside a user profile, where a service account cannot read it.");
            reporter.Detail(executable);
            reporter.Detail(@"copy it somewhere machine-wide, such as C:\Program Files\Rodel.Inference, and run this again");
            return 1;
        }

        reporter.Section("Service");
        reporter.Detail($"name      {WindowsServiceHost.ServiceName}");
        reporter.Detail($"account   {WindowsServiceHost.Account}");
        reporter.Detail($"endpoint  {settings.Endpoint}");
        reporter.Detail($"models    {settings.ModelsPath}");
        reporter.Detail($"runtimes  {settings.RuntimesPath}");

        // Granted before the service is registered, because a service that cannot reach its own
        // store starts and then fails every request. The account is not a member of any group that
        // reaches a user's profile, so nothing here is implied by the paths already existing.
        //
        // Read on models and write on runtimes, deliberately asymmetric: the daemon serves what is
        // already in the store and never pulls into it, while a backend payload it does not have
        // yet is fetched on first use. A daemon that cannot write to the model store cannot be
        // talked into filling the disk with one.
        Console.WriteLine();
        reporter.Section("Access");

        var grants = new (string Path, string? Problem, string What)[]
        {
            (
                settings.ModelsPath,
                await ServiceControl.GrantReadAsync(settings.ModelsPath, WindowsServiceHost.Account, cancellationToken).ConfigureAwait(false),
                "read"),
            (
                settings.RuntimesPath,
                await ServiceControl.GrantWriteAsync(settings.RuntimesPath, WindowsServiceHost.Account, cancellationToken).ConfigureAwait(false),
                "write"),
        };

        foreach (var (path, problem, what) in grants)
        {
            reporter.Detail(problem is null
                ? $"granted {what} on {path}"
                : $"could not grant {what} on {path}: {problem}");

            if (problem is not null)
            {
                reporter.Failure("the service would not be able to reach its own store.");
                return 1;
            }
        }

        // The discovery note is machine-wide so that clients running as the user can find a daemon
        // running as a service. The directory is created here, while this prompt is elevated,
        // because the service account cannot create it and an unprivileged client cannot either.
        var registration = Path.GetDirectoryName(DaemonRegistration.DefaultPath)!;
        Directory.CreateDirectory(registration);

        var writable = await ServiceControl
            .GrantWriteAsync(registration, WindowsServiceHost.Account, cancellationToken)
            .ConfigureAwait(false);
        reporter.Detail(writable is null
            ? $"granted write on {registration}"
            : $"could not grant write on {registration}: {writable}");

        if (writable is not null)
        {
            reporter.Failure("the service could not record where it can be reached.");
            reporter.Detail("clients would fall back to the default port and miss a custom one");
            return 1;
        }

        // The log directory is machine-wide for the same reason as the discovery note: a service's
        // own %LOCALAPPDATA% is under C:\Windows\ServiceProfiles, where nobody would find it.
        var logs = LogPaths.ServiceDirectory;
        Directory.CreateDirectory(logs);

        var loggable = await ServiceControl
            .GrantWriteAsync(logs, WindowsServiceHost.Account, cancellationToken)
            .ConfigureAwait(false);
        reporter.Detail(loggable is null
            ? $"granted write on {logs}"
            : $"could not grant write on {logs}: {loggable}");

        if (loggable is not null)
        {
            // Not fatal. A daemon that refuses to run because it cannot keep a diary is worse than
            // one that runs and says so; the console and the event log still carry the same events.
            reporter.Detail("the service will run without a log file");
        }

        // Registering the event source is what makes entries read "Rodel.Inference" in Event Viewer
        // instead of ".NET Runtime" — measured: without it the framework falls back to a generic
        // source, so the entries are there but cannot be filtered for. The registry key is under
        // HKLM and this is the only elevated moment in the product's life.
        var source = await ServiceControl
            .RegisterEventSourceAsync(WindowsServiceHost.ServiceName, cancellationToken)
            .ConfigureAwait(false);
        reporter.Detail(source is null
            ? $"registered the event source {WindowsServiceHost.ServiceName}"
            : $"could not register the event source: {source}");

        var commandLine = WindowsServiceHost.BuildCommandLine(executable, settings);
        var failure = await ServiceControl
            .CreateAsync(
                WindowsServiceHost.ServiceName,
                WindowsServiceHost.DisplayName,
                commandLine,
                WindowsServiceHost.Account,
                cancellationToken)
            .ConfigureAwait(false);

        if (failure is not null)
        {
            reporter.Failure($"could not register the service: {failure}");
            return 1;
        }

        Console.WriteLine();
        reporter.Section("Installed");
        reporter.Detail("start it with:  Start-Service RodelInference");
        reporter.Detail("stop it with:   Stop-Service RodelInference");
        reporter.Detail("check it with:  rin doctor");

        // The paths are fixed at this moment. Saying so is what stops the drift being invisible
        // later: a user who moves their store afterwards has a service still serving the old one,
        // and `rin doctor` reports that disagreement rather than leaving it to be discovered.
        Console.WriteLine();
        reporter.Detail("the service is pinned to the paths above; re-run install after moving the store");

        return 0;
    }

    /// <summary>
    /// Removes the service registration.
    /// </summary>
    /// <param name="cancellationToken">Cancels waiting for the service to stop.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> UninstallAsync(CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!OperatingSystem.IsWindows())
        {
            reporter.Failure("services are a Windows feature.");
            return 2;
        }

        if (!IsElevated())
        {
            reporter.Failure("removing a service needs an elevated prompt.");
            reporter.Detail("run this from a terminal started as administrator");
            return 2;
        }

        var state = ServiceControl.Describe(WindowsServiceHost.ServiceName);
        if (state is null)
        {
            reporter.Detail($"{WindowsServiceHost.ServiceName} is not registered");
            return 0;
        }

        // Stopped before it is deleted, and the stop is awaited. A registration removed while the
        // process is still alive leaves the daemon holding the port and its worker processes
        // holding device memory, which is Foundry Local #146 exactly. Anything that is not already
        // stopped is stopped, which covers paused and still-starting as well as running.
        if (state is not "Stopped")
        {
            reporter.Detail("stopping the service");
            var stopped = await ServiceControl
                .StopAsync(WindowsServiceHost.ServiceName, cancellationToken)
                .ConfigureAwait(false);

            if (!stopped)
            {
                reporter.Failure("the service did not stop; not removing it.");
                reporter.Detail("a registration removed while the process lives leaves it holding the port");
                return 1;
            }
        }

        var failure = await ServiceControl
            .DeleteAsync(WindowsServiceHost.ServiceName, cancellationToken)
            .ConfigureAwait(false);
        if (failure is not null)
        {
            reporter.Failure($"could not remove the service: {failure}");
            return 1;
        }

        reporter.Detail($"{WindowsServiceHost.ServiceName} removed");

        // The event source outlives the service otherwise, and a stale source makes Event Viewer
        // offer a filter for something that can no longer write.
        var source = await ServiceControl
            .UnregisterEventSourceAsync(WindowsServiceHost.ServiceName, cancellationToken)
            .ConfigureAwait(false);
        reporter.Detail(source is null
            ? "event source removed"
            : $"could not remove the event source: {source}");

        // Left in place deliberately. Models are the expensive thing on this machine and removing a
        // service is not a statement about them; ollama's uninstaller asks separately for the same
        // reason. The log is kept for the same reason a crash report is: it describes what happened
        // before the uninstall, which is often why the uninstall is happening.
        reporter.Detail("models, backends and logs were left where they are");
        return 0;
    }

    private static bool IsElevated()
    {
        using var identity = System.Security.Principal.WindowsIdentity.GetCurrent();
        var principal = new System.Security.Principal.WindowsPrincipal(identity);
        return principal.IsInRole(System.Security.Principal.WindowsBuiltInRole.Administrator);
    }
}
