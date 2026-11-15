// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Diagnostics;
using System.Globalization;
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
    /// Registers the service, pinned to the paths this user resolves right now.
    /// </summary>
    /// <param name="host">The interface the service should bind.</param>
    /// <param name="port">The port it should listen on.</param>
    /// <param name="apiKey">A token callers must present, if any.</param>
    /// <param name="cancellationToken">Cancels reading the configuration.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> InstallAsync(
        string? host,
        int port,
        string? apiKey,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!OperatingSystem.IsWindows())
        {
            reporter.Failure("services are a Windows feature; run `rin serve` instead.");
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
            reporter.Detail($"remove it first with: rin service uninstall");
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
            host is { Length: > 0 } ? host : "127.0.0.1",
            port,
            context.Paths.Models.Path,
            context.Paths.Runtimes.Path,
            apiKey);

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
            (settings.ModelsPath, ServiceControl.GrantRead(settings.ModelsPath, WindowsServiceHost.Account), "read"),
            (settings.RuntimesPath, ServiceControl.GrantWrite(settings.RuntimesPath, WindowsServiceHost.Account), "write"),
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

        var writable = ServiceControl.GrantWrite(registration, WindowsServiceHost.Account);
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

        var loggable = ServiceControl.GrantWrite(logs, WindowsServiceHost.Account);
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
        var source = ServiceControl.RegisterEventSource(WindowsServiceHost.ServiceName);
        reporter.Detail(source is null
            ? $"registered the event source {WindowsServiceHost.ServiceName}"
            : $"could not register the event source: {source}");

        var commandLine = WindowsServiceHost.BuildCommandLine(executable, settings);
        var failure = ServiceControl.Create(
            WindowsServiceHost.ServiceName,
            WindowsServiceHost.DisplayName,
            commandLine,
            WindowsServiceHost.Account);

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

        var failure = ServiceControl.Delete(WindowsServiceHost.ServiceName);
        if (failure is not null)
        {
            reporter.Failure($"could not remove the service: {failure}");
            return 1;
        }

        reporter.Detail($"{WindowsServiceHost.ServiceName} removed");

        // The event source outlives the service otherwise, and a stale source makes Event Viewer
        // offer a filter for something that can no longer write.
        var source = ServiceControl.UnregisterEventSource(WindowsServiceHost.ServiceName);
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

/// <summary>
/// The Service Control Manager operations this needs, and no more.
/// </summary>
/// <remarks>
/// <c>sc.exe</c> rather than P/Invoke into <c>advapi32</c>. Registration happens once per machine,
/// from an elevated prompt, with a human watching — the cost of a child process is irrelevant, and
/// five more interop declarations in a NativeAOT binary is a permanent price for a one-off
/// operation. Exit codes are used rather than output text, because <c>sc.exe</c>'s messages are
/// localized and this machine reports them in Chinese.
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class ServiceControl
{
    /// <summary>Describes a registered service, or null when there is none.</summary>
    /// <param name="name">The service name.</param>
    /// <returns>Its status text, or null when it is not registered.</returns>
    /// <remarks>
    /// The only query here. Separate <c>Exists</c> and <c>IsRunning</c> helpers were both this
    /// question asked with less information — and asking "is it stopped" rather than "is it running"
    /// is what correctly covers a service that is paused or still starting.
    /// </remarks>
    public static string? Describe(string name)
    {
        using var controller = Find(name);
        return controller?.Status.ToString();
    }

    /// <summary>Registers a service.</summary>
    /// <param name="name">The service name.</param>
    /// <param name="displayName">The name shown in the services list.</param>
    /// <param name="commandLine">The fully quoted command line to launch.</param>
    /// <param name="account">The account to log on as.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// Each <c>key=</c> and its value are separate arguments. <c>sc.exe</c>'s syntax puts a space
    /// after the equals sign, and passing <c>"start= auto"</c> as one argument makes it a single
    /// quoted token that <c>sc</c> rejects with 1639, "invalid start= field" — which reads like the
    /// value is wrong rather than the argument boundary.
    /// </remarks>
    public static string? Create(string name, string displayName, string commandLine, string account)
        => Run(
            "create", name,
            "binPath=", commandLine,
            "DisplayName=", displayName,
            "obj=", account,
            "start=", "auto");

    /// <summary>Removes a registration.</summary>
    /// <param name="name">The service name.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    public static string? Delete(string name) => Run("delete", name);

    /// <summary>
    /// Stops a service and waits for it to actually be stopped.
    /// </summary>
    /// <param name="name">The service name.</param>
    /// <param name="cancellationToken">Cancels the wait.</param>
    /// <returns>Whether it reached the stopped state.</returns>
    public static async Task<bool> StopAsync(string name, CancellationToken cancellationToken)
    {
        using var controller = Find(name);
        if (controller is null)
        {
            return true;
        }

        try
        {
            controller.Stop();
        }
        catch (InvalidOperationException)
        {
            return false;
        }

        // Polled rather than using the blocking overload, so a cancelled uninstall does not hold
        // the terminal. The engine's own teardown is bounded by the scheduler, which kills worker
        // process trees rather than waiting on them.
        for (var i = 0; i < 60; i++)
        {
            controller.Refresh();
            if (controller.Status is System.ServiceProcess.ServiceControllerStatus.Stopped)
            {
                return true;
            }

            await Task.Delay(TimeSpan.FromMilliseconds(500), cancellationToken).ConfigureAwait(false);
        }

        return false;
    }

    /// <summary>
    /// Grants an account read and execute access to a directory tree.
    /// </summary>
    /// <param name="path">The directory to grant on.</param>
    /// <param name="account">The account to grant to.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// A least-privilege service account reaches almost nothing by default — measured here, it could
    /// not even write into the installing user's profile. Without this the daemon starts and then
    /// answers every request with an access error, which is Foundry Local
    /// <a href="https://github.com/microsoft/Foundry-Local/issues/433">#433</a>.
    /// </remarks>
    public static string? GrantRead(string path, string account)
    {
        if (!Directory.Exists(path))
        {
            return "the directory does not exist yet";
        }

        return Execute("icacls.exe", [path, "/grant", $"{account}:(OI)(CI)(RX)", "/T", "/Q"]);
    }

    /// <summary>
    /// Grants an account modify access to a directory tree.
    /// </summary>
    /// <param name="path">The directory to grant on.</param>
    /// <param name="account">The account to grant to.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// Only the discovery note and the backend payload directory need this. The model store
    /// deliberately does not: a daemon that cannot write into it cannot be talked into filling the
    /// disk with a model nobody asked for.
    /// </remarks>
    public static string? GrantWrite(string path, string account)
    {
        if (!Directory.Exists(path))
        {
            return "the directory does not exist yet";
        }

        return Execute("icacls.exe", [path, "/grant", $"{account}:(OI)(CI)(M)", "/T", "/Q"]);
    }

    /// <summary>
    /// Registers the Windows event source the daemon logs under.
    /// </summary>
    /// <param name="name">The source name, which is also the service name.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// <para>
    /// Without this, the framework's event log provider falls back to a generic source and every
    /// entry is attributed to <c>.NET Runtime</c> — measured on this machine. The entries are still
    /// written and still readable, so failing here is reported and not fatal.
    /// </para>
    /// <para>
    /// The key lives under <c>HKLM</c>, which the service account cannot write and an unprivileged
    /// user cannot either. Installation is the one moment this product is elevated.
    /// </para>
    /// </remarks>
    public static string? RegisterEventSource(string name)
    {
        if (!OperatingSystem.IsWindows())
        {
            return "the Windows event log is a Windows feature";
        }

        // reg.exe rather than the registry API: this executable publishes with NativeAOT and the
        // registry surface drags in a dependency for one key written once in a process's lifetime.
        var key = $@"HKLM\SYSTEM\CurrentControlSet\Services\EventLog\Application\{name}";
        return Execute("reg.exe", ["add", key, "/v", "EventMessageFile", "/t", "REG_EXPAND_SZ", "/d",
            @"%SystemRoot%\System32\mscoree.dll", "/f"]);
    }

    /// <summary>Removes the event source registration.</summary>
    /// <param name="name">The source name.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    public static string? UnregisterEventSource(string name)
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        var key = $@"HKLM\SYSTEM\CurrentControlSet\Services\EventLog\Application\{name}";
        return Execute("reg.exe", ["delete", key, "/f"]);
    }

    private static System.ServiceProcess.ServiceController? Find(string name)
    {
        var controller = new System.ServiceProcess.ServiceController(name);
        try
        {
            _ = controller.Status;
            return controller;
        }
        catch (InvalidOperationException)
        {
            controller.Dispose();
            return null;
        }
    }

    private static string? Run(string verb, params string[] arguments)
        => Execute("sc.exe", [verb, .. arguments]);

    private static string? Execute(string fileName, string[] arguments)
    {
        var start = new ProcessStartInfo(fileName)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        using var process = Process.Start(start);
        if (process is null)
        {
            return $"could not run {fileName}";
        }

        var output = process.StandardOutput.ReadToEnd() + process.StandardError.ReadToEnd();
        process.WaitForExit();

        return process.ExitCode == 0
            ? null
            : string.Create(
                CultureInfo.InvariantCulture,
                $"{fileName} exited with {process.ExitCode}. {output.ReplaceLineEndings(" ").Trim()}");
    }
}
