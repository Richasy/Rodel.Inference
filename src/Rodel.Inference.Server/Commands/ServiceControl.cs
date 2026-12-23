// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.Versioning;

namespace Rodel.Inference.Server;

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
    internal static readonly TimeSpan DefaultCommandTimeout = TimeSpan.FromSeconds(60);

    internal static readonly TimeSpan AclCommandTimeout = TimeSpan.FromMinutes(5);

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
    /// <param name="cancellationToken">Cancels execution.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// Each <c>key=</c> and its value are separate arguments. <c>sc.exe</c>'s syntax puts a space
    /// after the equals sign, and passing <c>"start= auto"</c> as one argument makes it a single
    /// quoted token that <c>sc</c> rejects with 1639, "invalid start= field" — which reads like the
    /// value is wrong rather than the argument boundary.
    /// </remarks>
    public static Task<string?> CreateAsync(
        string name,
        string displayName,
        string commandLine,
        string account,
        CancellationToken cancellationToken)
        => RunAsync(
            "create",
            [
                name,
                "binPath=", commandLine,
                "DisplayName=", displayName,
                "obj=", account,
                "start=", "auto",
            ],
            cancellationToken);

    /// <summary>Removes a registration.</summary>
    /// <param name="name">The service name.</param>
    /// <param name="cancellationToken">Cancels execution.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    public static Task<string?> DeleteAsync(string name, CancellationToken cancellationToken)
        => RunAsync("delete", [name], cancellationToken);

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
    /// <param name="cancellationToken">Cancels execution.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// A least-privilege service account reaches almost nothing by default — measured here, it could
    /// not even write into the installing user's profile. Without this the daemon starts and then
    /// answers every request with an access error, which is Foundry Local
    /// <a href="https://github.com/microsoft/Foundry-Local/issues/433">#433</a>.
    /// </remarks>
    public static Task<string?> GrantReadAsync(
        string path,
        string account,
        CancellationToken cancellationToken)
    {
        if (!Directory.Exists(path))
        {
            return Task.FromResult<string?>("the directory does not exist yet");
        }

        return ExecuteAsync(
            "icacls.exe",
            [path, "/grant", $"{account}:(OI)(CI)(RX)", "/T", "/Q"],
            AclCommandTimeout,
            cancellationToken);
    }

    /// <summary>
    /// Grants an account modify access to a directory tree.
    /// </summary>
    /// <param name="path">The directory to grant on.</param>
    /// <param name="account">The account to grant to.</param>
    /// <param name="cancellationToken">Cancels execution.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    /// <remarks>
    /// Only the discovery note and the backend payload directory need this. The model store
    /// deliberately does not: a daemon that cannot write into it cannot be talked into filling the
    /// disk with a model nobody asked for.
    /// </remarks>
    public static Task<string?> GrantWriteAsync(
        string path,
        string account,
        CancellationToken cancellationToken)
    {
        if (!Directory.Exists(path))
        {
            return Task.FromResult<string?>("the directory does not exist yet");
        }

        return ExecuteAsync(
            "icacls.exe",
            [path, "/grant", $"{account}:(OI)(CI)(M)", "/T", "/Q"],
            AclCommandTimeout,
            cancellationToken);
    }

    /// <summary>
    /// Registers the Windows event source the daemon logs under.
    /// </summary>
    /// <param name="name">The source name, which is also the service name.</param>
    /// <param name="cancellationToken">Cancels execution.</param>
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
    public static Task<string?> RegisterEventSourceAsync(string name, CancellationToken cancellationToken)
    {
        if (!OperatingSystem.IsWindows())
        {
            return Task.FromResult<string?>("the Windows event log is a Windows feature");
        }

        // reg.exe rather than the registry API: this executable publishes with NativeAOT and the
        // registry surface drags in a dependency for one key written once in a process's lifetime.
        var key = $@"HKLM\SYSTEM\CurrentControlSet\Services\EventLog\Application\{name}";
        return ExecuteAsync(
            "reg.exe",
            [
                "add", key, "/v", "EventMessageFile", "/t", "REG_EXPAND_SZ", "/d",
                @"%SystemRoot%\System32\mscoree.dll", "/f",
            ],
            DefaultCommandTimeout,
            cancellationToken);
    }

    /// <summary>Removes the event source registration.</summary>
    /// <param name="name">The source name.</param>
    /// <param name="cancellationToken">Cancels execution.</param>
    /// <returns>Null on success, otherwise a description of the failure.</returns>
    public static Task<string?> UnregisterEventSourceAsync(string name, CancellationToken cancellationToken)
    {
        if (!OperatingSystem.IsWindows())
        {
            return Task.FromResult<string?>(null);
        }

        var key = $@"HKLM\SYSTEM\CurrentControlSet\Services\EventLog\Application\{name}";
        return ExecuteAsync("reg.exe", ["delete", key, "/f"], DefaultCommandTimeout, cancellationToken);
    }

    /// <summary>
    /// Runs an administrative child tool under <see cref="SupervisedChildProcess"/> while draining
    /// standard output and standard error concurrently within a bounded timeout.
    /// </summary>
    internal static async Task<string?> ExecuteAsync(
        string fileName,
        string[] arguments,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(fileName);
        ArgumentNullException.ThrowIfNull(arguments);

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

        SupervisedChildProcess child;
        try
        {
            child = SupervisedChildProcess.Start(
                start,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = true,
                    DrainStandardError = true,
                    StdoutTail = new DiagnosticTail(maxLines: 64, maxTotalChars: 8192),
                    StderrTail = new DiagnosticTail(maxLines: 64, maxTotalChars: 8192),
                });
        }
        catch (Exception failure) when (failure is Win32Exception or InvalidOperationException or IOException)
        {
            return $"could not run {fileName}: {failure.Message}";
        }

        await using (child.ConfigureAwait(false))
        {
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            deadline.CancelAfter(timeout);

            int exitCode;
            try
            {
                exitCode = await child.WaitForExitAsync(deadline.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                await child.TerminateAndWaitAsync().ConfigureAwait(false);
                if (cancellationToken.IsCancellationRequested)
                {
                    throw;
                }

                return string.Create(
                    CultureInfo.InvariantCulture,
                    $"{fileName} did not finish within {timeout.TotalSeconds:F0} seconds and was stopped.");
            }

            // Reap any lingering descendant holding inherited pipes and finish draining both streams.
            await child.TerminateAndWaitAsync().ConfigureAwait(false);

            if (exitCode == 0)
            {
                return null;
            }

            var stdout = child.StdoutTail?.Snapshot() ?? string.Empty;
            var stderr = child.StderrTail?.Snapshot() ?? string.Empty;
            var combined = string.Join(
                " ",
                new[] { stdout, stderr }
                    .Select(text => text.ReplaceLineEndings(" ").Trim())
                    .Where(text => text.Length > 0));

            return combined.Length > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{fileName} exited with {exitCode}. {combined}")
                : string.Create(CultureInfo.InvariantCulture, $"{fileName} exited with {exitCode}.");
        }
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

    private static Task<string?> RunAsync(string verb, string[] arguments, CancellationToken cancellationToken)
        => ExecuteAsync("sc.exe", [verb, .. arguments], DefaultCommandTimeout, cancellationToken);
}
