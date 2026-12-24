// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>Entry point for the notification-area application.</summary>
/// <remarks>
/// <para>
/// A separate executable from <c>rin.exe</c>, and the reason is the subsystem. <c>rin.exe</c> is a
/// console application, so launching it from Explorer or from a logon entry allocates a console
/// window; hiding that window after the fact still flashes one at every sign-in. Turning
/// <c>rin.exe</c> into a GUI-subsystem binary would fix the flash and break the command line,
/// because a GUI process returns the shell prompt immediately and its output then interleaves with
/// whatever the user types next.
/// </para>
/// <para>
/// Single instance, because two of these would put two icons in the notification area — the
/// duplicate-tray-icon class of bug in Jan
/// <a href="https://github.com/janhq/jan/issues/2305">#2305</a>. The mutex is per-session rather
/// than global: the notification area is per-user, so one tray per signed-in user is correct, and a
/// global name would make the second user on a machine unable to run one at all.
/// </para>
/// </remarks>
internal static class Program
{
    private const string InstanceName = @"Local\Rodel.Inference.Tray";

    [SupportedOSPlatform("windows")]
    private static async Task<int> Main(string[] args)
    {
        if (!OperatingSystem.IsWindows())
        {
            Console.Error.WriteLine("The notification area is a Windows feature.");
            return 2;
        }

        // A GUI-subsystem process has no console of its own, so this finds one. Without it
        // `--status` writes into a discarding writer and looks like a hang.
        if (Array.Exists(args, IsStatusFlag))
        {
            _ = ConsoleAttachment.Attach();
            return await StatusReport.WriteAsync(Console.Out).ConfigureAwait(false);
        }

        using var instance = new Mutex(initiallyOwned: true, InstanceName, out var owned);
        if (!owned)
        {
            // Nothing is printed and nothing is shown. The user asked for a tray icon and there
            // already is one; a dialog saying so is noise.
            return 0;
        }

        // Per-monitor v2, so the menu is placed and the icon chosen against the monitor the
        // notification area is actually on. Best effort: an older Windows simply keeps its default.
        _ = Win32.SetProcessDpiAwarenessContext(-4);

        using var application = TrayApplication.Create();
        return application.Run();
    }

    private static bool IsStatusFlag(string argument) =>
        string.Equals(argument, "--status", StringComparison.Ordinal);
}
