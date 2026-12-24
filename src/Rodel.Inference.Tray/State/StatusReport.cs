// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.Versioning;
using System.Text;

namespace Rodel.Inference.Tray;

/// <summary>
/// Prints what the tray currently sees, and the menu it would show.
/// </summary>
/// <remarks>
/// <para>
/// A tray is the one component whose entire output is a picture on somebody else's desktop. When a
/// user reports that it shows the wrong thing there is otherwise nothing to ask them for — no log,
/// no command, no way to compare what they see against what the machine is. This prints the
/// observation and then renders <see cref="TrayApplication.BuildMenu"/> itself, so the output is
/// the menu rather than a description of one that could drift from it.
/// </para>
/// <para>
/// It also makes the pipeline verifiable without a desktop: the popup is a real Win32 menu and a
/// real Win32 menu cannot be opened by a process that does not own the foreground, so a machine
/// with nobody at it can still check everything up to the moment of drawing.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class StatusReport
{
    /// <summary>Observes the machine and writes the report.</summary>
    /// <param name="writer">Where to write.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> WriteAsync(TextWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);

        using var observer = new DaemonObserver();
        var observation = await observer.ObserveAsync(includeResidents: true).ConfigureAwait(false);
        var view = TrayStatePolicy.Describe(observation);
        var logon = RunAtLogon.Read();

        writer.WriteLine();
        writer.WriteLine("  Tray");
        writer.WriteLine($"    icon      {view.Condition}");
        writer.WriteLine($"    daemon    {observation.Daemon}");
        writer.WriteLine($"    service   {observation.Service}");
        writer.WriteLine($"    residency {view.Residency}");
        writer.WriteLine($"    endpoint  {observation.Endpoint?.ToString() ?? "unresolved"}");
        writer.WriteLine($"    logon     {Describe(logon)}");
        writer.WriteLine();
        writer.WriteLine("  Menu");

        foreach (var row in TrayApplication.BuildMenu(view, observation.Residents, logon, notice: null))
        {
            writer.WriteLine(Render(row));
        }

        writer.WriteLine();
        return 0;
    }

    /// <summary>
    /// Renders one menu row the way the notification area would show it.
    /// </summary>
    /// <param name="row">The row.</param>
    /// <returns>Its text.</returns>
    public static string Render(MenuRow row)
    {
        if (row.Text is null)
        {
            return "    " + new string('-', 4);
        }

        var text = new StringBuilder("    ");
        text.Append(row.Checked ? "[x] " : row.Command == 0 ? "    " : "[ ] ");
        text.Append(row.Text);

        if (row.Command != 0 && !row.Enabled)
        {
            text.Append("   (unavailable)");
        }

        return text.ToString();
    }

    private static string Describe(LogonState logon) => logon switch
    {
        LogonState.On => "on",
        LogonState.BlockedByWindows => "registered, but turned off in Windows Startup Apps",
        _ => "off",
    };
}
