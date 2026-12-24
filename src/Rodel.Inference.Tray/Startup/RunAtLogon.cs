// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>Whether the tray starts with Windows, and who decided.</summary>
internal enum LogonState
{
    /// <summary>Nothing is registered.</summary>
    Off,

    /// <summary>Registered and allowed to run.</summary>
    On,

    /// <summary>Registered, but the user switched it off in Windows' own Startup Apps settings.</summary>
    BlockedByWindows,
}

/// <summary>
/// The tray's run-at-logon registration.
/// </summary>
/// <remarks>
/// <para>
/// <b>Off until asked for.</b> This is the single most complained-about behaviour in comparable
/// products, and the complaints are lopsided: ollama
/// <a href="https://github.com/ollama/ollama/issues/162">#162</a> — "Don't automatically start on
/// startup" — has 120 reactions and is still open years later, and
/// <a href="https://github.com/ollama/ollama/issues/8783">#8783</a>, "Auto-Starts on Windows
/// Without User Permission", was closed and then reopened as
/// <a href="https://github.com/ollama/ollama/issues/14237">#14237</a> because people kept asking.
/// LM Studio's updater re-adding itself every release is
/// <a href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/209">#209</a> at 29
/// reactions. Nothing here writes anything until a menu item is clicked.
/// </para>
/// <para>
/// <b>The <c>Run</c> key, not a Startup shortcut.</b> A shortcut needs <c>IShellLink</c>, which is
/// COM, which under NativeAOT means source-generated COM interfaces or hand-built vtables — real
/// work for no gain. A registry value is in-box and needs neither. Task Scheduler was rejected for
/// a different reason: an entry made there does not appear in Settings, Startup Apps, so the user
/// cannot see or switch off the thing they went looking for.
/// </para>
/// <para>
/// <b>Windows' own switch wins.</b> When the user disables an entry in Settings or Task Manager,
/// Windows leaves the <c>Run</c> value alone and records the decision separately, in
/// <c>StartupApproved\Run</c>, as a binary blob whose first byte is 2 for enabled and 3 for
/// disabled. A tray that only reads <c>Run</c> would show a tick next to something Windows is not
/// going to launch; one that rewrote <c>Run</c> to "fix" it would be LM Studio
/// <a href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/303">#303</a>, which
/// reactivates itself after the user turns it off. This reads that key and reports it instead.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class RunAtLogon
{
    /// <summary>The value name written under <c>Run</c>, and shown by Windows in Startup Apps.</summary>
    public const string EntryName = "Rodel.Inference Tray";

    private const string RunKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
    private const string ApprovedKey = @"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";

    /// <summary>
    /// Decides the state from what the two registry values hold.
    /// </summary>
    /// <param name="command">The <c>Run</c> value, or null when there is none.</param>
    /// <param name="approval">The <c>StartupApproved\Run</c> value, or null when there is none.</param>
    /// <returns>The state.</returns>
    /// <remarks>
    /// Separated from the registry so the three-way outcome can be asserted directly. An absent
    /// approval means enabled: Windows only writes one once the user has changed something.
    /// </remarks>
    public static LogonState Interpret(string? command, byte[]? approval)
    {
        if (string.IsNullOrWhiteSpace(command))
        {
            return LogonState.Off;
        }

        return approval is { Length: > 0 } && approval[0] is not (2 or 6)
            ? LogonState.BlockedByWindows
            : LogonState.On;
    }

    /// <summary>Reads the current state.</summary>
    /// <returns>The state.</returns>
    public static LogonState Read()
    {
        try
        {
            using var run = Registry.CurrentUser.OpenSubKey(RunKey, writable: false);
            using var approved = Registry.CurrentUser.OpenSubKey(ApprovedKey, writable: false);

            return Interpret(
                run?.GetValue(EntryName) as string,
                approved?.GetValue(EntryName) as byte[]);
        }
        catch (Exception failure) when (failure is System.Security.SecurityException or UnauthorizedAccessException)
        {
            return LogonState.Off;
        }
    }

    /// <summary>
    /// Registers or removes the entry.
    /// </summary>
    /// <param name="enabled">Whether the tray should start with Windows.</param>
    /// <param name="executablePath">The tray executable to register.</param>
    /// <returns>Null on success, otherwise why it could not be done.</returns>
    /// <remarks>
    /// Turning it off deletes the <c>Run</c> value and leaves <c>StartupApproved</c> alone. Windows
    /// owns that key; a stale approval for a value that no longer exists is inert, and writing to it
    /// would be this process telling Windows what the user chose.
    /// </remarks>
    public static string? Write(bool enabled, string executablePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(executablePath);

        try
        {
            using var run = Registry.CurrentUser.CreateSubKey(RunKey, writable: true);
            if (run is null)
            {
                return "the Run key could not be opened";
            }

            if (enabled)
            {
                // Quoted, always. A path with a space in it is ordinary, and an unquoted command
                // line is correct only on the machines where nobody is watching.
                run.SetValue(EntryName, $"\"{executablePath}\"", RegistryValueKind.String);
            }
            else
            {
                run.DeleteValue(EntryName, throwOnMissingValue: false);
            }

            return null;
        }
        catch (Exception failure) when (failure is System.Security.SecurityException
            or UnauthorizedAccessException
            or IOException)
        {
            return failure.Message;
        }
    }
}
