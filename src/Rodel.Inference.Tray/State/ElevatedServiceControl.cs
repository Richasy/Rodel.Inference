// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>What happened when the tray asked to start or stop the service.</summary>
internal enum ServiceRequestResult
{
    /// <summary>The Service Control Manager accepted the request.</summary>
    Accepted,

    /// <summary>The user dismissed the elevation prompt.</summary>
    Declined,

    /// <summary>The request could not be made.</summary>
    Failed,
}

/// <summary>
/// Starts and stops the Windows service, with the elevation that requires.
/// </summary>
/// <remarks>
/// <para>
/// The tray runs as the logged-on user and the service is machine-wide, so the Service Control
/// Manager refuses a start or a stop from here. Three answers exist to that, and every product
/// facing it picks one: relaunch elevated on demand through a UAC prompt (PowerToys' "Restart as
/// administrator"), install a privileged helper service that exposes a narrow channel (Docker
/// Desktop's <c>com.docker.service</c> over a named pipe gated to a group), or show the state
/// read-only and print the command.
/// </para>
/// <para>
/// This takes the first. The whole point of a tray is to be the layer that needs no terminal, so
/// answering a click with "open an elevated PowerShell and type Start-Service" would defeat the
/// feature; and a permanent privileged helper is a large, permanent attack surface bought for two
/// verbs. A prompt is one click, it is the interaction Windows users already associate with
/// changing a service, and it is honest about what is being changed.
/// </para>
/// <para>
/// It runs <c>sc.exe</c> rather than a command of ours, so no new CLI surface is invented for the
/// tray's benefit — <c>rin service</c> deliberately has only <c>install</c> and <c>uninstall</c>,
/// on the grounds that <c>Start-Service</c> already exists and works.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static unsafe class ElevatedServiceControl
{
    /// <summary>Asks the Service Control Manager to start the service.</summary>
    /// <returns>What happened.</returns>
    public static ServiceRequestResult Start() => Run("start");

    /// <summary>Asks the Service Control Manager to stop the service.</summary>
    /// <returns>What happened.</returns>
    public static ServiceRequestResult Stop() => Run("stop");

    private static ServiceRequestResult Run(string verb)
    {
        fixed (char* runas = "runas")
        fixed (char* file = "sc.exe")
        fixed (char* parameters = $"{verb} {DaemonEndpoint.WindowsServiceName}")
        {
            var info = new Win32.SHELLEXECUTEINFOW
            {
                Size = (uint)sizeof(Win32.SHELLEXECUTEINFOW),
                Mask = Win32.SEE_MASK_FLAG_NO_UI,
                Verb = runas,
                File = file,
                Parameters = parameters,

                // Hidden, because sc.exe is a console program and the user asked to start a
                // service, not to read a console. A window that flashes and vanishes is how
                // ollama's "View logs" ended up opening a blank command line (#11378).
                Show = Win32.SW_HIDE,
            };

            if (Win32.ShellExecuteEx(&info))
            {
                return ServiceRequestResult.Accepted;
            }

            // Declining the prompt is a decision, not a fault, and the tray says so rather than
            // reporting an error the user deliberately caused.
            return Marshal.GetLastWin32Error() == Win32.ERROR_CANCELLED
                ? ServiceRequestResult.Declined
                : ServiceRequestResult.Failed;
        }
    }
}
