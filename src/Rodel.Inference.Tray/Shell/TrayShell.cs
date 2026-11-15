// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// The two Shell calls the notification area is reached through.
/// </summary>
/// <remarks>
/// A seam this narrow exists for one reason: the sequence of commands sent to the Shell is the part
/// of a tray that unit tests otherwise cannot see, and it is also the part that is wrong most often.
/// A recording implementation lets the add, the mandatory version selection, the Explorer-restart
/// recovery and the removal on exit be asserted exactly, with no Shell, no icon and no desktop.
/// </remarks>
internal interface ITrayShell
{
    /// <summary>Sends one <c>NIM_*</c> command.</summary>
    /// <param name="command">The command.</param>
    /// <param name="data">The record it applies to.</param>
    /// <returns>Whether the Shell accepted it.</returns>
    bool Notify(uint command, ref Win32.NOTIFYICONDATAW data);

    /// <summary>Asks where the icon currently is on screen.</summary>
    /// <param name="window">The callback window.</param>
    /// <param name="item">The icon's stable identity.</param>
    /// <param name="rect">The icon's screen rectangle.</param>
    /// <returns>Whether the Shell could answer.</returns>
    bool TryGetRect(nint window, Guid item, out Win32.RECT rect);
}

/// <summary>The real Shell.</summary>
[SupportedOSPlatform("windows")]
internal sealed unsafe class ShellTrayApi : ITrayShell
{
    public static ShellTrayApi Instance { get; } = new();

    private ShellTrayApi()
    {
    }

    public bool Notify(uint command, ref Win32.NOTIFYICONDATAW data)
    {
        fixed (Win32.NOTIFYICONDATAW* native = &data)
        {
            return Win32.ShellNotifyIcon(command, native);
        }
    }

    public bool TryGetRect(nint window, Guid item, out Win32.RECT rect)
    {
        var identifier = new Win32.NOTIFYICONIDENTIFIER
        {
            Size = (uint)sizeof(Win32.NOTIFYICONIDENTIFIER),
            Window = window,
            Item = item,
        };

        rect = default;
        fixed (Win32.RECT* bounds = &rect)
        {
            return Win32.ShellNotifyIconGetRect(&identifier, bounds) >= 0;
        }
    }
}

/// <summary>What the Shell said happened to the icon.</summary>
/// <param name="Notification">The notification code.</param>
/// <param name="IconId">Which icon it concerns.</param>
/// <param name="X">Screen x, when the Shell supplied one.</param>
/// <param name="Y">Screen y, when the Shell supplied one.</param>
/// <param name="HasPosition">Whether a position was supplied at all.</param>
internal readonly record struct TrayCallback(uint Notification, ushort IconId, int X, int Y, bool HasPosition);

/// <summary>Unpacks a version-4 notification-area callback.</summary>
/// <remarks>
/// Version 4 packs four values into the two message parameters, and the packing is not obvious:
/// the notification is the <em>low</em> word of <c>lParam</c>, the icon id is the <em>high</em>
/// word of the same parameter, and <c>wParam</c> carries the screen point as two signed 16-bit
/// halves. A keyboard invocation supplies no point and arrives as <c>(-1, -1)</c>, which is a real
/// coordinate pair in the wrong hands. Isolating it here makes all of that assertable.
/// </remarks>
internal static class TrayCallbackDecoder
{
    /// <summary>Decodes one callback.</summary>
    /// <param name="wparam">The message's <c>wParam</c>.</param>
    /// <param name="lparam">The message's <c>lParam</c>.</param>
    /// <returns>The decoded callback.</returns>
    public static TrayCallback Decode(nuint wparam, nint lparam)
    {
        var packed = (nuint)lparam;
        var notification = (uint)(packed & 0xFFFF);
        var iconId = (ushort)((packed >> 16) & 0xFFFF);

        var x = unchecked((short)(wparam & 0xFFFF));
        var y = unchecked((short)((wparam >> 16) & 0xFFFF));
        var hasPosition = x != -1 || y != -1;

        return new TrayCallback(notification, iconId, x, y, hasPosition);
    }
}
