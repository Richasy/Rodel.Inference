// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>One row of the tray's context menu.</summary>
/// <param name="Command">The identifier reported when it is chosen; 0 for a non-interactive row.</param>
/// <param name="Text">The text, or null for a separator.</param>
/// <param name="Enabled">Whether it can be chosen.</param>
/// <param name="Checked">Whether it shows a check mark.</param>
internal readonly record struct MenuRow(uint Command, string? Text, bool Enabled = true, bool Checked = false)
{
    /// <summary>A divider.</summary>
    public static MenuRow Separator => new(0, null);

    /// <summary>A row that only reports something.</summary>
    /// <param name="text">The text.</param>
    /// <returns>A disabled, uncommanded row.</returns>
    public static MenuRow Caption(string text) => new(0, text, Enabled: false);
}

/// <summary>
/// The native context menu, built fresh every time it opens.
/// </summary>
/// <remarks>
/// <para>
/// Rebuilt rather than mutated because every row is derived from state that may have changed since
/// the last open — which model is resident, whether the service is running, whether Windows has
/// disabled the logon entry. A menu that is updated in place has to have a rule for each field;
/// one that is rebuilt cannot disagree with what was just observed.
/// </para>
/// <para>
/// Two Win32 requirements bracket the call, and both are old enough to be folklore.
/// <c>SetForegroundWindow</c> must be called on the owner first or the menu never dismisses when
/// the user clicks elsewhere, and a message must be posted to the owner afterwards or the menu
/// stays up until the next message arrives. They are documented together in KB135788 and are the
/// reason a tray menu written without them "works" until somebody clicks off it.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class PopupMenu
{
    /// <summary>
    /// Shows the menu and returns when the user has chosen or dismissed it.
    /// </summary>
    /// <param name="owner">The window that owns the menu and receives the command.</param>
    /// <param name="rows">The rows to show.</param>
    /// <param name="x">Screen x.</param>
    /// <param name="y">Screen y.</param>
    /// <returns><see langword="true"/> when the menu tracked successfully.</returns>
    public static bool Show(nint owner, IReadOnlyList<MenuRow> rows, int x, int y)
    {
        ArgumentNullException.ThrowIfNull(rows);

        var menu = Win32.CreatePopupMenu();
        if (menu == 0)
        {
            return false;
        }

        try
        {
            foreach (var row in rows)
            {
                if (row.Text is null)
                {
                    _ = Win32.AppendMenu(menu, Win32.MF_SEPARATOR, 0, null);
                    continue;
                }

                var flags = Win32.MF_STRING;
                if (!row.Enabled)
                {
                    flags |= Win32.MF_GRAYED | Win32.MF_DISABLED;
                }

                if (row.Checked)
                {
                    flags |= Win32.MF_CHECKED;
                }

                _ = Win32.AppendMenu(menu, flags, row.Command, row.Text);
            }

            _ = Win32.SetForegroundWindow(owner);

            // TPM_RETURNCMD is deliberately not used: the command comes back as WM_COMMAND so that
            // the click travels the same path a menu shortcut would, and so the handler runs after
            // the menu has already torn down rather than inside the tracking loop.
            var result = Win32.TrackPopupMenuEx(
                menu,
                Win32.TPM_RIGHTBUTTON | Win32.TPM_BOTTOMALIGN,
                x,
                y,
                owner,
                0);

            // The menu stays on screen until the owner receives another message.
            _ = Win32.PostMessage(owner, Win32.WM_NULL, 0, 0);
            return result != 0;
        }
        finally
        {
            _ = Win32.DestroyMenu(menu);
        }
    }
}
