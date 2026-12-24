// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.Versioning;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tray;

/// <summary>
/// One notification-area icon, and the command sequence that keeps it on screen.
/// </summary>
/// <remarks>
/// <para>
/// Three rules here are the difference between an icon that survives a normal Windows session and
/// one that quietly disappears, and none of them is discoverable from the API's shape:
/// </para>
/// <list type="number">
///   <item><description>
///     <b>The version has to be reselected after every add.</b> <c>NOTIFYICON_VERSION_4</c> is what
///     delivers the click's screen coordinates and the icon id; it is not persistent and
///     <c>NIM_MODIFY</c> does not carry it, so an Explorer-restart recovery that adds without
///     reselecting leaves an icon whose callbacks decode to nonsense. ollama never selects it at
///     all.
///   </description></item>
///   <item><description>
///     <b>A stale registration is deleted before adding.</b> The identity is a stable GUID, so a
///     previous run that ended abnormally can still be holding it. Deleting an icon that does not
///     exist fails harmlessly, which is exactly the property that makes the add retryable.
///   </description></item>
///   <item><description>
///     <b>The icon is deleted on the way out.</b> Without it the Shell keeps a ghost entry that
///     only disappears when the user hovers over it — the duplicate/zombie icons in Jan
///     <a href="https://github.com/janhq/jan/issues/2305">#2305</a>.
///   </description></item>
/// </list>
/// <para>
/// The recovery path is the reason <see cref="TrayWindow"/> is a top-level window rather than a
/// message-only one: <c>TaskbarCreated</c> is a broadcast, and message-only windows do not receive
/// broadcasts.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed class NotifyIcon : IDisposable
{
    /// <summary>The longest tooltip the Shell will store, in UTF-16 code units.</summary>
    /// <remarks>
    /// The field is 128 units including the terminator. Text is composed to fit rather than handed
    /// over long and silently cut, because the tooltip is also the icon's accessible name.
    /// </remarks>
    public const int MaxToolTipLength = 127;

    private const uint IconId = 1;

    private readonly ITrayShell _shell;
    private readonly nint _window;
    private nint _icon;
    private string _toolTip = string.Empty;
    private bool _disposed;

    /// <summary>Creates the icon, without showing it.</summary>
    /// <param name="shell">The Shell to talk to.</param>
    /// <param name="window">The window that receives its callbacks.</param>
    /// <param name="identity">A string that names this icon for the lifetime of the product.</param>
    public NotifyIcon(ITrayShell shell, nint window, string identity)
    {
        ArgumentNullException.ThrowIfNull(shell);
        ArgumentException.ThrowIfNullOrWhiteSpace(identity);

        _shell = shell;
        _window = window;
        Item = StableId(identity);
    }

    /// <summary>Whether the icon is meant to be shown in the notification area.</summary>
    /// <remarks>
    /// Separate from <see cref="Registered"/> so a transient Shell refusal at logon or after an
    /// Explorer restart never causes the tray to give up on showing the icon.
    /// </remarks>
    public bool DesiredVisible { get; private set; }

    /// <summary>Whether the Shell has confirmed registration of the icon.</summary>
    public bool Registered { get; private set; }

    /// <summary>Whether the icon is currently registered and visible in the notification area.</summary>
    public bool Visible => Registered;

    /// <summary>The identity the Shell knows this icon by.</summary>
    public Guid Item { get; }

    /// <summary>Why the last registration, update, or recovery attempt failed, or null.</summary>
    /// <remarks>
    /// Recorded rather than thrown. A failed attempt leaves <see cref="DesiredVisible"/> set so
    /// subsequent retries or broadcasts can restore it; taking the process down instead would turn
    /// a transient Shell state into a lost tray.
    /// </remarks>
    public string? LastRecoveryError { get; private set; }

    /// <summary>
    /// Derives the icon's stable identity from a name.
    /// </summary>
    /// <param name="identity">The name.</param>
    /// <returns>A GUID that is the same on every run and every machine.</returns>
    /// <remarks>
    /// A stable GUID rather than a window handle and an id: the pair changes every run, so Windows
    /// treats each run as a new icon and the user's decision to promote it out of the overflow area
    /// is forgotten every time.
    /// </remarks>
    public static Guid StableId(string identity)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(identity);

        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(identity.Trim().ToLowerInvariant()));
        var bytes = hash.AsSpan(0, 16).ToArray();

        // Index 7 rather than 6: .NET reads the first three fields of a GUID little-endian, so the
        // byte carrying the RFC version nibble is the high half of the third field.
        bytes[7] = (byte)((bytes[7] & 0x0F) | 0x50);
        bytes[8] = (byte)((bytes[8] & 0x3F) | 0x80);
        return new Guid(bytes);
    }

    /// <summary>Puts the icon on screen, or updates it if it is already registered.</summary>
    /// <param name="icon">The icon handle to display; ownership stays with the caller.</param>
    /// <param name="toolTip">The tooltip, which must already fit.</param>
    /// <returns>Whether the Shell accepted it.</returns>
    public bool Show(nint icon, string toolTip)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateToolTip(toolTip);

        _icon = icon;
        _toolTip = toolTip;
        DesiredVisible = true;

        if (Registered)
        {
            if (Modify())
            {
                LastRecoveryError = null;
                return true;
            }

            Registered = false;
            LastRecoveryError = "the Shell refused to update the notification-area icon";
            return false;
        }

        if (!Add(deleteStale: true))
        {
            Registered = false;
            LastRecoveryError = "the Shell refused to register the notification-area icon";
            return false;
        }

        Registered = true;
        LastRecoveryError = null;
        return true;
    }

    /// <summary>
    /// Records the latest icon handle and tooltip without sending a Shell command.
    /// </summary>
    /// <param name="icon">The icon handle to display when registered.</param>
    /// <param name="toolTip">The tooltip, which must already fit.</param>
    public void SetPendingState(nint icon, string toolTip)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateToolTip(toolTip);

        _icon = icon;
        _toolTip = toolTip;
    }

    /// <summary>Changes the icon and tooltip of an icon already on screen.</summary>
    /// <param name="icon">The icon handle to display.</param>
    /// <param name="toolTip">The tooltip.</param>
    /// <returns>Whether the Shell accepted it.</returns>
    public bool Update(nint icon, string toolTip) => Show(icon, toolTip);

    /// <summary>
    /// Re-adds the icon after Explorer restarted or a previous registration failed.
    /// </summary>
    /// <returns>Whether the icon is on screen again.</returns>
    /// <remarks>
    /// A new Explorer has no memory of any icon, so this is an add and not a modify — and the
    /// version has to be reselected with it.
    /// </remarks>
    public bool Recover()
    {
        if (_disposed || !DesiredVisible)
        {
            return false;
        }

        Registered = false;

        // The old registration is gone with the old Explorer, but deleting first keeps this the
        // same sequence as a first add, so there is one path to get wrong instead of two.
        Delete();

        if (Add(deleteStale: false))
        {
            Registered = true;
            LastRecoveryError = null;
            return true;
        }

        Registered = false;
        LastRecoveryError = "the Shell refused to restore the notification-area icon";
        return false;
    }

    /// <summary>Removes the icon from the notification area.</summary>
    public void Hide()
    {
        if (!DesiredVisible && !Registered)
        {
            return;
        }

        if (Registered)
        {
            Delete();
        }

        DesiredVisible = false;
        Registered = false;
        LastRecoveryError = null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Hide();
    }

    private static void ValidateToolTip(string toolTip)
    {
        ArgumentNullException.ThrowIfNull(toolTip);

        if (toolTip.Length > MaxToolTipLength)
        {
            throw new ArgumentException(
                $"A notification-area tooltip is at most {MaxToolTipLength} UTF-16 code units.",
                nameof(toolTip));
        }
    }

    private bool Add(bool deleteStale)
    {
        if (deleteStale)
        {
            Delete();
        }

        var data = Create(Win32.NIF_MESSAGE | Win32.NIF_ICON | Win32.NIF_TIP | Win32.NIF_GUID | Win32.NIF_SHOWTIP);
        if (!_shell.Notify(Win32.NIM_ADD, ref data))
        {
            return false;
        }

        var version = Create(Win32.NIF_GUID);
        version.VersionOrTimeout = Win32.NOTIFYICON_VERSION_4;
        if (_shell.Notify(Win32.NIM_SETVERSION, ref version))
        {
            return true;
        }

        // Version 4 is not optional: without it the callback carries neither a screen position nor
        // the icon id, so an icon that could not select it is worse than no icon.
        Delete();
        return false;
    }

    private bool Modify()
    {
        var data = Create(Win32.NIF_ICON | Win32.NIF_TIP | Win32.NIF_GUID | Win32.NIF_SHOWTIP);
        return _shell.Notify(Win32.NIM_MODIFY, ref data);
    }

    private void Delete()
    {
        var data = Create(Win32.NIF_GUID);
        _ = _shell.Notify(Win32.NIM_DELETE, ref data);
    }

    private unsafe Win32.NOTIFYICONDATAW Create(uint flags)
    {
        var data = new Win32.NOTIFYICONDATAW
        {
            Size = (uint)sizeof(Win32.NOTIFYICONDATAW),
            Window = _window,
            Id = IconId,
            Flags = flags,
            CallbackMessage = Win32.TrayCallbackMessage,
            Icon = _icon,
            Item = Item,
        };

        var tip = _toolTip.AsSpan();
        for (var i = 0; i < tip.Length; i++)
        {
            data.Tip[i] = tip[i];
        }

        data.Tip[tip.Length] = '\0';
        return data;
    }
}
