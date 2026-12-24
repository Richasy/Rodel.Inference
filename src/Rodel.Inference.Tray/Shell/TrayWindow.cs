// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// The UI message-loop host seam for <see cref="TrayApplication"/>.
/// </summary>
[SupportedOSPlatform("windows")]
internal interface ITrayWindow : IDisposable
{
    /// <summary>Raised when Explorer restarted and the icon has to be re-added.</summary>
    event Action? TaskbarCreated;

    /// <summary>Raised for a Shell notification about the icon.</summary>
    event Action<TrayCallback>? Notified;

    /// <summary>Raised when a menu item was chosen.</summary>
    event Action<uint>? CommandInvoked;

    /// <summary>Raised on every refresh tick.</summary>
    event Action? Tick;

    /// <summary>Raised on the UI thread when a background observation completion was posted.</summary>
    event Action? ObservationReady;

    /// <summary>Raised on the UI thread when a pending menu refresh completed or its short budget elapsed.</summary>
    event Action? MenuReady;

    /// <summary>Raised when the window is going away, before the message loop ends.</summary>
    event Action? Closing;

    /// <summary>The window handle.</summary>
    nint Handle { get; }

    /// <summary>Starts raising <see cref="Tick"/>.</summary>
    /// <param name="interval">How often to raise it.</param>
    void StartTicking(TimeSpan interval);

    /// <summary>Runs the message loop until the window is closed.</summary>
    /// <returns>The exit code.</returns>
    int Run();

    /// <summary>Asks the message loop to end.</summary>
    void Quit();

    /// <summary>
    /// Posts a <see cref="Win32.TrayObservationMessage"/> to wake the UI message thread.
    /// </summary>
    /// <returns><see langword="true"/> when the message was queued.</returns>
    bool PostObservationReady();

    /// <summary>
    /// Posts a <see cref="Win32.TrayMenuReadyMessage"/> to open the popup menu on the UI thread.
    /// </summary>
    /// <returns><see langword="true"/> when the message was queued.</returns>
    bool PostMenuReady();

    /// <summary>Shows the context menu anchored at screen coordinates.</summary>
    /// <param name="rows">The rows to display.</param>
    /// <param name="x">Screen x.</param>
    /// <param name="y">Screen y.</param>
    /// <returns><see langword="true"/> when the menu tracked.</returns>
    bool ShowMenu(IReadOnlyList<MenuRow> rows, int x, int y);

    /// <summary>Asks the Shell where the icon currently sits on screen.</summary>
    /// <param name="item">The icon's stable identity.</param>
    /// <param name="rect">The screen bounds.</param>
    /// <returns><see langword="true"/> when the Shell returned bounds.</returns>
    bool TryGetIconRect(Guid item, out Win32.RECT rect);

    /// <summary>Reads the current cursor position in screen coordinates.</summary>
    /// <returns>The cursor position.</returns>
    (int X, int Y) GetCursorPosition();
}

/// <summary>
/// The hidden window that receives the Shell's callbacks, and the thread that pumps it.
/// </summary>
/// <remarks>
/// <para>
/// <b>Top-level, not message-only.</b> A message-only window (parented to <c>HWND_MESSAGE</c>) is
/// the obvious choice for a window that exists only to receive messages, and it is wrong here:
/// <c>TaskbarCreated</c> is a <em>broadcast</em>, and message-only windows are excluded from
/// broadcasts by design. The icon would then vanish for good the first time Explorer restarted,
/// with nothing in the process aware of it. The window is therefore an ordinary top-level
/// <c>WS_POPUP</c> that is never shown, with <c>WS_EX_TOOLWINDOW</c> to keep it out of Alt+Tab.
/// </para>
/// <para>
/// The window procedure is a static function pointer, because NativeAOT cannot marshal a managed
/// delegate to native code. Only one tray exists per process, so the instance is reached through a
/// static field rather than through <c>GWLP_USERDATA</c>. Nothing may throw out of it: an exception
/// crossing back into Win32 terminates the process with no diagnostic at all.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed unsafe class TrayWindow : ITrayWindow
{
    private const string ClassName = "Rodel.Inference.Tray.Callback";
    private const nuint RefreshTimerId = 1;

    private static TrayWindow? _current;

    private readonly uint _taskbarCreated;
    private nuint _timer;
    private bool _disposed;

    private TrayWindow(nint window, uint taskbarCreated)
    {
        Handle = window;
        _taskbarCreated = taskbarCreated;
    }

    /// <summary>Raised when Explorer restarted and the icon has to be re-added.</summary>
    public event Action? TaskbarCreated;

    /// <summary>Raised for a Shell notification about the icon.</summary>
    public event Action<TrayCallback>? Notified;

    /// <summary>Raised when a menu item was chosen.</summary>
    public event Action<uint>? CommandInvoked;

    /// <summary>Raised on every refresh tick.</summary>
    public event Action? Tick;

    /// <summary>Raised on the UI thread when a background observation completion was posted.</summary>
    public event Action? ObservationReady;

    /// <summary>Raised on the UI thread when a pending menu refresh completed or its short budget elapsed.</summary>
    public event Action? MenuReady;

    /// <summary>Raised when the window is going away, before the message loop ends.</summary>
    public event Action? Closing;

    /// <summary>The window handle.</summary>
    public nint Handle { get; }

    /// <summary>Creates a window instance without registering or creating an OS HWND, for message-routing tests.</summary>
    /// <param name="taskbarCreated">The simulated <c>TaskbarCreated</c> message id.</param>
    /// <returns>An unattached window instance.</returns>
    internal static TrayWindow CreateForDispatchTests(uint taskbarCreated) =>
        new(0, taskbarCreated);

    /// <summary>Registers the class and creates the window.</summary>
    /// <returns>The created window.</returns>
    public static TrayWindow Create()
    {
        var taskbarCreated = Win32.RegisterWindowMessage("TaskbarCreated");
        if (taskbarCreated == 0)
        {
            throw new InvalidOperationException("Could not register the TaskbarCreated message.");
        }

        var instance = Win32.GetModuleHandle(null);

        fixed (char* className = ClassName)
        {
            var windowClass = new Win32.WNDCLASSEXW
            {
                Size = (uint)sizeof(Win32.WNDCLASSEXW),
                WindowProcedure = &WindowProcedure,
                Instance = instance,
                ClassName = className,
            };

            if (Win32.RegisterClassEx(&windowClass) == 0)
            {
                throw new InvalidOperationException(
                    $"Could not register the tray window class: {Marshal.GetLastWin32Error()}.");
            }
        }

        var window = Win32.CreateWindowEx(
            Win32.WS_EX_TOOLWINDOW,
            ClassName,
            string.Empty,
            Win32.WS_POPUP,
            0,
            0,
            0,
            0,
            0,
            0,
            instance,
            0);

        if (window == 0)
        {
            throw new InvalidOperationException(
                $"Could not create the tray window: {Marshal.GetLastWin32Error()}.");
        }

        var created = new TrayWindow(window, taskbarCreated);
        _current = created;
        return created;
    }

    /// <summary>Starts raising <see cref="Tick"/>.</summary>
    /// <param name="interval">How often to raise it.</param>
    public void StartTicking(TimeSpan interval)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _timer = Win32.SetTimer(Handle, RefreshTimerId, (uint)interval.TotalMilliseconds, 0);
    }

    /// <summary>Runs the message loop until the window is closed.</summary>
    /// <returns>The exit code.</returns>
    /// <remarks>
    /// An instance method although it touches no field: the loop belongs to the window whose
    /// messages it pumps, and a static one would invite being called on the wrong thread.
    /// </remarks>
    public int Run()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        Win32.MSG message;
        while (true)
        {
            var result = Win32.GetMessage(&message, 0, 0, 0);
            if (result is 0 or -1)
            {
                return 0;
            }

            _ = Win32.TranslateMessage(&message);
            _ = Win32.DispatchMessage(&message);
        }
    }

    /// <summary>Asks the message loop to end.</summary>
    public void Quit() => Win32.PostMessage(Handle, Win32.WM_CLOSE, 0, 0);

    /// <inheritdoc/>
    public bool PostObservationReady() =>
        !Volatile.Read(ref _disposed)
        && Handle != 0
        && Win32.PostMessage(Handle, Win32.TrayObservationMessage, 0, 0);

    /// <inheritdoc/>
    public bool PostMenuReady() =>
        !Volatile.Read(ref _disposed)
        && Handle != 0
        && Win32.PostMessage(Handle, Win32.TrayMenuReadyMessage, 0, 0);

    /// <inheritdoc/>
    public bool ShowMenu(IReadOnlyList<MenuRow> rows, int x, int y) =>
        PopupMenu.Show(Handle, rows, x, y);

    /// <inheritdoc/>
    public bool TryGetIconRect(Guid item, out Win32.RECT rect) =>
        ShellTrayApi.Instance.TryGetRect(Handle, item, out rect);

    /// <inheritdoc/>
    public (int X, int Y) GetCursorPosition()
    {
        Win32.POINT point;
        return Win32.GetCursorPos(&point) ? (point.X, point.Y) : (0, 0);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        Volatile.Write(ref _disposed, true);

        if (_timer != 0)
        {
            _ = Win32.KillTimer(Handle, RefreshTimerId);
            _timer = 0;
        }

        if (Handle != 0)
        {
            _ = Win32.DestroyWindow(Handle);
        }

        if (ReferenceEquals(_current, this))
        {
            _current = null;
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvStdcall)])]
    private static nint WindowProcedure(nint window, uint message, nuint wparam, nint lparam)
    {
        var instance = _current;
        if (instance is null)
        {
            return Win32.DefWindowProc(window, message, wparam, lparam);
        }

        try
        {
            return instance.Dispatch(window, message, wparam, lparam);
        }
        catch (Exception)
        {
            // An exception unwinding into Win32 tears the process down with nothing to show for it.
            // A tray that mishandles one message is worth strictly more than no tray.
            return Win32.DefWindowProc(window, message, wparam, lparam);
        }
    }

    private nint Dispatch(nint window, uint message, nuint wparam, nint lparam) =>
        DispatchCore(
            window,
            message,
            wparam,
            lparam,
            static w => _ = Win32.DestroyWindow(w),
            Win32.PostQuitMessage,
            Win32.DefWindowProc);

    internal nint DispatchCore(
        nint window,
        uint message,
        nuint wparam,
        nint lparam,
        Action<nint> destroyWindow,
        Action<int> postQuit,
        Func<nint, uint, nuint, nint, nint> defWindowProc)
    {
        if (message == _taskbarCreated)
        {
            TaskbarCreated?.Invoke();
            return 0;
        }

        switch (message)
        {
            case Win32.TrayCallbackMessage:
                Notified?.Invoke(TrayCallbackDecoder.Decode(wparam, lparam));
                return 0;

            case Win32.TrayObservationMessage:
                ObservationReady?.Invoke();
                return 0;

            case Win32.TrayMenuReadyMessage:
                MenuReady?.Invoke();
                return 0;

            case Win32.WM_COMMAND:
                CommandInvoked?.Invoke((uint)(wparam & 0xFFFF));
                return 0;

            case Win32.WM_TIMER when wparam == RefreshTimerId:
                Tick?.Invoke();
                return 0;

            case Win32.WM_CLOSE:
                destroyWindow(window);
                return 0;

            // Logging off is a shutdown like any other: the icon has to come off, or the Shell
            // keeps a ghost entry for a process that no longer exists. When wParam is 0, shutdown
            // or logoff was cancelled and the session is continuing, so the tray must stay alive.
            case Win32.WM_ENDSESSION:
                if (wparam == 0)
                {
                    return 0;
                }

                Closing?.Invoke();
                postQuit(0);
                return 0;

            case Win32.WM_DESTROY:
                Closing?.Invoke();
                postQuit(0);
                return 0;

            default:
                return defWindowProc(window, message, wparam, lparam);
        }
    }
}
