using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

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
internal sealed unsafe class TrayWindow : IDisposable
{
    private const string ClassName = "Rodel.Inference.Tray.Callback";
    private const nuint RefreshTimerId = 1;

    private static TrayWindow? current;

    private readonly uint _taskbarCreated;
    private readonly nint _window;
    private nuint _timer;
    private bool _disposed;

    private TrayWindow(nint window, uint taskbarCreated)
    {
        _window = window;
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

    /// <summary>The window handle.</summary>
    public nint Handle => _window;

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
        current = created;
        return created;
    }

    /// <summary>Starts raising <see cref="Tick"/>.</summary>
    /// <param name="interval">How often to raise it.</param>
    public void StartTicking(TimeSpan interval)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _timer = Win32.SetTimer(_window, RefreshTimerId, (uint)interval.TotalMilliseconds, 0);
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
    public void Quit() => Win32.PostMessage(_window, Win32.WM_CLOSE, 0, 0);

    /// <summary>
    /// Delivers a callback as though the Shell had sent it.
    /// </summary>
    /// <param name="wparam">The packed screen point.</param>
    /// <param name="lparam">The packed notification and icon id.</param>
    /// <remarks>
    /// The routing from a raw message to a decoded callback is otherwise only exercised by a real
    /// Shell on a real desktop. Sending the message the Shell would send covers it on a hidden
    /// window with nothing installed.
    /// </remarks>
    public void DispatchCallbackForTesting(nuint wparam, nint lparam)
        => Win32.SendMessage(_window, Win32.TrayCallbackMessage, wparam, lparam);

    /// <summary>Delivers the Explorer-restart broadcast as though the Shell had sent it.</summary>
    public void DispatchTaskbarCreatedForTesting()
        => Win32.SendMessage(_window, _taskbarCreated, 0, 0);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        if (_timer != 0)
        {
            _ = Win32.KillTimer(_window, RefreshTimerId);
            _timer = 0;
        }

        if (_window != 0)
        {
            _ = Win32.DestroyWindow(_window);
        }

        if (ReferenceEquals(current, this))
        {
            current = null;
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvStdcall)])]
    private static nint WindowProcedure(nint window, uint message, nuint wparam, nint lparam)
    {
        var instance = current;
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

    private nint Dispatch(nint window, uint message, nuint wparam, nint lparam)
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

            case Win32.WM_COMMAND:
                CommandInvoked?.Invoke((uint)(wparam & 0xFFFF));
                return 0;

            case Win32.WM_TIMER when wparam == RefreshTimerId:
                Tick?.Invoke();
                return 0;

            case Win32.WM_CLOSE:
                _ = Win32.DestroyWindow(window);
                return 0;

            // Logging off is a shutdown like any other: the icon has to come off, or the Shell
            // keeps a ghost entry for a process that no longer exists.
            case Win32.WM_ENDSESSION:
            case Win32.WM_DESTROY:
                Closing?.Invoke();
                Win32.PostQuitMessage(0);
                return 0;

            default:
                return Win32.DefWindowProc(window, message, wparam, lparam);
        }
    }

    /// <summary>Raised when the window is going away, before the message loop ends.</summary>
    public event Action? Closing;
}
