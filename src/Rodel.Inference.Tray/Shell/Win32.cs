// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// The Win32 surface the notification area needs, and no more.
/// </summary>
/// <remarks>
/// <para>
/// Hand-written <see cref="LibraryImportAttribute"/> rather than a generator or a projection
/// package. Everything called here lives in an operating-system DLL, so it adds no managed
/// dependency and therefore no bytes beyond the stubs themselves; a projection package would be a
/// runtime assembly, and a source generator would be a build-time dependency, both for roughly
/// thirty declarations. The source-generated marshalling is what keeps this trim- and AOT-clean.
/// </para>
/// <para>
/// The window procedure is a <c>static</c> method with
/// <see cref="UnmanagedCallersOnlyAttribute"/>, whose address is taken as a function pointer.
/// NativeAOT cannot marshal a managed delegate to native code, so this is the only shape that
/// works — and it is why the procedure takes no instance state and must never let an exception
/// escape.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static unsafe partial class Win32
{
    public const uint WM_DESTROY = 0x0002;
    public const uint WM_CLOSE = 0x0010;
    public const uint WM_QUIT = 0x0012;
    public const uint WM_ENDSESSION = 0x0016;
    public const uint WM_COMMAND = 0x0111;
    public const uint WM_TIMER = 0x0113;
    public const uint WM_CONTEXTMENU = 0x007B;
    public const uint WM_NULL = 0x0000;

    /// <summary>
    /// The application-defined message the Shell sends notifications back on.
    /// </summary>
    /// <remarks>
    /// In the <c>WM_APP</c> range, not <c>WM_USER</c>. <c>WM_USER</c> is reserved for messages
    /// private to a window <em>class</em>, and this window's class is registered by this process
    /// only to receive Shell callbacks and a broadcast; <c>WM_APP</c> is the range reserved for an
    /// application's own messages and cannot collide with a class's.
    /// </remarks>
    public const uint TrayCallbackMessage = 0x8000 + 0x31;

    /// <summary>
    /// The application-defined message posted from background observation tasks to wake the UI
    /// thread so every UI and icon mutation runs solely on the window's message loop.
    /// </summary>
    public const uint TrayObservationMessage = 0x8000 + 0x32;

    /// <summary>
    /// The application-defined message posted when a bounded menu-refresh observation finishes (or
    /// its short budget elapses) so the popup menu opens on the UI thread with fresh residency.
    /// </summary>
    public const uint TrayMenuReadyMessage = 0x8000 + 0x33;

    public const uint NIM_ADD = 0x00000000;
    public const uint NIM_MODIFY = 0x00000001;
    public const uint NIM_DELETE = 0x00000002;
    public const uint NIM_SETFOCUS = 0x00000003;
    public const uint NIM_SETVERSION = 0x00000004;

    public const uint NIF_MESSAGE = 0x00000001;
    public const uint NIF_ICON = 0x00000002;
    public const uint NIF_TIP = 0x00000004;
    public const uint NIF_GUID = 0x00000020;
    public const uint NIF_SHOWTIP = 0x00000080;

    /// <summary>
    /// The notification-icon behaviour this tray depends on.
    /// </summary>
    /// <remarks>
    /// Version 4 is what supplies the screen coordinates of the click in <c>wParam</c> and the icon
    /// id in the high word of <c>lParam</c>, and what makes <c>NIF_SHOWTIP</c> mean anything. It is
    /// selected per registration and is <b>not persistent</b>: every successful <c>NIM_ADD</c> has
    /// to reselect it, and <c>NIM_MODIFY</c> does not carry it.
    /// </remarks>
    public const uint NOTIFYICON_VERSION_4 = 4;

    public const uint NIN_SELECT = 0x0400;
    public const uint NIN_KEYSELECT = 0x0401;

    public const uint MF_STRING = 0x00000000;
    public const uint MF_GRAYED = 0x00000001;
    public const uint MF_DISABLED = 0x00000002;
    public const uint MF_CHECKED = 0x00000008;
    public const uint MF_SEPARATOR = 0x00000800;

    public const uint TPM_RIGHTBUTTON = 0x0002;
    public const uint TPM_BOTTOMALIGN = 0x0020;

    public const uint WS_POPUP = 0x80000000;
    public const uint WS_EX_TOOLWINDOW = 0x00000080;

    public const int SM_CXSMICON = 49;

    public const uint SEE_MASK_FLAG_NO_UI = 0x00000400;
    public const int SW_HIDE = 0;

    /// <summary>The user dismissed the elevation prompt.</summary>
    public const int ERROR_CANCELLED = 1223;

    [LibraryImport("user32.dll", EntryPoint = "RegisterClassExW", SetLastError = true)]
    public static partial ushort RegisterClassEx(WNDCLASSEXW* windowClass);

    [LibraryImport("user32.dll", EntryPoint = "CreateWindowExW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    public static partial nint CreateWindowEx(
        uint exStyle,
        string className,
        string windowName,
        uint style,
        int x,
        int y,
        int width,
        int height,
        nint parent,
        nint menu,
        nint instance,
        nint parameter);

    [LibraryImport("user32.dll", EntryPoint = "DestroyWindow")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DestroyWindow(nint window);

    [LibraryImport("user32.dll", EntryPoint = "DefWindowProcW")]
    public static partial nint DefWindowProc(nint window, uint message, nuint wparam, nint lparam);

    [LibraryImport("kernel32.dll", EntryPoint = "GetModuleHandleW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    public static partial nint GetModuleHandle(string? name);

    [LibraryImport("user32.dll", EntryPoint = "RegisterWindowMessageW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    public static partial uint RegisterWindowMessage(string name);

    [LibraryImport("user32.dll", EntryPoint = "GetMessageW")]
    public static partial int GetMessage(MSG* message, nint window, uint filterMin, uint filterMax);

    [LibraryImport("user32.dll", EntryPoint = "TranslateMessage")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool TranslateMessage(MSG* message);

    [LibraryImport("user32.dll", EntryPoint = "DispatchMessageW")]
    public static partial nint DispatchMessage(MSG* message);

    [LibraryImport("user32.dll", EntryPoint = "PostQuitMessage")]
    public static partial void PostQuitMessage(int exitCode);

    [LibraryImport("user32.dll", EntryPoint = "PostMessageW", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool PostMessage(nint window, uint message, nuint wparam, nint lparam);

    [LibraryImport("user32.dll", EntryPoint = "SetTimer", SetLastError = true)]
    public static partial nuint SetTimer(nint window, nuint id, uint interval, nint callback);

    [LibraryImport("user32.dll", EntryPoint = "KillTimer", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool KillTimer(nint window, nuint id);

    [LibraryImport("shell32.dll", EntryPoint = "Shell_NotifyIconW", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool ShellNotifyIcon(uint message, NOTIFYICONDATAW* data);

    [LibraryImport("shell32.dll", EntryPoint = "Shell_NotifyIconGetRect")]
    public static partial int ShellNotifyIconGetRect(NOTIFYICONIDENTIFIER* identifier, RECT* rect);

    [LibraryImport("user32.dll", EntryPoint = "CreatePopupMenu", SetLastError = true)]
    public static partial nint CreatePopupMenu();

    [LibraryImport("user32.dll", EntryPoint = "DestroyMenu", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DestroyMenu(nint menu);

    [LibraryImport("user32.dll", EntryPoint = "AppendMenuW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool AppendMenu(nint menu, uint flags, nuint item, string? text);

    [LibraryImport("user32.dll", EntryPoint = "TrackPopupMenuEx", SetLastError = true)]
    public static partial int TrackPopupMenuEx(nint menu, uint flags, int x, int y, nint window, nint parameters);

    [LibraryImport("user32.dll", EntryPoint = "SetForegroundWindow")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool SetForegroundWindow(nint window);

    [LibraryImport("user32.dll", EntryPoint = "GetCursorPos", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool GetCursorPos(POINT* point);

    [LibraryImport("user32.dll", EntryPoint = "CreateIconFromResourceEx", SetLastError = true)]
    public static partial nint CreateIconFromResourceEx(
        byte* resource,
        uint size,
        [MarshalAs(UnmanagedType.Bool)] bool isIcon,
        uint version,
        int desiredWidth,
        int desiredHeight,
        uint flags);

    [LibraryImport("user32.dll", EntryPoint = "DestroyIcon", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DestroyIcon(nint icon);

    [LibraryImport("user32.dll", EntryPoint = "GetSystemMetrics")]
    public static partial int GetSystemMetrics(int index);

    [LibraryImport("user32.dll", EntryPoint = "SetProcessDpiAwarenessContext", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool SetProcessDpiAwarenessContext(nint context);

    /// <summary>Attaches this process to the console of whoever launched it.</summary>
    /// <remarks>
    /// A GUI-subsystem process is given no console, which is the whole point — it is what keeps a
    /// window from flashing at every sign-in. The diagnostic switch still has to print somewhere,
    /// and the caller's console is the only sensible place.
    /// </remarks>
    [LibraryImport("kernel32.dll", EntryPoint = "AttachConsole", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool AttachConsole(uint processId);

    [LibraryImport("kernel32.dll", EntryPoint = "CreateFileW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    public static partial nint CreateFile(
        string fileName,
        uint access,
        uint share,
        nint security,
        uint creation,
        uint flags,
        nint template);

    /// <summary>Selects the code page a console interprets written bytes with.</summary>
    /// <remarks>
    /// Called directly rather than through <see cref="Console.OutputEncoding"/>. A GUI-subsystem
    /// process has no console when it starts, so the framework has already concluded there is
    /// nothing to configure and its setter does not reach this call.
    /// </remarks>
    [LibraryImport("kernel32.dll", EntryPoint = "SetConsoleOutputCP", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool SetConsoleOutputCP(uint codePage);

    /// <summary>Attaches to the parent process's console.</summary>
    public const uint ATTACH_PARENT_PROCESS = 0xFFFFFFFF;

    /// <summary>UTF-8.</summary>
    public const uint CP_UTF8 = 65001;

    public const uint GENERIC_WRITE = 0x40000000;
    public const uint FILE_SHARE_WRITE = 0x00000002;
    public const uint OPEN_EXISTING = 3;

    [LibraryImport("shell32.dll", EntryPoint = "ShellExecuteExW", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool ShellExecuteEx(SHELLEXECUTEINFOW* info);

    [StructLayout(LayoutKind.Sequential)]
    public struct POINT
    {
        public int X;
        public int Y;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct MSG
    {
        public nint Window;
        public uint Message;
        public nuint WParam;
        public nint LParam;
        public uint Time;
        public POINT Point;
        public uint Private;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct WNDCLASSEXW
    {
        public uint Size;
        public uint Style;
        public delegate* unmanaged[Stdcall]<nint, uint, nuint, nint, nint> WindowProcedure;
        public int ClassExtra;
        public int WindowExtra;
        public nint Instance;
        public nint Icon;
        public nint Cursor;
        public nint Background;
        public char* MenuName;
        public char* ClassName;
        public nint SmallIcon;
    }

    /// <summary>The Shell's notification-icon record, in its current (Vista and later) shape.</summary>
    /// <remarks>
    /// <c>cbSize</c> is the whole structure. The Shell reads the size to decide which fields exist,
    /// so a struct that disagrees with the header by one field is rejected or, worse, misread.
    /// </remarks>
    [StructLayout(LayoutKind.Sequential)]
    public struct NOTIFYICONDATAW
    {
        public uint Size;
        public nint Window;
        public uint Id;
        public uint Flags;
        public uint CallbackMessage;
        public nint Icon;
        public fixed char Tip[128];
        public uint State;
        public uint StateMask;
        public fixed char Info[256];
        public uint VersionOrTimeout;
        public fixed char InfoTitle[64];
        public uint InfoFlags;
        public Guid Item;
        public nint BalloonIcon;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct NOTIFYICONIDENTIFIER
    {
        public uint Size;
        public nint Window;
        public uint Id;
        public Guid Item;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct SHELLEXECUTEINFOW
    {
        public uint Size;
        public uint Mask;
        public nint Window;
        public char* Verb;
        public char* File;
        public char* Parameters;
        public char* Directory;
        public int Show;
        public nint InstanceApp;
        public nint IdList;
        public char* Class;
        public nint KeyClass;
        public uint HotKey;
        public nint IconOrMonitor;
        public nint Process;
    }
}
