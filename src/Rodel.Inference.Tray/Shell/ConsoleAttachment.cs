// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.Runtime.Versioning;
using System.Text;

namespace Rodel.Inference.Tray;

/// <summary>
/// Gives a GUI-subsystem process somewhere to print.
/// </summary>
/// <remarks>
/// <para>
/// The tray is a GUI-subsystem binary so that launching it from Explorer or from a logon entry
/// does not allocate a console window — a black rectangle that appears and vanishes at every
/// sign-in is exactly the polish this project is trying to have. The cost is that the process
/// starts with no standard handles at all, so <see cref="Console"/> binds to a writer that
/// discards everything, and the diagnostic switch would print into nothing.
/// </para>
/// <para>
/// Two cases, and both have to work. When output is redirected the handles are real and nothing
/// needs doing. When it was launched from a terminal there is a console to attach to, but the
/// handles are still absent afterwards from .NET's point of view, so <c>CONOUT$</c> is opened
/// explicitly and installed.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal static class ConsoleAttachment
{
    /// <summary>
    /// Ensures <see cref="Console.Out"/> reaches something the caller can read, in UTF-8.
    /// </summary>
    /// <returns>Whether a console had to be attached.</returns>
    public static bool Attach()
    {
        // Redirected output already has somewhere to go, and attaching would then write to a
        // console the caller is not reading instead of to the pipe they asked for. The encoding
        // still has to be set: the process default is the system code page, which on this machine
        // cannot spell the separators the report uses and turns them into question marks.
        if (Console.IsOutputRedirected)
        {
            Console.OutputEncoding = Encoding.UTF8;
            return false;
        }

        if (!Win32.AttachConsole(Win32.ATTACH_PARENT_PROCESS))
        {
            return false;
        }

        var handle = Win32.CreateFile(
            "CONOUT$",
            Win32.GENERIC_WRITE,
            Win32.FILE_SHARE_WRITE,
            0,
            Win32.OPEN_EXISTING,
            0,
            0);

        if (handle == -1 || handle == 0)
        {
            return false;
        }

        // Both halves, and the code page directly rather than through Console.OutputEncoding: the
        // framework decided at start-up that this process has no console, so its setter never
        // reaches SetConsoleOutputCP and the bytes would be read back as the old code page.
        _ = Win32.SetConsoleOutputCP(Win32.CP_UTF8);

        var stream = new FileStream(new SafeFileHandle(handle, ownsHandle: true), FileAccess.Write);

        // Auto-flushing because the process exits immediately afterwards and a buffered writer that
        // is never disposed prints nothing at all.
        Console.SetOut(new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
        {
            AutoFlush = true,
        });

        return true;
    }
}
