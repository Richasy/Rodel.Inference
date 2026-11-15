// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Tray;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tests;

/// <summary>
/// The exact sequence of commands the tray sends the Shell.
/// </summary>
/// <remarks>
/// This is the part of a notification-area icon that is otherwise only exercised on a real desktop,
/// by a real Explorer, in situations that do not arise on demand — a taskbar restart, a second run
/// after a crash, a sign-out. A recording Shell turns all of it into data assertions, which is the
/// same trade the rest of this project makes with its fake runtime.
/// </remarks>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class NotifyIconTests
{
    [TestMethod]
    public void Show_DeletesAStaleRegistrationThenAddsAndSelectsVersionFour()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsTrue(icon.Show(42, "Rodel.Inference"));

        // The delete is defensive: a stable GUID can still be registered by a previous run that
        // ended abnormally, and the Shell treats deleting a missing icon as a harmless failure.
        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION },
            shell.Commands);

        Assert.IsTrue(icon.Visible);
    }

    [TestMethod]
    public void Show_SelectsVersionFourWithTheVersionField()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");

        var version = shell.Calls.Single(call => call.Command == Win32.NIM_SETVERSION);
        Assert.AreEqual(Win32.NOTIFYICON_VERSION_4, version.VersionOrTimeout);
    }

    [TestMethod]
    public void Show_AsksForTheTooltipToBeShownUnderVersionFour()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");

        var add = shell.Calls.Single(call => call.Command == Win32.NIM_ADD);

        // Without NIF_SHOWTIP a version-4 icon has no tooltip at all, which also costs it its
        // accessible name.
        foreach (var flag in new[]
        {
            Win32.NIF_MESSAGE, Win32.NIF_ICON, Win32.NIF_TIP, Win32.NIF_GUID, Win32.NIF_SHOWTIP,
        })
        {
            Assert.AreEqual(flag, add.Flags & flag, $"flag {flag:X} is missing from the add.");
        }
    }

    [TestMethod]
    public void Show_RemovesTheIconWhenTheVersionCannotBeSelected()
    {
        // An icon whose callbacks carry neither a screen position nor an id is worse than no icon,
        // so a failed version selection unwinds the add rather than leaving it half-configured.
        var shell = new RecordingShell { FailCommand = Win32.NIM_SETVERSION };
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsFalse(icon.Show(42, "Rodel.Inference"));

        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION, Win32.NIM_DELETE },
            shell.Commands);

        Assert.IsFalse(icon.Visible);
    }

    [TestMethod]
    public void Show_ModifiesRatherThanAddsWhenTheIconIsAlreadyUp()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "first");
        shell.Calls.Clear();

        _ = icon.Update(43, "second");

        CollectionAssert.AreEqual(new[] { Win32.NIM_MODIFY }, shell.Commands);
        Assert.AreEqual("second", shell.Calls[0].Tip);
        Assert.AreEqual(43, shell.Calls[0].Icon);
    }

    [TestMethod]
    public void Recover_ReAddsAndReselectsTheVersion()
    {
        // A new Explorer remembers no icon, so recovery is an add — and the version is not
        // persistent, so it has to be selected again. An implementation that modifies instead
        // leaves an icon that is present and mute.
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");
        shell.Calls.Clear();

        Assert.IsTrue(icon.Recover());

        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION },
            shell.Commands);
    }

    [TestMethod]
    public void Recover_RunsTheSameSequenceForEveryBroadcast()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");
        shell.Calls.Clear();

        _ = icon.Recover();
        _ = icon.Recover();

        CollectionAssert.AreEqual(
            new[]
            {
                Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION,
                Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION,
            },
            shell.Commands);
    }

    [TestMethod]
    public void Recover_DoesNothingForAnIconThatWasNeverShown()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsFalse(icon.Recover());
        Assert.AreEqual(0, shell.Calls.Count);
    }

    [TestMethod]
    public void Recover_KeepsTheIconVisibleAndRecordsWhyWhenTheShellRefuses()
    {
        // The desired state stays visible so the next broadcast retries. Giving up would turn a
        // transient Shell state into a tray that is gone until the user notices and restarts it.
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");
        shell.FailCommand = Win32.NIM_ADD;

        Assert.IsFalse(icon.Recover());
        Assert.IsNotNull(icon.LastRecoveryError);
        Assert.IsTrue(icon.Visible);

        shell.FailCommand = null;
        Assert.IsTrue(icon.Recover());
        Assert.IsNull(icon.LastRecoveryError);
    }

    [TestMethod]
    public void Dispose_DeletesAVisibleIconExactlyOnce()
    {
        // A ghost entry that only disappears when the user hovers over it is the duplicate-icon
        // class of bug in Jan #2305.
        var shell = new RecordingShell();
        var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");
        shell.Calls.Clear();

        icon.Dispose();
        icon.Dispose();

        CollectionAssert.AreEqual(new[] { Win32.NIM_DELETE }, shell.Commands);
    }

    [TestMethod]
    public void Dispose_SendsNothingForAnIconThatWasNeverShown()
    {
        var shell = new RecordingShell();
        var icon = new NotifyIcon(shell, 1, "test");

        icon.Dispose();

        Assert.AreEqual(0, shell.Calls.Count);
    }

    [TestMethod]
    public void Show_RefusesATooltipTheShellCannotStore()
    {
        // The field holds 128 UTF-16 code units including the terminator. Truncating silently would
        // cut a path or an endpoint in half with nothing saying so.
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = Assert.ThrowsExactly<ArgumentException>(
            () => icon.Show(42, new string('x', NotifyIcon.MaxToolTipLength + 1)));
    }

    [TestMethod]
    public void Show_AcceptsATooltipOfExactlyTheMaximumLength()
    {
        var shell = new RecordingShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        var tip = new string('x', NotifyIcon.MaxToolTipLength);

        Assert.IsTrue(icon.Show(42, tip));
        Assert.AreEqual(tip, shell.Calls.Single(call => call.Command == Win32.NIM_ADD).Tip);
    }

    [TestMethod]
    public void StableId_IsTheSameForTheSameNameAndDiffersBetweenNames()
    {
        // Windows keys the user's "promote this icon out of the overflow" decision on the identity.
        // A handle-and-id pair changes every run, so the decision would be forgotten every time.
        Assert.AreEqual(NotifyIcon.StableId("Rodel.Inference.Tray"), NotifyIcon.StableId("Rodel.Inference.Tray"));
        Assert.AreNotEqual(NotifyIcon.StableId("Rodel.Inference.Tray"), NotifyIcon.StableId("something.else"));
    }

    [TestMethod]
    public void StableId_IsAWellFormedUuid()
    {
        var id = NotifyIcon.StableId("Rodel.Inference.Tray");

        Assert.AreEqual(5, id.Version, "a name-derived identifier is a version 5 UUID.");
        Assert.AreEqual(0x80, id.ToByteArray()[8] & 0xC0, "the variant bits must be set.");
        Assert.AreNotEqual(Guid.Empty, id);
    }

    private sealed class RecordingShell : ITrayShell
    {
        public List<Call> Calls { get; } = [];

        public uint? FailCommand { get; set; }

        public uint[] Commands => [.. Calls.Select(call => call.Command)];

        public unsafe bool Notify(uint command, ref Win32.NOTIFYICONDATAW data)
        {
            string tip;
            fixed (char* text = data.Tip)
            {
                tip = new string(text);
            }

            Calls.Add(new Call(command, data.Flags, data.Icon, tip, data.VersionOrTimeout, data.Item));
            return FailCommand != command;
        }

        public bool TryGetRect(nint window, Guid item, out Win32.RECT rect)
        {
            rect = default;
            return false;
        }

        public sealed record Call(uint Command, uint Flags, nint Icon, string Tip, uint VersionOrTimeout, Guid Item);
    }
}

/// <summary>Unpacking a version-4 notification-area callback.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class TrayCallbackDecoderTests
{
    [TestMethod]
    public void Decode_TakesTheNotificationFromTheLowWordAndTheIdFromTheHigh()
    {
        // The obvious reading is the opposite one, and it produces an icon that responds to
        // nothing while looking correctly registered.
        var callback = TrayCallbackDecoder.Decode(Point(100, 200), Packed(Win32.NIN_SELECT, 7));

        Assert.AreEqual(Win32.NIN_SELECT, callback.Notification);
        Assert.AreEqual(7, callback.IconId);
    }

    [TestMethod]
    public void Decode_ReadsTheScreenPointFromTheOtherParameter()
    {
        var callback = TrayCallbackDecoder.Decode(Point(1280, 1400), Packed(Win32.WM_CONTEXTMENU, 1));

        Assert.IsTrue(callback.HasPosition);
        Assert.AreEqual(1280, callback.X);
        Assert.AreEqual(1400, callback.Y);
    }

    [TestMethod]
    public void Decode_ReadsANegativeCoordinateOnASecondaryMonitor()
    {
        // A monitor to the left of the primary one has negative x. Reading the halves as unsigned
        // puts the menu at roughly x = 65000, on no monitor at all.
        var callback = TrayCallbackDecoder.Decode(Point(-1920, 300), Packed(Win32.WM_CONTEXTMENU, 1));

        Assert.IsTrue(callback.HasPosition);
        Assert.AreEqual(-1920, callback.X);
        Assert.AreEqual(300, callback.Y);
    }

    [TestMethod]
    public void Decode_TreatsTheKeyboardSentinelAsNoPositionRatherThanACoordinate()
    {
        // A keyboard invocation carries (-1, -1), which is a perfectly valid point on a
        // multi-monitor desktop if it is not recognised for what it is.
        var callback = TrayCallbackDecoder.Decode(Point(-1, -1), Packed(Win32.NIN_KEYSELECT, 1));

        Assert.IsFalse(callback.HasPosition);
        Assert.AreEqual(Win32.NIN_KEYSELECT, callback.Notification);
    }

    private static nuint Point(int x, int y) =>
        (nuint)((ushort)(short)x | ((uint)(ushort)(short)y << 16));

    private static nint Packed(uint notification, ushort iconId) =>
        (nint)(notification | ((uint)iconId << 16));
}

/// <summary>Choosing the image inside an icon file.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class IconDirectoryTests
{
    [TestMethod]
    public void TrySelect_TakesTheExactSizeWhenThereIsOne()
    {
        var file = Build([16, 32, 48]);

        Assert.IsTrue(IconDirectory.TrySelect(file, 32, out var offset, out var length));
        Assert.AreEqual(32 * 32, length, "the 32-pixel image is the one the Shell asked for.");
        Assert.IsTrue(offset > 0);
    }

    [TestMethod]
    public void TrySelect_PrefersTheLargerImageOnATie()
    {
        // Downscaling keeps detail that upscaling has already thrown away, and a blurry tray icon
        // is what ollama #16596 is about.
        var file = Build([16, 32]);

        Assert.IsTrue(IconDirectory.TrySelect(file, 24, out _, out var length));
        Assert.AreEqual(32 * 32, length);
    }

    [TestMethod]
    public void TrySelect_FallsBackToTheNearestAvailableSize()
    {
        var file = Build([16, 32]);

        Assert.IsTrue(IconDirectory.TrySelect(file, 200, out _, out var length));
        Assert.AreEqual(32 * 32, length);
    }

    [TestMethod]
    public void TrySelect_RejectsSomethingThatIsNotAnIcon()
    {
        Assert.IsFalse(IconDirectory.TrySelect([0, 0, 0, 0, 0, 0], 16, out _, out _));
        Assert.IsFalse(IconDirectory.TrySelect([1, 2], 16, out _, out _));
    }

    [TestMethod]
    public void TrySelect_RejectsAnEntryPointingOutsideTheFile()
    {
        // The bytes come from a resource here, but the parser is the kind that ends up reading
        // downloaded data eventually, and one bad length otherwise reads past the buffer.
        var file = Build([16]);
        BitConverter.GetBytes(int.MaxValue).CopyTo(file, 6 + 12);

        Assert.IsFalse(IconDirectory.TrySelect(file, 16, out _, out _));
    }

    private static byte[] Build(int[] sizes)
    {
        var header = 6 + (16 * sizes.Length);
        var total = header + sizes.Sum(size => size * size);
        var file = new byte[total];

        file[2] = 1;
        file[4] = (byte)sizes.Length;

        var offset = header;
        for (var i = 0; i < sizes.Length; i++)
        {
            var entry = 6 + (16 * i);
            var length = sizes[i] * sizes[i];

            file[entry] = (byte)sizes[i];
            file[entry + 1] = (byte)sizes[i];
            file[entry + 6] = 32;
            BitConverter.GetBytes(length).CopyTo(file, entry + 8);
            BitConverter.GetBytes(offset).CopyTo(file, entry + 12);
            offset += length;
        }

        return file;
    }
}

/// <summary>The run-at-logon registration, and who is allowed to have the last word about it.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class RunAtLogonTests
{
    [TestMethod]
    public void Interpret_IsOffWhenNothingIsRegistered()
    {
        Assert.AreEqual(LogonState.Off, RunAtLogon.Interpret(null, null));
        Assert.AreEqual(LogonState.Off, RunAtLogon.Interpret("   ", null));
        Assert.AreEqual(LogonState.Off, RunAtLogon.Interpret(null, [2, 0, 0, 0]));
    }

    [TestMethod]
    public void Interpret_IsOnWhenRegisteredAndWindowsHasNotBeenAsked()
    {
        // Windows only writes an approval once the user has changed something there, so its
        // absence means the entry is live.
        Assert.AreEqual(LogonState.On, RunAtLogon.Interpret(@"""C:\rin-tray.exe""", null));
        Assert.AreEqual(LogonState.On, RunAtLogon.Interpret(@"""C:\rin-tray.exe""", []));
    }

    [TestMethod]
    public void Interpret_IsOnWhenWindowsRecordedAnEnabledDecision()
    {
        Assert.AreEqual(LogonState.On, RunAtLogon.Interpret(@"""C:\rin-tray.exe""", [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        Assert.AreEqual(LogonState.On, RunAtLogon.Interpret(@"""C:\rin-tray.exe""", [6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    }

    [TestMethod]
    public void Interpret_ReportsWindowsHavingDisabledItRatherThanCallingItOn()
    {
        // Turning the user's own choice back on is LM Studio #303, which reactivates itself as a
        // startup app after being switched off.
        Assert.AreEqual(
            LogonState.BlockedByWindows,
            RunAtLogon.Interpret(@"""C:\rin-tray.exe""", [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    }
}
