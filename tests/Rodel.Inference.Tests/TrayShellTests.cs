// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Tray;
using System.Collections.Concurrent;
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
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsTrue(icon.Show(42, "Rodel.Inference"));

        // The delete is defensive: a stable GUID can still be registered by a previous run that
        // ended abnormally, and the Shell treats deleting a missing icon as a harmless failure.
        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION },
            shell.Commands);

        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsTrue(icon.Registered);
        Assert.IsTrue(icon.Visible);
    }

    [TestMethod]
    public void Show_SelectsVersionFourWithTheVersionField()
    {
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");

        var version = shell.Calls.Single(call => call.Command == Win32.NIM_SETVERSION);
        Assert.AreEqual(Win32.NOTIFYICON_VERSION_4, version.VersionOrTimeout);
    }

    [TestMethod]
    public void Show_AsksForTheTooltipToBeShownUnderVersionFour()
    {
        var shell = new RecordingTrayShell();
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
        // so a failed version selection unwinds the add rather than leaving it half-configured,
        // while keeping DesiredVisible set so subsequent recovery retries can succeed.
        var shell = new RecordingTrayShell { FailCommand = Win32.NIM_SETVERSION };
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsFalse(icon.Show(42, "Rodel.Inference"));

        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION, Win32.NIM_DELETE },
            shell.Commands);

        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsFalse(icon.Registered);
        Assert.IsFalse(icon.Visible);
        Assert.IsNotNull(icon.LastRecoveryError);

        shell.FailCommand = null;
        Assert.IsTrue(icon.Recover());
        Assert.IsTrue(icon.Registered);
        Assert.IsNull(icon.LastRecoveryError);
    }

    [TestMethod]
    public void Show_WhenAddFails_LeavesDesiredVisibleTrueAndRegisteredFalseSoRecoverSucceedsLater()
    {
        var shell = new RecordingTrayShell { FailCommand = Win32.NIM_ADD };
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsFalse(icon.Show(42, "Rodel.Inference"));
        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsFalse(icon.Registered);
        Assert.IsNotNull(icon.LastRecoveryError);

        shell.Calls.Clear();
        shell.FailCommand = null;

        Assert.IsTrue(icon.Recover());
        Assert.IsTrue(icon.Registered);
        Assert.IsNull(icon.LastRecoveryError);
        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION },
            shell.Commands);
    }

    [TestMethod]
    public void Show_ModifiesRatherThanAddsWhenTheIconIsAlreadyUp()
    {
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "first");
        shell.Calls.Clear();

        _ = icon.Update(43, "second");

        CollectionAssert.AreEqual(new[] { Win32.NIM_MODIFY }, shell.Commands);
        Assert.AreEqual("second", shell.Calls[0].Tip);
        Assert.AreEqual(43, shell.Calls[0].Icon);
    }

    [TestMethod]
    public void Update_WhenModifyFails_MarksUnregisteredSoNextUpdateReAdds()
    {
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsTrue(icon.Show(42, "first"));
        shell.Calls.Clear();

        shell.FailCommand = Win32.NIM_MODIFY;
        Assert.IsFalse(icon.Update(43, "second"));
        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsFalse(icon.Registered);

        shell.Calls.Clear();
        shell.FailCommand = null;
        Assert.IsTrue(icon.Update(43, "second"));
        Assert.IsTrue(icon.Registered);
        CollectionAssert.AreEqual(
            new[] { Win32.NIM_DELETE, Win32.NIM_ADD, Win32.NIM_SETVERSION },
            shell.Commands);
    }

    [TestMethod]
    public void Recover_ReAddsAndReselectsTheVersion()
    {
        // A new Explorer remembers no icon, so recovery is an add — and the version is not
        // persistent, so it has to be selected again. An implementation that modifies instead
        // leaves an icon that is present and mute.
        var shell = new RecordingTrayShell();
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
        var shell = new RecordingTrayShell();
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
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        Assert.IsFalse(icon.Recover());
        Assert.AreEqual(0, shell.Calls.Count);
    }

    [TestMethod]
    public void Recover_KeepsDesiredVisibleAndMarksUnregisteredWhenTheShellRefuses()
    {
        // Desired visibility stays set while confirmed registration drops to false so the next
        // retry or broadcast performs a full NIM_ADD + NIM_SETVERSION instead of NIM_MODIFY.
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = icon.Show(42, "Rodel.Inference");
        shell.FailCommand = Win32.NIM_ADD;

        Assert.IsFalse(icon.Recover());
        Assert.IsNotNull(icon.LastRecoveryError);
        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsFalse(icon.Registered);
        Assert.IsFalse(icon.Visible);

        shell.FailCommand = null;
        Assert.IsTrue(icon.Recover());
        Assert.IsTrue(icon.Registered);
        Assert.IsNull(icon.LastRecoveryError);
    }

    [TestMethod]
    public void Dispose_DeletesAVisibleIconExactlyOnce()
    {
        // A ghost entry that only disappears when the user hovers over it is the duplicate-icon
        // class of bug in Jan #2305.
        var shell = new RecordingTrayShell();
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
        var shell = new RecordingTrayShell();
        var icon = new NotifyIcon(shell, 1, "test");

        icon.Dispose();

        Assert.AreEqual(0, shell.Calls.Count);
    }

    [TestMethod]
    public void Show_RefusesATooltipTheShellCannotStore()
    {
        // The field holds 128 UTF-16 code units including the terminator. Truncating silently would
        // cut a path or an endpoint in half with nothing saying so.
        var shell = new RecordingTrayShell();
        using var icon = new NotifyIcon(shell, 1, "test");

        _ = Assert.ThrowsExactly<ArgumentException>(
            () => icon.Show(42, new string('x', NotifyIcon.MaxToolTipLength + 1)));
    }

    [TestMethod]
    public void Show_AcceptsATooltipOfExactlyTheMaximumLength()
    {
        var shell = new RecordingTrayShell();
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
}

/// <summary>Win32 window-procedure routing rules for <see cref="TrayWindow"/>.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class TrayWindowDispatchTests
{
    private const uint SimulatedTaskbarCreated = 0xC123;

    [TestMethod]
    public void Dispatch_WmEndSessionWithWParamZero_DoesNotCloseOrQuit()
    {
        using var window = TrayWindow.CreateForDispatchTests(SimulatedTaskbarCreated);
        var closingCount = 0;
        var quitCount = 0;
        window.Closing += () => closingCount++;

        var result = window.DispatchCore(
            1,
            Win32.WM_ENDSESSION,
            wparam: 0,
            lparam: 0,
            _ => { },
            _ => quitCount++,
            (_, _, _, _) => 99);

        Assert.AreEqual(0, result);
        Assert.AreEqual(0, closingCount, "a cancelled shutdown (wParam == 0) must not hide the icon.");
        Assert.AreEqual(0, quitCount, "a cancelled shutdown (wParam == 0) must not terminate the tray.");
    }

    [TestMethod]
    public void Dispatch_WmEndSessionWithWParamNonZero_ClosesAndQuits()
    {
        using var window = TrayWindow.CreateForDispatchTests(SimulatedTaskbarCreated);
        var closingCount = 0;
        var quitCodes = new List<int>();
        window.Closing += () => closingCount++;

        var result = window.DispatchCore(
            1,
            Win32.WM_ENDSESSION,
            wparam: 1,
            lparam: 0,
            _ => { },
            quitCodes.Add,
            (_, _, _, _) => 99);

        Assert.AreEqual(0, result);
        Assert.AreEqual(1, closingCount);
        CollectionAssert.AreEqual(new[] { 0 }, quitCodes);
    }

    [TestMethod]
    public void Dispatch_TrayObservationMessage_RaisesObservationReady()
    {
        using var window = TrayWindow.CreateForDispatchTests(SimulatedTaskbarCreated);
        var readyCount = 0;
        window.ObservationReady += () => readyCount++;

        var result = window.DispatchCore(
            1,
            Win32.TrayObservationMessage,
            wparam: 0,
            lparam: 0,
            _ => { },
            _ => { },
            (_, _, _, _) => 99);

        Assert.AreEqual(0, result);
        Assert.AreEqual(1, readyCount);
    }

    [TestMethod]
    public void Dispatch_TrayMenuReadyMessage_RaisesMenuReady()
    {
        using var window = TrayWindow.CreateForDispatchTests(SimulatedTaskbarCreated);
        var menuReadyCount = 0;
        window.MenuReady += () => menuReadyCount++;

        var result = window.DispatchCore(
            1,
            Win32.TrayMenuReadyMessage,
            wparam: 0,
            lparam: 0,
            _ => { },
            _ => { },
            (_, _, _, _) => 99);

        Assert.AreEqual(0, result);
        Assert.AreEqual(1, menuReadyCount);
    }
}

/// <summary>
/// UI-thread ownership, async observation sequencing, non-blocking menu open, icon backoff recovery,
/// and configured store folder resolution for <see cref="TrayApplication"/>.
/// </summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class TrayApplicationConcurrencyTests
{
    private static readonly Uri DefaultEndpoint = new("http://127.0.0.1:11922/");

    [TestMethod]
    public async Task Refresh_EnforcesSingleInFlightAndMutatesUiStateOnlyOnPostedUiDispatch()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-concurrency");
        var time = new TrayTestTimeProvider();
        var calls = new ConcurrentQueue<(bool IncludeResidents, TaskCompletionSource<TrayObservation> Gate)>();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (includeResidents, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                calls.Enqueue((includeResidents, gate));
                started.Release();
                return gate.Task;
            },
            time);

        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.AreEqual(1, calls.Count, "startup starts one initial observation.");

        // Additional ticks while an observation is in flight must not spawn concurrent observations.
        window.RaiseTick();
        window.RaiseTick();
        Assert.AreEqual(1, calls.Count, "single in-flight observation must hold across ticks.");

        var callsBeforeCompletion = shell.Calls.Count;
        Assert.IsTrue(calls.TryDequeue(out var first));
        Assert.IsTrue(first.IncludeResidents, "startup observation warms residency cache.");

        first.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));

        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));

        // Before the UI thread processes WM_APP, neither _view nor Shell_NotifyIcon was mutated.
        Assert.AreEqual(TrayCondition.Stopped, app.CurrentView.Condition);
        Assert.AreEqual(callsBeforeCompletion, shell.Calls.Count);

        // Dispatching the posted WM_APP message on the UI thread applies state and updates the icon.
        window.DispatchPostedObservations();
        Assert.AreEqual(TrayCondition.Running, app.CurrentView.Condition);
        Assert.AreEqual(1L, app.LastAppliedGeneration);
        Assert.AreEqual(Win32.NIM_MODIFY, shell.Calls[^1].Command);
    }

    [TestMethod]
    public async Task OutOfOrderAndPreActionStaleObservations_AreRejected()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-stale");
        var time = new TrayTestTimeProvider();
        var gates = new ConcurrentQueue<TaskCompletionSource<TrayObservation>>();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (_, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                gates.Enqueue(gate);
                started.Release();
                return gate.Task;
            },
            time);

        // Complete generation 1 (running as a service).
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(gates.TryDequeue(out var gen1));
        gen1.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        Assert.AreEqual(TrayCondition.Running, app.CurrentView.Condition);
        Assert.AreEqual(1L, app.LastAppliedGeneration);

        // Start generation 2 via tick, then invoke Stop service while gen 2 is still in flight.
        window.RaiseTick();
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(gates.TryDequeue(out var gen2));

        window.RaiseCommand(TrayApplication.CommandStop);

        // Gen 2 finishes with a stale Foreign snapshot from before the user command: must be rejected
        // and immediately trigger gen 3.
        gen2.SetResult(new TrayObservation(
            ServicePresence.Stopped,
            DaemonPresence.Unrecognized,
            DefaultEndpoint,
            ResidencyState.NotQueried,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        Assert.AreEqual(TrayCondition.Running, app.CurrentView.Condition, "stale pre-action gen 2 must be rejected.");
        Assert.AreEqual(1L, app.LastAppliedGeneration);

        // Gen 3 completes with Stopped -> applied.
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(gates.TryDequeue(out var gen3));
        gen3.SetResult(new TrayObservation(
            ServicePresence.Stopped,
            DaemonPresence.Unreachable,
            DefaultEndpoint,
            ResidencyState.NotQueried,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        Assert.AreEqual(TrayCondition.Stopped, app.CurrentView.Condition);
        Assert.AreEqual(3L, app.LastAppliedGeneration);

        // Out-of-order delayed gen 2 completion arriving after gen 3 applied -> rejected.
        app.PostCompletion(
            2,
            new TrayObservation(
                ServicePresence.Running,
                DaemonPresence.Ours,
                DefaultEndpoint,
                ResidencyState.Empty,
                []));
        window.DispatchPostedObservations();

        Assert.AreEqual(TrayCondition.Stopped, app.CurrentView.Condition);
        Assert.AreEqual(3L, app.LastAppliedGeneration);
    }

    [TestMethod]
    public async Task DisposalDuringObservation_CancelsLifetimeAndIgnoresLateCompletions()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-dispose");
        var time = new TrayTestTimeProvider();
        var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
        var started = new SemaphoreSlim(0);
        CancellationToken observedToken = default;

        var app = CreateApp(
            window,
            icon,
            (_, token) =>
            {
                observedToken = token;
                started.Release();
                return gate.Task;
            },
            time);

        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsFalse(observedToken.IsCancellationRequested);

        app.Dispose();

        Assert.IsTrue(observedToken.IsCancellationRequested, "lifetime CTS must cancel in-flight observation on dispose.");
        var shellCallsAtDispose = shell.Calls.Count;

        // Even if the in-flight observer ignores cancellation and completes afterwards, nothing runs.
        gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));

        app.PostCompletion(
            1,
            new TrayObservation(
                ServicePresence.Running,
                DaemonPresence.Ours,
                DefaultEndpoint,
                ResidencyState.Empty,
                []));

        window.DispatchPostedObservations();

        Assert.AreEqual(shellCallsAtDispose, shell.Calls.Count, "no Shell_NotifyIcon call may occur after disposal.");
        Assert.AreEqual(0L, app.LastAppliedGeneration);
    }

    [TestMethod]
    public async Task ShowMenu_WaitsForFreshResidencyWithoutBlockingWndProcAndDisplaysUpdatedResidents()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-menu-fresh");
        var time = new TrayTestTimeProvider();
        var calls = new ConcurrentQueue<(bool IncludeResidents, TaskCompletionSource<TrayObservation> Gate)>();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (includeResidents, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                calls.Enqueue((includeResidents, gate));
                started.Release();
                return gate.Task;
            },
            time);

        // Startup observation populates stale cached residency with model-old.
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var startup));
        var staleModel = new ResidentModelReport
        {
            Model = "hf:ggml-org/stale-model:Q4_0",
            DeviceMemoryBytes = new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 1_288_490_188UL },
            KeepAliveSeconds = 300,
        };
        startup.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Loaded,
            [staleModel]));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        // A health-only timer tick preserves cached residency while idle.
        window.RaiseTick();
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var tick));
        Assert.IsFalse(tick.IncludeResidents);
        tick.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.NotQueried,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        Assert.AreEqual(1, app.CurrentResidents.Count);

        // Right-click captures anchor and launches async /ps refresh without blocking WndProc
        // and without immediately opening a stale cached menu.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 100, 200, HasPosition: true));

        Assert.AreEqual(0, window.ShownMenus.Count, "menu must wait asynchronously for fresh /ps rather than opening stale cache.");
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var menuRefresh));
        Assert.IsTrue(menuRefresh.IncludeResidents);

        // A second click while /ps is already in flight coalesces without spawning a duplicate observation.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 120, 240, HasPosition: true));
        Assert.AreEqual(0, calls.Count, "repeated click must coalesce onto the in-flight residency refresh.");

        // Daemon now holds model-fresh instead of stale-model.
        var freshModel = new ResidentModelReport
        {
            Model = "hf:ggml-org/fresh-model:Q8_0",
            DeviceMemoryBytes = new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 2_147_483_648UL },
            KeepAliveSeconds = 300,
        };
        menuRefresh.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Loaded,
            [freshModel]));

        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        await window.WaitForPostedMenuReadyAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count);
        Assert.AreEqual((120, 240), window.ShownMenuPositions[0]);
        Assert.IsTrue(
            window.ShownMenus[0].Any(row => row.Text?.Contains("fresh-model", StringComparison.Ordinal) == true),
            "menu must display the fresh loaded residents returned by /ps.");
        Assert.IsFalse(
            window.ShownMenus[0].Any(row => row.Text?.Contains("stale-model", StringComparison.Ordinal) == true),
            "menu must not display stale cached residents.");
    }

    [TestMethod]
    public async Task ShowMenu_WhenResidencyExceedsShortBudget_OpensCleanlyWithHonestUnavailableState()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-menu-timeout");
        var time = new TrayTestTimeProvider();
        var calls = new ConcurrentQueue<(bool IncludeResidents, TaskCompletionSource<TrayObservation> Gate)>();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (includeResidents, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                calls.Enqueue((includeResidents, gate));
                started.Release();
                return gate.Task;
            },
            time);

        // Startup observation populates cached residency.
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var startup));
        startup.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Loaded,
            [new ResidentModelReport
            {
                Model = "hf:ggml-org/stale-model:Q4_0",
                DeviceMemoryBytes = new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = 1_048_576UL },
                KeepAliveSeconds = 300,
            }]));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        // Right-click triggers /ps refresh that stalls beyond the short menu budget.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 50, 75, HasPosition: true));
        Assert.AreEqual(0, window.ShownMenus.Count);
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var stalledRefresh));

        // Just before the budget elapses, menu is still waiting.
        time.Advance(TrayApplication.MenuRefreshTimeout - TimeSpan.FromMilliseconds(1));
        Assert.AreEqual(0, window.ShownMenus.Count);

        // Once the short budget elapses, WM_APP MenuReady fires and opens the menu with honest unavailable state.
        time.Advance(TimeSpan.FromMilliseconds(1));
        await window.WaitForPostedMenuReadyAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count);
        Assert.AreEqual((50, 75), window.ShownMenuPositions[0]);
        Assert.IsTrue(
            window.ShownMenus[0].Any(row => row.Text == "Loaded models unavailable"),
            "timed-out menu refresh must report honest unavailable residency rather than stale cache.");
        Assert.IsFalse(
            window.ShownMenus[0].Any(row => row.Text?.Contains("stale-model", StringComparison.Ordinal) == true));

        // When the stalled observation eventually finishes later, it updates state silently without opening a second menu.
        stalledRefresh.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count, "late observation after budget timeout must not pop a second menu.");
    }

    [TestMethod]
    public async Task ShowMenu_ColdStartRightClickBeforeFirstObservation_TimesOutWithHonestUnavailableStatus()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-cold-start-timeout");
        var time = new TrayTestTimeProvider();
        var calls = new ConcurrentQueue<(bool IncludeResidents, TaskCompletionSource<TrayObservation> Gate)>();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (includeResidents, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                calls.Enqueue((includeResidents, gate));
                started.Release();
                return gate.Task;
            },
            time);

        // Startup observation is still in flight; no real observation has ever been applied.
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var firstObservation));
        Assert.IsFalse(
            app.CurrentView.Summary.Contains("Not running, no service installed", StringComparison.OrdinalIgnoreCase),
            "initial cold-start view must not fabricate a 'Not running, no service installed' claim.");

        // User right-clicks immediately on cold start before the first observation finishes.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 64, 96, HasPosition: true));
        Assert.AreEqual(0, window.ShownMenus.Count);
        Assert.AreEqual(0, calls.Count, "cold-start click must coalesce onto the in-flight initial observation.");

        // Advance past the 300ms menu-refresh budget while the first observation is still pending.
        time.Advance(TrayApplication.MenuRefreshTimeout);
        await window.WaitForPostedMenuReadyAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count);
        Assert.AreEqual((64, 96), window.ShownMenuPositions[0]);

        var coldStartMenu = window.ShownMenus[0];
        Assert.AreEqual("Status unavailable — checking service...", coldStartMenu[0].Text);
        Assert.IsFalse(
            coldStartMenu.Any(row => row.Text?.Contains("Not running", StringComparison.OrdinalIgnoreCase) == true),
            "cold-start timed-out menu must not claim the service is not running.");
        Assert.IsFalse(
            coldStartMenu.Any(row => row.Text?.Contains("no service installed", StringComparison.OrdinalIgnoreCase) == true),
            "cold-start timed-out menu must not claim no service is installed.");
        Assert.IsFalse(
            coldStartMenu.Any(row => row.Text?.Contains("rin service install", StringComparison.OrdinalIgnoreCase) == true),
            "cold-start timed-out menu must not instruct installing a service before SCM is observed.");

        var startRow = coldStartMenu.Single(row => row.Command == TrayApplication.CommandStart);
        var stopRow = coldStartMenu.Single(row => row.Command == TrayApplication.CommandStop);
        Assert.IsFalse(startRow.Enabled, "Start service must stay disabled while status is unavailable.");
        Assert.IsFalse(stopRow.Enabled, "Stop service must stay disabled while status is unavailable.");

        // When the first real observation finally arrives later, it updates state silently without opening a second menu.
        firstObservation.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count, "late first observation must not pop a second menu.");
        Assert.AreEqual(TrayCondition.Running, app.CurrentView.Condition);
        Assert.AreEqual("Running as a service", app.CurrentView.Summary);

        // Subsequent right-click after the real observation shows the real observed status.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 70, 100, HasPosition: true));
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var secondObservation));
        secondObservation.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        await window.WaitForPostedMenuReadyAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedMenuReady();

        Assert.AreEqual(2, window.ShownMenus.Count);
        Assert.AreEqual("Running as a service", window.ShownMenus[1][0].Text);
        Assert.IsTrue(window.ShownMenus[1].Single(row => row.Command == TrayApplication.CommandStop).Enabled);
    }

    [TestMethod]
    public async Task ShowMenu_ColdStartInitialObservationFailure_RendersHonestUnavailableStatus()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-cold-start-failure");
        var time = new TrayTestTimeProvider();
        var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (_, _) =>
            {
                started.Release();
                return gate.Task;
            },
            time);

        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));

        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 20, 30, HasPosition: true));
        gate.SetException(new InvalidOperationException("SCM temporarily unavailable"));

        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        await window.WaitForPostedMenuReadyAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedMenuReady();

        Assert.AreEqual(1, window.ShownMenus.Count);
        var menu = window.ShownMenus[0];
        Assert.AreEqual("Status unavailable — checking service...", menu[0].Text);
        Assert.IsFalse(menu.Any(row => row.Text?.Contains("no service installed", StringComparison.OrdinalIgnoreCase) == true));
        Assert.IsFalse(menu.Single(row => row.Command == TrayApplication.CommandStart).Enabled);
        Assert.IsFalse(menu.Single(row => row.Command == TrayApplication.CommandStop).Enabled);
    }

    [TestMethod]
    public async Task ShowMenu_DisposalWhileMenuRefreshPending_NeverOpensMenuPostDispose()
    {
        var shell = new RecordingTrayShell();
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-menu-dispose");
        var time = new TrayTestTimeProvider();
        var calls = new ConcurrentQueue<(bool IncludeResidents, TaskCompletionSource<TrayObservation> Gate)>();
        var started = new SemaphoreSlim(0);

        var app = CreateApp(
            window,
            icon,
            (includeResidents, _) =>
            {
                var gate = new TaskCompletionSource<TrayObservation>(TaskCreationOptions.RunContinuationsAsynchronously);
                calls.Enqueue((includeResidents, gate));
                started.Release();
                return gate.Task;
            },
            time);

        // Complete startup observation.
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var startup));
        startup.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();

        // Start a menu refresh, then dispose before /ps finishes or the short budget elapses.
        window.RaiseNotified(new TrayCallback(Win32.WM_CONTEXTMENU, 1, 10, 20, HasPosition: true));
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsTrue(calls.TryDequeue(out var pendingRefresh));

        app.Dispose();

        // Advance past the menu budget AND complete the in-flight observation afterwards.
        time.Advance(TrayApplication.MenuRefreshTimeout + TimeSpan.FromSeconds(1));
        pendingRefresh.Gate.SetResult(new TrayObservation(
            ServicePresence.Running,
            DaemonPresence.Ours,
            DefaultEndpoint,
            ResidencyState.Empty,
            []));
        window.DispatchPostedObservations();
        window.DispatchPostedMenuReady();

        Assert.AreEqual(0, window.ShownMenus.Count, "no menu may ever open after disposal.");
    }

    [TestMethod]
    public async Task IconRecovery_RetriesWithBoundedBackoffIndependentOfDaemonStateChange()
    {
        var shell = new RecordingTrayShell { FailCommand = Win32.NIM_ADD };
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-backoff");
        var time = new TrayTestTimeProvider();
        var started = new SemaphoreSlim(0);

        using var app = CreateApp(
            window,
            icon,
            (_, _) =>
            {
                started.Release();
                return Task.FromResult(new TrayObservation(
                    ServicePresence.NotInstalled,
                    DaemonPresence.Unreachable,
                    DefaultEndpoint,
                    ResidencyState.NotQueried,
                    []));
            },
            time);

        // Initial Show failed at t = 0 -> desired visible, not registered, next retry at t = 5s.
        Assert.IsTrue(icon.DesiredVisible);
        Assert.IsFalse(icon.Registered);
        var addAttempts = shell.Calls.Count(call => call.Command == Win32.NIM_ADD);
        Assert.AreEqual(1, addAttempts);

        // Complete startup observation (state unchanged: Stopped).
        Assert.IsTrue(await started.WaitAsync(TimeSpan.FromSeconds(5)));
        await window.WaitForPostedObservationAsync(TimeSpan.FromSeconds(5));
        window.DispatchPostedObservations();
        Assert.AreEqual(1, shell.Calls.Count(call => call.Command == Win32.NIM_ADD));

        // At t = 4s (< 5s backoff), tick must not retry yet.
        time.Advance(TimeSpan.FromSeconds(4));
        window.RaiseTick();
        Assert.AreEqual(1, shell.Calls.Count(call => call.Command == Win32.NIM_ADD));

        // At t = 5s, tick retries even though daemon state never changed (attempt #2 fails -> next backoff 10s).
        time.Advance(TimeSpan.FromSeconds(1));
        window.RaiseTick();
        Assert.AreEqual(2, shell.Calls.Count(call => call.Command == Win32.NIM_ADD));

        // At t = 10s (only 5s after attempt #2 < 10s backoff), tick must wait.
        time.Advance(TimeSpan.FromSeconds(5));
        window.RaiseTick();
        Assert.AreEqual(2, shell.Calls.Count(call => call.Command == Win32.NIM_ADD));

        // At t = 15s (10s after attempt #2), Shell now succeeds -> icon recovers with zero daemon state change.
        shell.FailCommand = null;
        time.Advance(TimeSpan.FromSeconds(5));
        window.RaiseTick();
        Assert.AreEqual(3, shell.Calls.Count(call => call.Command == Win32.NIM_ADD));
        Assert.IsTrue(icon.Registered);

        // Verify bounded backoff progression caps at 60s.
        Assert.AreEqual(TimeSpan.FromSeconds(5), TrayApplication.ComputeIconRetryDelay(1));
        Assert.AreEqual(TimeSpan.FromSeconds(10), TrayApplication.ComputeIconRetryDelay(2));
        Assert.AreEqual(TimeSpan.FromSeconds(20), TrayApplication.ComputeIconRetryDelay(3));
        Assert.AreEqual(TimeSpan.FromSeconds(40), TrayApplication.ComputeIconRetryDelay(4));
        Assert.AreEqual(TimeSpan.FromSeconds(60), TrayApplication.ComputeIconRetryDelay(5));
        Assert.AreEqual(TimeSpan.FromSeconds(60), TrayApplication.ComputeIconRetryDelay(10));
    }

    [TestMethod]
    public void TaskbarCreated_ResetsBackoffAndRecoversIconImmediately()
    {
        var shell = new RecordingTrayShell { FailCommand = Win32.NIM_ADD };
        var window = new FakeTrayWindow();
        var icon = new NotifyIcon(shell, 1, "test-taskbar");
        var time = new TrayTestTimeProvider();

        using var app = CreateApp(
            window,
            icon,
            (_, _) => new TaskCompletionSource<TrayObservation>().Task,
            time);

        Assert.IsFalse(icon.Registered);

        // Still inside the 5s backoff window (t = 1s), Explorer broadcasts TaskbarCreated.
        time.Advance(TimeSpan.FromSeconds(1));
        shell.FailCommand = null;
        window.RaiseTaskbarCreated();

        Assert.IsTrue(icon.Registered, "TaskbarCreated must reset backoff and recover immediately.");
    }

    [TestMethod]
    public async Task CommandModels_ResolvesConfiguredStorePathsFromConfigFileAndEnvironment()
    {
        var root = Path.Combine(Path.GetTempPath(), $"rin-tray-paths-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);

        try
        {
            var configPath = Path.Combine(root, "config.json");
            var configuredModels = Path.Combine(root, "custom-models");
            var envModels = Path.Combine(root, "env-models");

            await StorePaths.SaveConfigurationAsync(
                new StoreConfiguration { ModelsPath = configuredModels },
                configPath);

            var fromConfig = await TrayApplication.ResolveModelsFolderAsync(
                configurationPath: configPath,
                environment: _ => null,
                cancellationToken: CancellationToken.None);
            Assert.AreEqual(Path.GetFullPath(configuredModels), fromConfig);

            var fromEnv = await TrayApplication.ResolveModelsFolderAsync(
                configurationPath: configPath,
                environment: name => string.Equals(name, "RODEL_INFERENCE_MODELS", StringComparison.Ordinal) ? envModels : null,
                cancellationToken: CancellationToken.None);
            Assert.AreEqual(Path.GetFullPath(envModels), fromEnv);

            // End-to-end command invocation on TrayApplication opens the resolved configured folder.
            var shell = new RecordingTrayShell();
            var window = new FakeTrayWindow();
            var icon = new NotifyIcon(shell, 1, "test-models-cmd");
            var opened = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

            using var app = TrayApplication.CreateForTest(
                window,
                icon,
                condition => (nint)(10 + (int)condition),
                (_, _) => new TaskCompletionSource<TrayObservation>().Task,
                new TrayTestTimeProvider(),
                readLogon: () => LogonState.Off,
                resolveModelsFolderAsync: token => TrayApplication.ResolveModelsFolderAsync(
                    configurationPath: configPath,
                    environment: _ => null,
                    cancellationToken: token),
                openTarget: target => _ = opened.TrySetResult(target),
                startService: () => ServiceRequestResult.Accepted,
                stopService: () => ServiceRequestResult.Accepted);

            window.RaiseCommand(TrayApplication.CommandModels);

            var actualTarget = await opened.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.AreEqual(Path.GetFullPath(configuredModels), actualTarget);
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }

    private static TrayApplication CreateApp(
        ITrayWindow window,
        NotifyIcon icon,
        Func<bool, CancellationToken, Task<TrayObservation>> observeAsync,
        TimeProvider timeProvider) =>
        TrayApplication.CreateForTest(
            window,
            icon,
            condition => (nint)(10 + (int)condition),
            observeAsync,
            timeProvider,
            readLogon: () => LogonState.Off,
            resolveModelsFolderAsync: token => TrayApplication.ResolveModelsFolderAsync(
                configurationPath: null,
                environment: null,
                cancellationToken: token),
            openTarget: _ => { },
            startService: () => ServiceRequestResult.Accepted,
            stopService: () => ServiceRequestResult.Accepted);

    private sealed class FakeTrayWindow : ITrayWindow
    {
        private readonly SemaphoreSlim _posted = new(0);
        private readonly SemaphoreSlim _menuPosted = new(0);
        private int _pendingPosts;
        private int _pendingMenuPosts;

        public event Action? TaskbarCreated;

        public event Action<TrayCallback>? Notified;

        public event Action<uint>? CommandInvoked;

        public event Action? Tick;

        public event Action? ObservationReady;

        public event Action? MenuReady;

        public event Action? Closing;

        public nint Handle => 1;

        public List<IReadOnlyList<MenuRow>> ShownMenus { get; } = [];

        public List<(int X, int Y)> ShownMenuPositions { get; } = [];

        public void StartTicking(TimeSpan interval)
        {
        }

        public int Run() => 0;

        public void Quit() => Closing?.Invoke();

        public bool PostObservationReady()
        {
            Interlocked.Increment(ref _pendingPosts);
            _posted.Release();
            return true;
        }

        public bool PostMenuReady()
        {
            Interlocked.Increment(ref _pendingMenuPosts);
            _menuPosted.Release();
            return true;
        }

        public bool ShowMenu(IReadOnlyList<MenuRow> rows, int x, int y)
        {
            ShownMenus.Add(rows);
            ShownMenuPositions.Add((x, y));
            return true;
        }

        public bool TryGetIconRect(Guid item, out Win32.RECT rect)
        {
            rect = default;
            return false;
        }

        public (int X, int Y) GetCursorPosition() => (0, 0);

        public async Task WaitForPostedObservationAsync(TimeSpan timeout)
        {
            Assert.IsTrue(
                await _posted.WaitAsync(timeout),
                "timed out waiting for background observation to post WM_APP completion.");
        }

        public async Task WaitForPostedMenuReadyAsync(TimeSpan timeout)
        {
            Assert.IsTrue(
                await _menuPosted.WaitAsync(timeout),
                "timed out waiting for menu refresh to post WM_APP MenuReady.");
        }

        public void DispatchPostedObservations()
        {
            if (Interlocked.Exchange(ref _pendingPosts, 0) > 0)
            {
                ObservationReady?.Invoke();
            }
        }

        public void DispatchPostedMenuReady()
        {
            if (Interlocked.Exchange(ref _pendingMenuPosts, 0) > 0)
            {
                MenuReady?.Invoke();
            }
        }

        public void RaiseTick() => Tick?.Invoke();

        public void RaiseTaskbarCreated() => TaskbarCreated?.Invoke();

        public void RaiseNotified(TrayCallback callback) => Notified?.Invoke(callback);

        public void RaiseCommand(uint command) => CommandInvoked?.Invoke(command);

        public void Dispose()
        {
            _posted.Dispose();
            _menuPosted.Dispose();
        }
    }
}

/// <summary>Deterministic controllable <see cref="TimeProvider"/> for tray retry and timeout tests.</summary>
internal sealed class TrayTestTimeProvider : TimeProvider
{
    private readonly object _gate = new();
    private readonly List<ManualTimer> _timers = [];
    private DateTimeOffset _utcNow = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public override DateTimeOffset GetUtcNow()
    {
        lock (_gate)
        {
            return _utcNow;
        }
    }

    public void Advance(TimeSpan delta)
    {
        List<ManualTimer> due = [];
        lock (_gate)
        {
            _utcNow += delta;
            for (var i = _timers.Count - 1; i >= 0; i--)
            {
                var timer = _timers[i];
                if (timer.IsDue(_utcNow))
                {
                    due.Add(timer);
                    _timers.RemoveAt(i);
                }
            }
        }

        foreach (var timer in due)
        {
            timer.Fire();
        }
    }

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        var timer = new ManualTimer(this, callback, state);
        _ = timer.Change(dueTime, period);
        return timer;
    }

    private void Register(ManualTimer timer, TimeSpan dueTime)
    {
        var fireNow = false;
        lock (_gate)
        {
            _ = _timers.Remove(timer);
            if (dueTime == Timeout.InfiniteTimeSpan)
            {
                timer.DueAt = null;
                return;
            }

            if (dueTime <= TimeSpan.Zero)
            {
                timer.DueAt = _utcNow;
                fireNow = true;
            }
            else
            {
                timer.DueAt = _utcNow + dueTime;
                _timers.Add(timer);
            }
        }

        if (fireNow)
        {
            timer.Fire();
        }
    }

    private void Unregister(ManualTimer timer)
    {
        lock (_gate)
        {
            _ = _timers.Remove(timer);
            timer.DueAt = null;
        }
    }

    private sealed class ManualTimer(TrayTestTimeProvider owner, TimerCallback callback, object? state) : ITimer
    {
        private int _disposed;

        public DateTimeOffset? DueAt { get; set; }

        public bool IsDue(DateTimeOffset now) =>
            Volatile.Read(ref _disposed) == 0 && DueAt is { } due && now >= due;

        public bool Change(TimeSpan dueTime, TimeSpan period)
        {
            if (Volatile.Read(ref _disposed) != 0)
            {
                return false;
            }

            owner.Register(this, dueTime);
            return true;
        }

        public void Fire()
        {
            if (Volatile.Read(ref _disposed) == 0)
            {
                callback(state);
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                owner.Unregister(this);
            }
        }

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }
    }
}

[SupportedOSPlatform("windows")]
internal sealed class RecordingTrayShell : ITrayShell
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
