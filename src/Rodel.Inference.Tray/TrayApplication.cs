// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// The tray: an icon that reflects the daemon, and a menu that acts on it.
/// </summary>
/// <remarks>
/// <para>
/// It observes and controls; it never owns. No daemon is started as a child of this process, so
/// exiting the tray cannot take one away from an application that is using it — the property ADR
/// 0008 and ADR 0010 exist to protect. <see cref="TrayStatePolicy"/> holds every decision about
/// what that implies; this class is the part that touches Windows.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed class TrayApplication : IDisposable
{
    private const string DocumentationUrl = "https://rodel-inference.pages.dev";

    private const uint CommandStart = 100;
    private const uint CommandStop = 101;
    private const uint CommandModels = 102;
    private const uint CommandDocumentation = 103;
    private const uint CommandLogon = 104;
    private const uint CommandExit = 105;

    private static readonly TimeSpan RefreshInterval = TimeSpan.FromSeconds(5);

    private readonly TrayWindow _window;
    private readonly NotifyIcon _icon;
    private readonly IconSet _icons;
    private readonly DaemonObserver _observer;

    private TrayView _view;
    private IReadOnlyList<ResidentModelReport> _residents = [];
    private string? _notice;
    private bool _refreshing;
    private bool _disposed;

    private TrayApplication(TrayWindow window, NotifyIcon icon, IconSet icons, DaemonObserver observer)
    {
        _window = window;
        _icon = icon;
        _icons = icons;
        _observer = observer;
        _view = TrayStatePolicy.Describe(TrayObservation.Empty);
    }

    /// <summary>Builds the tray and puts its icon on screen.</summary>
    /// <returns>The running tray.</returns>
    public static TrayApplication Create()
    {
        var window = TrayWindow.Create();
        var icons = IconSet.Load();
        var icon = new NotifyIcon(ShellTrayApi.Instance, window.Handle, "Rodel.Inference.Tray");
        var observer = new DaemonObserver();

        var application = new TrayApplication(window, icon, icons, observer);

        window.TaskbarCreated += application.OnTaskbarCreated;
        window.Notified += application.OnNotified;
        window.CommandInvoked += application.OnCommand;
        window.Tick += application.OnTick;
        window.Closing += application.OnClosing;

        _ = icon.Show(icons[application._view.Condition], application.ToolTip());
        window.StartTicking(RefreshInterval);

        // The first observation runs immediately so the icon is honest within a moment of appearing
        // rather than at the first tick.
        application.BeginRefresh(includeResidents: false);
        return application;
    }

    /// <summary>Runs until the tray exits.</summary>
    /// <returns>The process exit code.</returns>
    public int Run() => _window.Run();

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _icon.Dispose();
        _icons.Dispose();
        _observer.Dispose();
        _window.Dispose();
    }

    /// <summary>
    /// Builds the menu for a state.
    /// </summary>
    /// <param name="view">What the policy decided.</param>
    /// <param name="residents">What the daemon is holding.</param>
    /// <param name="logon">Whether the tray starts with Windows.</param>
    /// <param name="notice">The outcome of the last action, if it is still worth showing.</param>
    /// <returns>The rows to render.</returns>
    /// <remarks>
    /// Static and pure, so the menu a given state produces is asserted as data. A disabled row
    /// carries its reason in its own text: a greyed item with no explanation tells the user only
    /// that they cannot have what they wanted.
    /// </remarks>
    public static IReadOnlyList<MenuRow> BuildMenu(
        TrayView view,
        IReadOnlyList<ResidentModelReport> residents,
        LogonState logon,
        string? notice)
    {
        ArgumentNullException.ThrowIfNull(view);
        ArgumentNullException.ThrowIfNull(residents);

        var rows = new List<MenuRow>
        {
            MenuRow.Caption(view.Summary),
        };

        if (view.Endpoint is { } endpoint)
        {
            rows.Add(MenuRow.Caption($"   {endpoint}"));
        }

        if (notice is not null)
        {
            rows.Add(MenuRow.Caption($"   {notice}"));
        }

        rows.Add(MenuRow.Separator);

        if (view.Condition is TrayCondition.Running)
        {
            rows.Add(residents.Count == 0
                ? MenuRow.Caption("No model loaded")
                : MenuRow.Caption("Loaded"));

            foreach (var resident in residents)
            {
                rows.Add(MenuRow.Caption($"   {Describe(resident)}"));
            }

            rows.Add(MenuRow.Separator);
        }

        rows.Add(new MenuRow(CommandStart, view.Start.Label, view.Start.Enabled));
        AddReason(rows, view.Start);
        rows.Add(new MenuRow(CommandStop, view.Stop.Label, view.Stop.Enabled));
        AddReason(rows, view.Stop);
        rows.Add(MenuRow.Separator);
        rows.Add(new MenuRow(CommandModels, "Open models folder"));
        rows.Add(new MenuRow(CommandDocumentation, "Documentation"));
        rows.Add(new MenuRow(
            CommandLogon,
            "Start with Windows",
            logon is not LogonState.BlockedByWindows,
            logon is LogonState.On));

        if (logon is LogonState.BlockedByWindows)
        {
            rows.Add(MenuRow.Caption("   turned off in Windows Startup Apps"));
        }

        rows.Add(MenuRow.Separator);
        rows.Add(new MenuRow(CommandExit, view.ExitLabel));

        return rows;
    }

    /// <summary>Adds a disabled action's reason underneath it.</summary>
    /// <param name="rows">The rows being built.</param>
    /// <param name="action">The action.</param>
    private static void AddReason(List<MenuRow> rows, TrayAction action)
    {
        if (action.Reason is { } reason)
        {
            rows.Add(MenuRow.Caption($"   {reason}"));
        }
    }

    /// <summary>
    /// Describes one resident model in a single line.
    /// </summary>
    /// <param name="resident">The model.</param>
    /// <returns>Its one-line description.</returns>
    public static string Describe(ResidentModelReport resident)
    {
        ArgumentNullException.ThrowIfNull(resident);

        var total = 0UL;
        foreach (var bytes in resident.DeviceMemoryBytes.Values)
        {
            total += bytes;
        }

        var devices = resident.DeviceMemoryBytes.Count == 0
            ? "no device reported"
            : string.Join(", ", resident.DeviceMemoryBytes.Keys.Order(StringComparer.Ordinal));

        var activity = resident.ActiveRequests > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{resident.ActiveRequests} in flight")
            : $"keep-alive {KeepAlive(resident.KeepAliveSeconds)}";

        return $"{resident.Model} · {Bytes(total)} on {devices} · {activity}";
    }

    /// <summary>Formats a keep-alive the way the command line does.</summary>
    /// <param name="seconds">The keep-alive in seconds.</param>
    /// <returns>Its description.</returns>
    public static string KeepAlive(double seconds) => seconds switch
    {
        < 0 => "until evicted",
        0 => "none",
        _ => TimeSpan.FromSeconds(seconds).ToString("g", CultureInfo.InvariantCulture),
    };

    private static string Bytes(ulong value) => value switch
    {
        >= 1024UL * 1024 * 1024 => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0 / 1024 / 1024:F1} GB"),
        >= 1024UL * 1024 => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0 / 1024:F0} MB"),
        _ => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0:F0} KB"),
    };

    private string ToolTip()
    {
        var text = $"Rodel.Inference — {_view.Summary}";
        return text.Length <= NotifyIcon.MaxToolTipLength
            ? text
            : text[..NotifyIcon.MaxToolTipLength];
    }

    private void OnTaskbarCreated() => _icon.Recover();

    private void OnClosing() => _icon.Hide();

    private void OnTick() => BeginRefresh(includeResidents: false);

    private void OnNotified(TrayCallback callback)
    {
        // Both buttons open the menu. There is no primary action to reserve a left click for: the
        // tray has no window to show, and a click that does nothing reads as a broken icon.
        if (callback.Notification is not (Win32.NIN_SELECT or Win32.NIN_KEYSELECT or Win32.WM_CONTEXTMENU))
        {
            return;
        }

        ShowMenu(callback);
    }

    private void ShowMenu(TrayCallback callback)
    {
        // Asked for here rather than on the timer: this is the only moment the answer is looked at,
        // and it is the expensive half of the observation.
        Refresh(includeResidents: true);

        var (x, y) = Anchor(callback);
        var logon = RunAtLogon.Read();
        var rows = BuildMenu(_view, _residents, logon, _notice);

        // Cleared once shown. A notice that outlives the menu it belongs to becomes a stale claim
        // about the machine.
        _notice = null;

        var command = PopupMenu.Show(_window.Handle, rows, x, y);
        if (command != 0)
        {
            OnCommand(command);
        }
    }

    private (int X, int Y) Anchor(TrayCallback callback)
    {
        if (callback.HasPosition)
        {
            return (callback.X, callback.Y);
        }

        // A keyboard invocation carries no point, so the icon's own rectangle is the anchor. The
        // cursor is the last resort, and it is wrong often enough to be worth trying the Shell
        // first: the pointer may be nowhere near the notification area.
        if (ShellTrayApi.Instance.TryGetRect(_window.Handle, _icon.Item, out var rect))
        {
            return (rect.Left + ((rect.Right - rect.Left) / 2), rect.Top);
        }

        return CursorPosition();
    }

    private static unsafe (int X, int Y) CursorPosition()
    {
        Win32.POINT point;
        return Win32.GetCursorPos(&point) ? (point.X, point.Y) : (0, 0);
    }

    private void OnCommand(uint command)
    {
        switch (command)
        {
            case CommandStart:
                _notice = Report(ElevatedServiceControl.Start(), "start");
                ScheduleFollowUp();
                break;

            case CommandStop:
                _notice = Report(ElevatedServiceControl.Stop(), "stop");
                ScheduleFollowUp();
                break;

            case CommandModels:
                Open(StorePaths.Resolve().Models.Path);
                break;

            case CommandDocumentation:
                Open(DocumentationUrl);
                break;

            case CommandLogon:
                ToggleLogon();
                break;

            case CommandExit:
                _window.Quit();
                break;

            default:
                break;
        }
    }

    private static string? Report(ServiceRequestResult result, string verb) => result switch
    {
        ServiceRequestResult.Declined => $"not asked to {verb}: the permission prompt was dismissed",
        ServiceRequestResult.Failed => $"could not ask the service to {verb}",
        _ => null,
    };

    private void ToggleLogon()
    {
        var executable = Environment.ProcessPath;
        if (executable is null)
        {
            _notice = "could not determine this executable's path";
            return;
        }

        var state = RunAtLogon.Read();
        if (state is LogonState.BlockedByWindows)
        {
            // Windows owns this decision once the user has made it there. Rewriting the Run value
            // to override it is LM Studio #303.
            _notice = "turn it back on in Settings, Apps, Startup";
            return;
        }

        _notice = RunAtLogon.Write(state is not LogonState.On, executable);
    }

    private static void Open(string target)
    {
        try
        {
            // ShellExecute, not a shell command. Opening a folder through cmd.exe is what left
            // ollama's "View logs" showing a blank console window (#11378).
            using var process = Process.Start(new ProcessStartInfo(target) { UseShellExecute = true });
        }
        catch (Exception failure) when (failure is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            // Nothing to report: the user asked to look at something and the shell declined.
        }
    }

    private void ScheduleFollowUp()
    {
        // sc.exe returns as soon as the Service Control Manager accepts the request, so the state
        // that matters arrives a moment later. Re-observing on the next tick is enough; the icon is
        // never more than one interval behind.
        BeginRefresh(includeResidents: false);
    }

    private void BeginRefresh(bool includeResidents)
    {
        if (_refreshing)
        {
            return;
        }

        _refreshing = true;
        _ = Task.Run(async () =>
        {
            try
            {
                var observation = await _observer.ObserveAsync(includeResidents).ConfigureAwait(false);
                Apply(observation);
            }
            catch (Exception)
            {
                // An observation that cannot be made leaves the last one standing rather than
                // taking the tray down.
            }
            finally
            {
                _refreshing = false;
            }
        });
    }

    private void Refresh(bool includeResidents)
    {
        // Synchronous on purpose: the menu is about to be built from this, and building it from the
        // previous observation would show the user a state that is one interval old at the exact
        // moment they asked.
        try
        {
            Apply(_observer.ObserveAsync(includeResidents).GetAwaiter().GetResult());
        }
        catch (Exception)
        {
            // Keep the last known state.
        }
    }

    private void Apply(TrayObservation observation)
    {
        var view = TrayStatePolicy.Describe(observation);
        var changed = view.Condition != _view.Condition || !string.Equals(view.Summary, _view.Summary, StringComparison.Ordinal);

        _view = view;
        _residents = observation.Residents;

        if (changed)
        {
            _ = _icon.Update(_icons[view.Condition], ToolTip());
        }
    }
}
