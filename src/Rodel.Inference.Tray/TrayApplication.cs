// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Collections.Concurrent;
using System.Diagnostics;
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
/// <para>
/// The Win32 message thread is the sole owner of all UI and notification-icon state. Background
/// observations run asynchronously under a lifetime <see cref="CancellationTokenSource"/> with at
/// most one in-flight observation at a time and post their generation-tagged completions back to
/// the UI thread via <see cref="Win32.TrayObservationMessage"/>.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed partial class TrayApplication : IDisposable
{
    private const string DocumentationUrl = "https://rodel-inference.pages.dev";

    internal const uint CommandStart = 100;
    internal const uint CommandStop = 101;
    internal const uint CommandModels = 102;
    internal const uint CommandDocumentation = 103;
    internal const uint CommandLogon = 104;
    internal const uint CommandExit = 105;

    internal static readonly TimeSpan RefreshInterval = TimeSpan.FromSeconds(5);
    internal static readonly TimeSpan MenuRefreshTimeout = TimeSpan.FromMilliseconds(300);
    internal static readonly TimeSpan IconRetryBaseDelay = TimeSpan.FromSeconds(5);
    internal static readonly TimeSpan IconRetryMaxDelay = TimeSpan.FromSeconds(60);

    private readonly ITrayWindow _window;
    private readonly NotifyIcon _icon;
    private readonly Func<TrayCondition, nint> _iconLookup;
    private readonly IDisposable? _ownedResources;
    private readonly Func<bool, CancellationToken, Task<TrayObservation>> _observeAsync;
    private readonly TimeProvider _timeProvider;
    private readonly Func<LogonState> _readLogon;
    private readonly Func<CancellationToken, ValueTask<string>> _resolveModelsFolderAsync;
    private readonly Action<string> _openTarget;
    private readonly Func<ServiceRequestResult> _startService;
    private readonly Func<ServiceRequestResult> _stopService;
    private readonly CancellationTokenSource _lifetime = new();
    private readonly ConcurrentQueue<ObservationCompletion> _completions = new();
    private readonly ConcurrentQueue<MenuReadySignal> _menuSignals = new();

    private TrayView _view;
    private bool _hasObservation;
    private Uri? _observedEndpoint;
    private IReadOnlyList<ResidentModelReport> _residents = [];
    private ResidencyState _residency = ResidencyState.Unavailable;
    private string? _notice;
    private long _generation;
    private long _activeGeneration;
    private bool _activeIncludeResidents;
    private long _lastAppliedGeneration;
    private long _minimumAcceptedGeneration;
    private bool _inFlight;
    private bool _pendingRefresh;
    private bool _pendingIncludeResidents;
    private PendingMenuRequest? _pendingMenu;
    private ITimer? _pendingMenuTimer;
    private long _menuRequestId;
    private long _lastShownMenuRequestId;
    private int _iconRetryAttempts;
    private DateTimeOffset? _nextIconRetryAt;
    private int _closing;
    private int _disposed;

    private TrayApplication(
        ITrayWindow window,
        NotifyIcon icon,
        Func<TrayCondition, nint> iconLookup,
        IDisposable? ownedResources,
        Func<bool, CancellationToken, Task<TrayObservation>> observeAsync,
        TimeProvider timeProvider,
        Func<LogonState> readLogon,
        Func<CancellationToken, ValueTask<string>> resolveModelsFolderAsync,
        Action<string> openTarget,
        Func<ServiceRequestResult> startService,
        Func<ServiceRequestResult> stopService)
    {
        _window = window;
        _icon = icon;
        _iconLookup = iconLookup;
        _ownedResources = ownedResources;
        _observeAsync = observeAsync;
        _timeProvider = timeProvider;
        _readLogon = readLogon;
        _resolveModelsFolderAsync = resolveModelsFolderAsync;
        _openTarget = openTarget;
        _startService = startService;
        _stopService = stopService;
        _view = TrayStatePolicy.Pending;
    }

    /// <summary>The current view owned by the UI thread.</summary>
    internal TrayView CurrentView => _view;

    /// <summary>The current cached resident models owned by the UI thread.</summary>
    internal IReadOnlyList<ResidentModelReport> CurrentResidents => _residents;

    /// <summary>The last generation applied on the UI thread.</summary>
    internal long LastAppliedGeneration => _lastAppliedGeneration;

    private bool IsShuttingDown =>
        Volatile.Read(ref _disposed) != 0 || Volatile.Read(ref _closing) != 0;

    /// <summary>Builds the tray and puts its icon on screen.</summary>
    /// <returns>The running tray.</returns>
    public static TrayApplication Create()
    {
        var window = TrayWindow.Create();
        var icons = IconSet.Load();
        var icon = new NotifyIcon(ShellTrayApi.Instance, window.Handle, "Rodel.Inference.Tray");
        var observer = new DaemonObserver();

        var application = new TrayApplication(
            window,
            icon,
            condition => icons[condition],
            new OwnedResources(icons, observer),
            observer.ObserveAsync,
            TimeProvider.System,
            RunAtLogon.Read,
            token => ResolveModelsFolderAsync(configurationPath: null, environment: null, token),
            Open,
            ElevatedServiceControl.Start,
            ElevatedServiceControl.Stop);

        application.Initialize();
        return application;
    }

    /// <summary>Creates a headless tray controller wired to injectable collaborators for deterministic tests.</summary>
    internal static TrayApplication CreateForTest(
        ITrayWindow window,
        NotifyIcon icon,
        Func<TrayCondition, nint> iconLookup,
        Func<bool, CancellationToken, Task<TrayObservation>> observeAsync,
        TimeProvider timeProvider,
        Func<LogonState> readLogon,
        Func<CancellationToken, ValueTask<string>> resolveModelsFolderAsync,
        Action<string> openTarget,
        Func<ServiceRequestResult> startService,
        Func<ServiceRequestResult> stopService)
    {
        ArgumentNullException.ThrowIfNull(window);
        ArgumentNullException.ThrowIfNull(icon);
        ArgumentNullException.ThrowIfNull(iconLookup);
        ArgumentNullException.ThrowIfNull(observeAsync);
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(readLogon);
        ArgumentNullException.ThrowIfNull(resolveModelsFolderAsync);
        ArgumentNullException.ThrowIfNull(openTarget);
        ArgumentNullException.ThrowIfNull(startService);
        ArgumentNullException.ThrowIfNull(stopService);

        var application = new TrayApplication(
            window,
            icon,
            iconLookup,
            ownedResources: null,
            observeAsync,
            timeProvider,
            readLogon,
            resolveModelsFolderAsync,
            openTarget,
            startService,
            stopService);

        application.Initialize();
        return application;
    }

    /// <summary>Runs until the tray exits.</summary>
    /// <returns>The process exit code.</returns>
    public int Run() => _window.Run();

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _lifetime.Cancel();
        Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();
        _pendingMenu = null;

        _window.TaskbarCreated -= OnTaskbarCreated;
        _window.Notified -= OnNotified;
        _window.CommandInvoked -= OnCommand;
        _window.Tick -= OnTick;
        _window.ObservationReady -= OnObservationReady;
        _window.MenuReady -= OnMenuReady;
        _window.Closing -= OnClosing;

        while (_completions.TryDequeue(out _))
        {
        }

        while (_menuSignals.TryDequeue(out _))
        {
        }

        _icon.Dispose();
        _ownedResources?.Dispose();
        _window.Dispose();
        _lifetime.Dispose();
    }

    /// <summary>
    /// Computes the bounded exponential backoff delay before the next icon registration retry.
    /// </summary>
    /// <param name="failureAttempt">1-based consecutive failure count.</param>
    /// <returns>The bounded delay.</returns>
    internal static TimeSpan ComputeIconRetryDelay(int failureAttempt)
    {
        var exponent = Math.Clamp(failureAttempt - 1, 0, 10);
        var seconds = IconRetryBaseDelay.TotalSeconds * (1 << exponent);
        return TimeSpan.FromSeconds(Math.Min(seconds, IconRetryMaxDelay.TotalSeconds));
    }

    /// <summary>Enqueues an observation completion and wakes the UI thread via <see cref="Win32.TrayObservationMessage"/>.</summary>
    internal void PostCompletion(long generation, TrayObservation? observation) =>
        PostCompletion(
            generation,
            includedResidents: observation?.Residency is not (null or ResidencyState.NotQueried),
            observation);

    private void PostCompletion(long generation, bool includedResidents, TrayObservation? observation)
    {
        if (IsShuttingDown)
        {
            return;
        }

        _completions.Enqueue(new ObservationCompletion(generation, includedResidents, observation));
        _ = _window.PostObservationReady();
    }

    private void PostMenuReady(MenuReadySignal signal)
    {
        if (IsShuttingDown)
        {
            return;
        }

        _menuSignals.Enqueue(signal);
        _ = _window.PostMenuReady();
    }

    private void Initialize()
    {
        _window.TaskbarCreated += OnTaskbarCreated;
        _window.Notified += OnNotified;
        _window.CommandInvoked += OnCommand;
        _window.Tick += OnTick;
        _window.ObservationReady += OnObservationReady;
        _window.MenuReady += OnMenuReady;
        _window.Closing += OnClosing;

        if (!_icon.Show(_iconLookup(_view.Condition), ToolTip()))
        {
            ScheduleIconRetry();
        }

        _window.StartTicking(RefreshInterval);

        // The first observation runs asynchronously right away so cached status and residency are
        // warm without ever blocking the Win32 message thread.
        BeginRefresh(includeResidents: true, coalesceIfBusy: false);
    }

    private string ToolTip()
    {
        var text = $"Rodel.Inference — {_view.Summary}";
        return text.Length <= NotifyIcon.MaxToolTipLength
            ? text
            : text[..NotifyIcon.MaxToolTipLength];
    }

    private void OnTaskbarCreated()
    {
        if (IsShuttingDown)
        {
            return;
        }

        _iconRetryAttempts = 0;
        _nextIconRetryAt = null;
        _icon.SetPendingState(_iconLookup(_view.Condition), ToolTip());

        if (!_icon.Recover())
        {
            ScheduleIconRetry();
        }
    }

    private void OnClosing()
    {
        Volatile.Write(ref _closing, 1);
        _lifetime.Cancel();
        Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();
        _pendingMenu = null;
        _icon.Hide();
    }

    private void OnTick()
    {
        if (IsShuttingDown)
        {
            return;
        }

        TryRecoverIconIfDue();
        BeginRefresh(includeResidents: false, coalesceIfBusy: false);
    }

    private void OnNotified(TrayCallback callback)
    {
        if (IsShuttingDown)
        {
            return;
        }

        // Both buttons open the menu. There is no primary action to reserve a left click for: the
        // tray has no window to show, and a click that does nothing reads as a broken icon.
        if (callback.Notification is not (Win32.NIN_SELECT or Win32.NIN_KEYSELECT or Win32.WM_CONTEXTMENU))
        {
            return;
        }

        RequestMenu(callback);
    }

    private void RequestMenu(TrayCallback callback)
    {
        // TrackPopupMenuEx is modal once opened, so firing /ps afterwards could never update the
        // visible menu. Capture the click anchor now, run a bounded non-blocking async /ps refresh
        // (coalesced if one is already in flight), and post WM_APP back to the UI thread when the
        // fresh residency arrives or the short menu budget elapses.
        var (x, y) = Anchor(callback);
        var requestId = ++_menuRequestId;

        Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();

        long targetGeneration;
        if (_inFlight && _activeIncludeResidents && _activeGeneration >= _minimumAcceptedGeneration)
        {
            targetGeneration = _activeGeneration;
        }
        else if (_inFlight)
        {
            _pendingRefresh = true;
            _pendingIncludeResidents = true;
            targetGeneration = _generation + 1;
        }
        else
        {
            BeginRefresh(includeResidents: true, coalesceIfBusy: true);
            targetGeneration = _activeGeneration;
        }

        _pendingMenu = new PendingMenuRequest(requestId, x, y, targetGeneration);
        var timer = _timeProvider.CreateTimer(
            static state =>
            {
                var (owner, id, px, py) = ((TrayApplication, long, int, int))state!;
                owner.PostMenuReady(new MenuReadySignal(id, px, py, FromTimeoutTimer: true, ForceUnavailable: true));
            },
            (this, requestId, x, y),
            MenuRefreshTimeout,
            Timeout.InfiniteTimeSpan);
        Interlocked.Exchange(ref _pendingMenuTimer, timer)?.Dispose();
        if (IsShuttingDown)
        {
            Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();
        }
    }

    private void OnMenuReady()
    {
        if (IsShuttingDown)
        {
            while (_menuSignals.TryDequeue(out _))
            {
            }

            return;
        }

        while (_menuSignals.TryDequeue(out var signal))
        {
            if (IsShuttingDown || signal.RequestId <= _lastShownMenuRequestId)
            {
                continue;
            }

            if (signal.FromTimeoutTimer)
            {
                if (_pendingMenu is null || _pendingMenu.RequestId != signal.RequestId)
                {
                    continue;
                }

                _pendingMenu = null;
                Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();
            }
            else if (signal.RequestId < _menuRequestId)
            {
                continue;
            }

            _lastShownMenuRequestId = signal.RequestId;
            OpenMenuOnUiThread(signal.X, signal.Y, signal.ForceUnavailable);
        }
    }

    private void OpenMenuOnUiThread(int x, int y, bool forceUnavailable)
    {
        if (IsShuttingDown)
        {
            return;
        }

        TrayView menuView;
        IReadOnlyList<ResidentModelReport> menuResidents;
        if (!_hasObservation)
        {
            menuView = forceUnavailable ? TrayStatePolicy.PendingUnavailable : _view;
            menuResidents = [];
        }
        else if (forceUnavailable && _view.Condition is TrayCondition.Running)
        {
            menuView = _view with { Residency = ResidencyState.Unavailable };
            menuResidents = [];
        }
        else
        {
            menuView = _view;
            menuResidents = _residents;
        }

        var logon = _readLogon();
        var rows = BuildMenu(menuView, menuResidents, logon, _notice);

        // Cleared once shown. A notice that outlives the menu it belongs to becomes a stale claim
        // about the machine.
        _notice = null;

        _ = _window.ShowMenu(rows, x, y);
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
        if (_window.TryGetIconRect(_icon.Item, out var rect))
        {
            return (rect.Left + ((rect.Right - rect.Left) / 2), rect.Top);
        }

        return _window.GetCursorPosition();
    }

    private void OnCommand(uint command)
    {
        if (IsShuttingDown)
        {
            return;
        }

        switch (command)
        {
            case CommandStart:
                _notice = Report(_startService(), "start");
                ScheduleFollowUp();
                break;

            case CommandStop:
                _notice = Report(_stopService(), "stop");
                ScheduleFollowUp();
                break;

            case CommandModels:
                var modelsToken = _lifetime.Token;
                _ = Task.Run(() => OpenModelsFolderAsync(modelsToken));
                break;

            case CommandDocumentation:
                _openTarget(DocumentationUrl);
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

    private async Task OpenModelsFolderAsync(CancellationToken cancellationToken)
    {
        try
        {
            var path = await _resolveModelsFolderAsync(cancellationToken).ConfigureAwait(false);
            if (!cancellationToken.IsCancellationRequested && !IsShuttingDown)
            {
                _openTarget(path);
            }
        }
        catch (OperationCanceledException)
        {
            // Tray is shutting down.
        }
        catch (Exception)
        {
            // Best-effort shell open; never crash the background task.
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

        var state = _readLogon();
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
        // Any observation already in flight started before this action; reject its stale snapshot
        // and immediately follow up with a fresh observation once it unwinds.
        if (_inFlight)
        {
            _minimumAcceptedGeneration = _generation + 1;
        }

        BeginRefresh(includeResidents: true, coalesceIfBusy: true);
    }

    private void BeginRefresh(bool includeResidents, bool coalesceIfBusy)
    {
        if (IsShuttingDown)
        {
            return;
        }

        if (_inFlight)
        {
            if (coalesceIfBusy)
            {
                _pendingRefresh = true;
                _pendingIncludeResidents |= includeResidents;
            }

            return;
        }

        _inFlight = true;
        var generation = ++_generation;
        _activeGeneration = generation;
        _activeIncludeResidents = includeResidents;
        var token = _lifetime.Token;

        _ = Task.Run(() => ObserveInBackgroundAsync(generation, includeResidents, token));
    }

    private async Task ObserveInBackgroundAsync(long generation, bool includeResidents, CancellationToken token)
    {
        TrayObservation? observation = null;
        try
        {
            observation = await _observeAsync(includeResidents, token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Shutdown or observer deadline.
        }
        catch (Exception)
        {
            // An observation that cannot be made leaves the last one standing rather than
            // taking the tray down.
        }
        finally
        {
            PostCompletion(generation, includeResidents, observation);
        }
    }

    private void OnObservationReady()
    {
        if (IsShuttingDown)
        {
            while (_completions.TryDequeue(out _))
            {
            }

            return;
        }

        while (_completions.TryDequeue(out var completion))
        {
            ProcessCompletionOnUiThread(completion);
        }
    }

    private void ProcessCompletionOnUiThread(ObservationCompletion completion)
    {
        if (IsShuttingDown)
        {
            return;
        }

        var isActive = completion.Generation == _activeGeneration;
        if (isActive)
        {
            _inFlight = false;
            _activeIncludeResidents = false;
        }

        if (completion.Generation <= _lastAppliedGeneration
            || completion.Generation < _minimumAcceptedGeneration
            || (!isActive && completion.Generation < _activeGeneration))
        {
            if (isActive)
            {
                DrainPendingRefresh();
            }

            return;
        }

        _lastAppliedGeneration = completion.Generation;

        if (completion.Observation is { } observation)
        {
            Apply(observation);
        }
        else
        {
            TryRecoverIconIfDue();
        }

        if (_pendingMenu is { } pending
            && completion.Generation >= pending.TargetGeneration
            && completion.IncludedResidents)
        {
            _pendingMenu = null;
            Interlocked.Exchange(ref _pendingMenuTimer, null)?.Dispose();
            PostMenuReady(new MenuReadySignal(
                pending.RequestId,
                pending.X,
                pending.Y,
                FromTimeoutTimer: false,
                ForceUnavailable: completion.Observation is null));
        }

        if (isActive)
        {
            DrainPendingRefresh();
        }
    }

    private void DrainPendingRefresh()
    {
        if (!_pendingRefresh || IsShuttingDown)
        {
            return;
        }

        var includeResidents = _pendingIncludeResidents;
        _pendingRefresh = false;
        _pendingIncludeResidents = false;
        BeginRefresh(includeResidents, coalesceIfBusy: false);
    }

    private void Apply(TrayObservation observation)
    {
        var sameRunningEndpoint = observation.Daemon is DaemonPresence.Ours
            && _view.Condition is TrayCondition.Running
            && Equals(_observedEndpoint, observation.Endpoint);

        ResidencyState effectiveResidency;
        IReadOnlyList<ResidentModelReport> effectiveResidents;

        if (observation.Daemon is not DaemonPresence.Ours)
        {
            effectiveResidency = ResidencyState.NotQueried;
            effectiveResidents = [];
        }
        else if (observation.Residency is ResidencyState.NotQueried)
        {
            if (sameRunningEndpoint)
            {
                // Preserve cached residency across health-only timer ticks so the non-blocking menu
                // keeps showing the last verified residency instead of resetting to an unchecked state.
                effectiveResidency = _residency;
                effectiveResidents = _residents;
            }
            else
            {
                effectiveResidency = ResidencyState.NotQueried;
                effectiveResidents = [];
                _pendingRefresh = true;
                _pendingIncludeResidents = true;
            }
        }
        else
        {
            effectiveResidency = observation.Residency;
            effectiveResidents = observation.Residents;
        }

        var effectiveObservation = observation with
        {
            Residency = effectiveResidency,
            Residents = effectiveResidents,
        };

        var view = TrayStatePolicy.Describe(effectiveObservation);
        var changed = !_hasObservation
            || view.Condition != _view.Condition
            || !string.Equals(view.Summary, _view.Summary, StringComparison.Ordinal);

        _hasObservation = true;
        _observedEndpoint = observation.Endpoint;
        _residency = view.Residency;
        _residents = effectiveResidents;
        _view = view;

        var handle = _iconLookup(view.Condition);
        var tip = ToolTip();

        if (!_icon.Registered)
        {
            _icon.SetPendingState(handle, tip);
            TryRecoverIconIfDue();
        }
        else if (changed && !_icon.Update(handle, tip))
        {
            ScheduleIconRetry();
        }
    }

    private void ScheduleIconRetry()
    {
        _iconRetryAttempts++;
        _nextIconRetryAt = _timeProvider.GetUtcNow() + ComputeIconRetryDelay(_iconRetryAttempts);
    }

    private void TryRecoverIconIfDue()
    {
        if (!_icon.DesiredVisible || _icon.Registered)
        {
            _iconRetryAttempts = 0;
            _nextIconRetryAt = null;
            return;
        }

        var now = _timeProvider.GetUtcNow();
        if (_nextIconRetryAt is { } nextRetry && now < nextRetry)
        {
            return;
        }

        _icon.SetPendingState(_iconLookup(_view.Condition), ToolTip());
        if (_icon.Recover())
        {
            _iconRetryAttempts = 0;
            _nextIconRetryAt = null;
        }
        else
        {
            ScheduleIconRetry();
        }
    }

    private readonly record struct ObservationCompletion(
        long Generation,
        bool IncludedResidents,
        TrayObservation? Observation);

    private sealed record PendingMenuRequest(long RequestId, int X, int Y, long TargetGeneration);

    private readonly record struct MenuReadySignal(
        long RequestId,
        int X,
        int Y,
        bool FromTimeoutTimer,
        bool ForceUnavailable);

    private sealed class OwnedResources(IconSet icons, DaemonObserver observer) : IDisposable
    {
        public void Dispose()
        {
            icons.Dispose();
            observer.Dispose();
        }
    }
}
