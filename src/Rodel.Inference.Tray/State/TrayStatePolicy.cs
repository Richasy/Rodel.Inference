// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Globalization;
using System.Net;

namespace Rodel.Inference.Tray;

/// <summary>What the Service Control Manager says about the daemon's registration.</summary>
internal enum ServicePresence
{
    /// <summary>No service is registered on this machine.</summary>
    NotInstalled,

    /// <summary>Registered and not running.</summary>
    Stopped,

    /// <summary>Registered and on its way up.</summary>
    Starting,

    /// <summary>Registered and running.</summary>
    Running,

    /// <summary>Registered and on its way down.</summary>
    Stopping,
}

/// <summary>What answered — or did not answer — at the endpoint a daemon would be reached on.</summary>
/// <remarks>
/// Four outcomes, not two. "Nothing is listening", "the endpoint requires authentication", and
/// "something is listening but it is not ours" are different facts with different remedies, and
/// collapsing them is how a user ends up staring at a stopped or foreign icon when the real cause
/// is a required API key or a port conflict.
/// </remarks>
internal enum DaemonPresence
{
    /// <summary>Nothing answered (unreachable or timed out).</summary>
    Unreachable,

    /// <summary>A daemon answered and identified itself as ours.</summary>
    Ours,

    /// <summary>An endpoint answered with HTTP 401/403 and requires authentication.</summary>
    AuthRequired,

    /// <summary>Something answered and is not ours.</summary>
    Unrecognized,
}

/// <summary>What querying <c>/ps</c> established about resident models.</summary>
internal enum ResidencyState
{
    /// <summary>Residency has not been queried for the current accessible daemon yet.</summary>
    NotQueried,

    /// <summary>Residency succeeded and reported zero loaded models.</summary>
    Empty,

    /// <summary>Residency succeeded and reported one or more loaded models.</summary>
    Loaded,

    /// <summary>Residency was queried and could not be read.</summary>
    Unavailable,
}

/// <summary>Which icon state is shown.</summary>
/// <remarks>
/// Derived from <see cref="DaemonPresence"/> alone. The icon answers "can this machine serve a
/// request right now", which is a question about the daemon and not about whether a service happens
/// to be registered; the service only decides what the menu can <em>do</em>.
/// </remarks>
internal enum TrayCondition
{
    /// <summary>A daemon of ours is answering.</summary>
    Running,

    /// <summary>Nothing is answering.</summary>
    Stopped,

    /// <summary>An endpoint answered and requires authentication.</summary>
    AuthRequired,

    /// <summary>Something else holds the endpoint.</summary>
    Foreign,
}

/// <summary>Everything observed about this machine, with no interpretation applied.</summary>
/// <param name="Service">What the Service Control Manager reports.</param>
/// <param name="Daemon">What answered at the endpoint.</param>
/// <param name="Endpoint">Where the daemon was looked for, or null when that could not be resolved.</param>
/// <param name="Residency">Whether <c>/ps</c> succeeded with models, succeeded empty, failed, or was not queried.</param>
/// <param name="Residents">What <c>/ps</c> reported, empty unless <paramref name="Residency"/> is <see cref="ResidencyState.Loaded"/>.</param>
/// <param name="InvalidEndpoint">Raw configured endpoint text when <c>RODEL_INFERENCE_ENDPOINT</c> was invalid.</param>
internal sealed record TrayObservation(
    ServicePresence Service,
    DaemonPresence Daemon,
    Uri? Endpoint,
    ResidencyState Residency,
    IReadOnlyList<ResidentModelReport> Residents,
    string? InvalidEndpoint = null)
{
    /// <summary>An observation of a machine where nothing has been found yet.</summary>
    public static TrayObservation Empty { get; } =
        new(ServicePresence.NotInstalled, DaemonPresence.Unreachable, null, ResidencyState.NotQueried, []);
}

/// <summary>A menu item that does something, and what it is allowed to do right now.</summary>
/// <param name="Enabled">Whether invoking it would do anything.</param>
/// <param name="Label">The text shown, which stays short whatever the state.</param>
/// <param name="Reason">Why it is disabled, or null when it is enabled.</param>
/// <remarks>
/// A disabled item always carries a reason and the menu always shows it, on its own line. A greyed
/// row with no explanation is a dead end — the user can see that the tray will not do the thing and
/// has nothing to act on — and this is the same rule <c>rin run</c>'s placement policy follows:
/// the decision is stated, which is what makes it reviewable. Keeping it out of the label is what
/// stops one long sentence setting the width of the whole menu.
/// </remarks>
internal sealed record TrayAction(bool Enabled, string Label, string? Reason);

/// <summary>Everything the tray renders, decided in one place.</summary>
/// <param name="Condition">Which icon state to show.</param>
/// <param name="Summary">The header line, and the icon's tooltip.</param>
/// <param name="Endpoint">The endpoint line under the header, or null when there is nothing to show.</param>
/// <param name="Residency">The residency state to render when running.</param>
/// <param name="Start">The start action.</param>
/// <param name="Stop">The stop action.</param>
/// <param name="ExitLabel">The exit item's text, which states what exiting does not do.</param>
internal sealed record TrayView(
    TrayCondition Condition,
    string Summary,
    string? Endpoint,
    ResidencyState Residency,
    TrayAction Start,
    TrayAction Stop,
    string ExitLabel);

/// <summary>
/// Decides what the tray shows and what it will let the user do, from what was observed.
/// </summary>
/// <remarks>
/// <para>
/// <b>The tray never owns a daemon.</b> It does not start one as a child, does not supervise one,
/// and does not stop one on the way out. That single decision removes a whole axis from this
/// function: there is no "was this daemon started by the tray" input, because the answer is always
/// no. What is left is two observations and a total function over them.
/// </para>
/// <para>
/// The alternative is what ollama does. Its tray spawns <c>ollama serve</c> as a supervised child,
/// restarts it a second after any exit, stops it on Quit, and — when it sees a port conflict —
/// enumerates every other <c>ollama.exe</c> and <c>taskkill /F /T</c>s the ones running a server
/// (<c>app/server/server_windows.go</c> <c>reapServers</c>). Users filed it from both directions:
/// quitting the tray left the server running
/// (<a href="https://github.com/ollama/ollama/issues/3623">#3623</a>,
/// <a href="https://github.com/ollama/ollama/issues/2710">#2710</a>), and killing the server got it
/// resurrected (<a href="https://github.com/ollama/ollama/issues/14761">#14761</a>). Podman Desktop
/// takes the other lane deliberately — quitting the app leaves the engine running — and that is the
/// lane this project is already in: ADR 0008 and ADR 0010 exist to keep <em>one</em> resident copy
/// shared by every application, and a tray that took the daemon with it would undo exactly that.
/// </para>
/// <para>
/// So the only thing the tray can start or stop is the Windows service, whose lifetime belongs to
/// the Service Control Manager. A daemon somebody started in a terminal is shown and left alone.
/// </para>
/// <para>
/// Every input is a value and the result is a value, so the whole of it is asserted as data — no
/// service, no daemon, no icon, no window.
/// </para>
/// </remarks>
internal static class TrayStatePolicy
{
    /// <summary>Exiting the tray never stops anything, in every state there is.</summary>
    /// <remarks>
    /// Stated as a constant so it can be asserted as an invariant rather than checked case by case.
    /// The wording appears on the menu item itself because no comparable tool disambiguates it:
    /// ollama's item is "Quit Ollama" and Jan's is "Quit", and Podman Desktop's ambiguity about the
    /// same question is <a href="https://github.com/containers/podman-desktop/issues/512">#512</a>.
    /// </remarks>
    public const bool ExitStopsTheDaemon = false;

    /// <summary>
    /// Initial view before the first observation completes, avoiding any fabricated claim about
    /// service installation or daemon state.
    /// </summary>
    public static TrayView Pending { get; } = new(
        TrayCondition.Stopped,
        "Checking service status...",
        Endpoint: null,
        ResidencyState.Unavailable,
        Disabled("Start service", "checking service status"),
        Disabled("Stop service", "checking service status"),
        "Exit tray");

    /// <summary>
    /// Honest view rendered when the user opens the menu before any observation has completed and
    /// the menu-refresh budget expires or the initial probe fails.
    /// </summary>
    public static TrayView PendingUnavailable { get; } = new(
        TrayCondition.Stopped,
        "Status unavailable — checking service...",
        Endpoint: null,
        ResidencyState.Unavailable,
        Disabled("Start service", "service status is unavailable while checking"),
        Disabled("Stop service", "service status is unavailable while checking"),
        "Exit tray");

    /// <summary>
    /// Describes the tray for one observation.
    /// </summary>
    /// <param name="observation">What was observed.</param>
    /// <returns>What to render.</returns>
    public static TrayView Describe(TrayObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);

        var endpoint = observation.Endpoint?.ToString();
        var isInvalidEndpoint = !string.IsNullOrWhiteSpace(observation.InvalidEndpoint);
        var isRemote = !isInvalidEndpoint
            && observation.Endpoint is not null
            && !IsLocalEndpoint(observation.Endpoint);

        return new TrayView(
            Condition(observation.Daemon),
            Summarize(observation, endpoint, isRemote, isInvalidEndpoint),
            observation.Daemon is DaemonPresence.Unreachable ? null : endpoint,
            NormalizeResidency(observation),
            DescribeStart(observation, isRemote, isInvalidEndpoint),
            DescribeStop(observation, isRemote, isInvalidEndpoint),
            observation.Daemon is DaemonPresence.Unreachable
                ? "Exit tray"
                : "Exit tray (the daemon keeps running)");
    }

    /// <summary>
    /// Determines whether an observed endpoint targets the local machine's loopback interface,
    /// as opposed to a remote host whose lifetime is unrelated to the local Windows Service SCM.
    /// </summary>
    internal static bool IsLocalEndpoint(Uri? endpoint)
    {
        if (endpoint is null)
        {
            return true;
        }

        var host = endpoint.Host.Trim('[', ']');
        if (IPAddress.TryParse(host, out var address))
        {
            return IPAddress.IsLoopback(address)
                || (address.IsIPv4MappedToIPv6 && IPAddress.IsLoopback(address.MapToIPv4()));
        }

        return string.Equals(host.TrimEnd('.'), "localhost", StringComparison.OrdinalIgnoreCase);
    }

    private static ResidencyState NormalizeResidency(TrayObservation observation)
    {
        if (observation.Daemon is not DaemonPresence.Ours)
        {
            return ResidencyState.NotQueried;
        }

        return observation.Residency is ResidencyState.Loaded && observation.Residents.Count == 0
            ? ResidencyState.Empty
            : observation.Residency;
    }

    private static TrayCondition Condition(DaemonPresence daemon) => daemon switch
    {
        DaemonPresence.Ours => TrayCondition.Running,
        DaemonPresence.AuthRequired => TrayCondition.AuthRequired,
        DaemonPresence.Unrecognized => TrayCondition.Foreign,
        _ => TrayCondition.Stopped,
    };

    private static string Summarize(
        TrayObservation observation,
        string? endpoint,
        bool isRemote,
        bool isInvalidEndpoint)
    {
        if (isInvalidEndpoint)
        {
            return string.Create(
                CultureInfo.InvariantCulture,
                $"Invalid RODEL_INFERENCE_ENDPOINT ({observation.InvalidEndpoint})");
        }

        if (isRemote)
        {
            return observation.Daemon switch
            {
                DaemonPresence.Ours => "Running (remote daemon)",
                DaemonPresence.AuthRequired => endpoint is not null
                    ? string.Create(CultureInfo.InvariantCulture, $"Authentication required at {endpoint}")
                    : "Authentication required",
                DaemonPresence.Unrecognized => endpoint is not null
                    ? string.Create(CultureInfo.InvariantCulture, $"Another process is answering at {endpoint}")
                    : "Another process is answering",
                _ => endpoint is not null
                    ? string.Create(CultureInfo.InvariantCulture, $"Remote daemon unreachable at {endpoint}")
                    : "Remote daemon unreachable",
            };
        }

        return (observation.Service, observation.Daemon) switch
        {
            // A transition is reported as itself. Naming the direction is what stops a user clicking
            // start again while the service is already on its way up.
            (ServicePresence.Starting, _) => "Service is starting",
            (ServicePresence.Stopping, _) => "Service is stopping",

            (_, DaemonPresence.AuthRequired) => endpoint is not null
                ? string.Create(CultureInfo.InvariantCulture, $"Authentication required at {endpoint}")
                : "Authentication required",

            (_, DaemonPresence.Unrecognized) => endpoint is not null
                ? string.Create(CultureInfo.InvariantCulture, $"Another process is answering at {endpoint}")
                : "Another process is answering",

            // The service is registered and running, but nothing has answered yet. Saying "not
            // running" here would be a lie the user cannot act on.
            (ServicePresence.Running, DaemonPresence.Unreachable) => "Service is running, not answering yet",

            // Running, but not as the service — somebody typed `rin serve`. Worth naming, because it
            // is the case where the tray deliberately will not offer to stop it.
            (not ServicePresence.Running, DaemonPresence.Ours) => "Running, started outside the service",

            (ServicePresence.Running, DaemonPresence.Ours) => "Running as a service",
            (ServicePresence.NotInstalled, DaemonPresence.Unreachable) => "Not running, no service installed",
            _ => "Not running",
        };
    }

    private static TrayAction DescribeStart(
        TrayObservation observation,
        bool isRemote,
        bool isInvalidEndpoint)
    {
        const string Label = "Start service";

        if (isInvalidEndpoint)
        {
            return Disabled(
                Label,
                "RODEL_INFERENCE_ENDPOINT is invalid; fix or unset it to manage the local service");
        }

        if (isRemote)
        {
            return Disabled(
                Label,
                "observing a remote endpoint; local service control does not apply");
        }

        if (observation.Service is ServicePresence.NotInstalled)
        {
            return Disabled(
                Label,
                "no service is installed; run `rin service install` from an elevated terminal");
        }

        if (observation.Service is ServicePresence.Starting or ServicePresence.Stopping)
        {
            return Disabled(Label, $"the service is {Transition(observation.Service)}");
        }

        if (observation.Service is ServicePresence.Running)
        {
            return Disabled(Label, "the service is already running");
        }

        // Deliberately not refused because something is answering at the endpoint this tray is
        // looking at. A stopped service has removed its discovery note, so the endpoint above is
        // the default one — and the service may have been installed against a different port
        // entirely, in which case there is no conflict and the refusal would be a confident,
        // wrong explanation. Knowing better would mean reading the registered command line and
        // parsing a port out of it: a rule that exists only to justify this guard. The Service
        // Control Manager already reports a bind failure, and the icon keeps telling the truth.
        return new TrayAction(true, Label, null);
    }

    private static TrayAction DescribeStop(
        TrayObservation observation,
        bool isRemote,
        bool isInvalidEndpoint)
    {
        const string Label = "Stop service";

        if (isInvalidEndpoint)
        {
            return Disabled(
                Label,
                "RODEL_INFERENCE_ENDPOINT is invalid; fix or unset it to manage the local service");
        }

        if (isRemote)
        {
            return Disabled(
                Label,
                "observing a remote endpoint; local service control does not apply");
        }

        if (observation.Service is ServicePresence.NotInstalled)
        {
            return Disabled(
                Label,
                observation.Daemon is DaemonPresence.Ours
                    ? "this daemon was not started by the service; stop it where it was started"
                    : "no service is installed");
        }

        if (observation.Service is ServicePresence.Starting or ServicePresence.Stopping)
        {
            return Disabled(Label, $"the service is {Transition(observation.Service)}");
        }

        if (observation.Service is not ServicePresence.Running)
        {
            return Disabled(
                Label,
                observation.Daemon is DaemonPresence.Ours
                    ? "this daemon was not started by the service; stop it where it was started"
                    : "the service is not running");
        }

        return new TrayAction(true, Label, null);
    }

    private static string Transition(ServicePresence service) =>
        service is ServicePresence.Starting ? "starting" : "stopping";

    private static TrayAction Disabled(string label, string reason) => new(false, label, reason);
}
