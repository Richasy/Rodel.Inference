// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Tray;
using System.Net;
using System.Runtime.Versioning;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// The tray's whole decision surface, asserted as data.
/// </summary>
/// <remarks>
/// Every cell of <see cref="ServicePresence"/> x <see cref="DaemonPresence"/> is covered, because
/// the interesting states are the mixed ones — a service that is running while nothing answers, a
/// daemon that answers while no service is installed — and testing only the two obvious rows is how
/// those get shipped untried. No service, no daemon, no icon and no window are involved.
/// </remarks>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class TrayStatePolicyTests
{
    private static readonly Uri Endpoint = new("http://127.0.0.1:11922/");

    [TestMethod]
    public void Describe_CoversEveryServiceAndDaemonCombination()
    {
        var services = Enum.GetValues<ServicePresence>();
        var daemons = Enum.GetValues<DaemonPresence>();

        foreach (var service in services)
        {
            foreach (var daemon in daemons)
            {
                var view = TrayStatePolicy.Describe(Observe(service, daemon));

                Assert.IsFalse(
                    string.IsNullOrWhiteSpace(view.Summary),
                    $"{service}/{daemon} produced no summary.");

                Assert.IsFalse(
                    string.IsNullOrWhiteSpace(view.Start.Label),
                    $"{service}/{daemon} produced no start label.");

                Assert.IsFalse(
                    string.IsNullOrWhiteSpace(view.Stop.Label),
                    $"{service}/{daemon} produced no stop label.");
            }
        }

        Assert.AreEqual(5, services.Length, "a new service state needs a row in this matrix.");
        Assert.AreEqual(4, daemons.Length, "a new daemon state needs a row in this matrix.");
    }

    [TestMethod]
    public void Describe_DisabledActionAlwaysCarriesItsReasonInTheLabel()
    {
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            foreach (var daemon in Enum.GetValues<DaemonPresence>())
            {
                var view = TrayStatePolicy.Describe(Observe(service, daemon));

                foreach (var action in new[] { view.Start, view.Stop })
                {
                    if (action.Enabled)
                    {
                        Assert.IsNull(action.Reason, $"{service}/{daemon}: an enabled action has no reason.");
                        continue;
                    }

                    Assert.IsNotNull(action.Reason, $"{service}/{daemon}: a disabled action must say why.");
                    Assert.IsFalse(
                        action.Label.Contains(action.Reason, StringComparison.Ordinal),
                        $"{service}/{daemon}: the reason belongs on its own row, not in the label.");
                }
            }
        }
    }

    [TestMethod]
    public void Describe_ExitNeverStopsTheDaemon()
    {
        // The invariant the whole ownership decision rests on: whatever the machine looks like,
        // leaving the tray changes nothing that is running. Asserted over the entire input space
        // rather than case by case, because that is the shape of the promise.
        var everyState = new List<TrayView>();

        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            foreach (var daemon in Enum.GetValues<DaemonPresence>())
            {
                everyState.Add(TrayStatePolicy.Describe(Observe(service, daemon)));
            }
        }

        Assert.IsFalse(
            everyState.Exists(view => view.ExitLabel.Contains("stop", StringComparison.OrdinalIgnoreCase)),
            "exit must never offer to stop anything, in any state.");

        Assert.IsTrue(
            everyState.TrueForAll(view => view.ExitLabel.StartsWith("Exit tray", StringComparison.Ordinal)),
            "exit must be named for what it exits.");

        Assert.IsFalse(
            everyState.Exists(_ => TrayStatePolicy.ExitStopsTheDaemon),
            "the constant the menu text is written against must agree with it.");
    }

    [TestMethod]
    public void Describe_ExitSaysTheDaemonSurvivesWheneverSomethingIsAnswering()
    {
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            var running = TrayStatePolicy.Describe(Observe(service, DaemonPresence.Ours));
            Assert.AreEqual("Exit tray (the daemon keeps running)", running.ExitLabel);

            var authRequired = TrayStatePolicy.Describe(Observe(service, DaemonPresence.AuthRequired));
            Assert.AreEqual("Exit tray (the daemon keeps running)", authRequired.ExitLabel);

            var stopped = TrayStatePolicy.Describe(Observe(service, DaemonPresence.Unreachable));
            Assert.AreEqual("Exit tray", stopped.ExitLabel);
        }
    }

    [TestMethod]
    public void Describe_IconFollowsTheDaemonAndNotTheService()
    {
        // The icon answers "can this machine serve a request right now". A registered service that
        // is not answering is not a running daemon, and a daemon somebody started by hand is.
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            Assert.AreEqual(
                TrayCondition.Running,
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.Ours)).Condition);

            Assert.AreEqual(
                TrayCondition.Stopped,
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.Unreachable)).Condition);

            Assert.AreEqual(
                TrayCondition.AuthRequired,
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.AuthRequired)).Condition);

            Assert.AreEqual(
                TrayCondition.Foreign,
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.Unrecognized)).Condition);
        }
    }

    [TestMethod]
    public void Describe_DistinguishesAuthRequiredFromForeignAndStopped()
    {
        var auth = TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.AuthRequired));
        var foreign = TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.Unrecognized));
        var stopped = TrayStatePolicy.Describe(Observe(ServicePresence.Stopped, DaemonPresence.Unreachable));

        Assert.AreEqual(TrayCondition.AuthRequired, auth.Condition);
        Assert.IsTrue(auth.Summary.Contains("Authentication required", StringComparison.Ordinal));
        Assert.IsFalse(auth.Summary.Contains("Another process", StringComparison.Ordinal));
        Assert.AreEqual(Endpoint.ToString(), auth.Endpoint);
        Assert.IsTrue(auth.Stop.Enabled);

        Assert.AreEqual(TrayCondition.Foreign, foreign.Condition);
        Assert.IsTrue(foreign.Summary.Contains("Another process is answering", StringComparison.Ordinal));

        Assert.AreEqual(TrayCondition.Stopped, stopped.Condition);
        Assert.IsNull(stopped.Endpoint);
    }

    [TestMethod]
    public void Describe_StartIsOfferedForAnyStoppedService()
    {
        // Whatever holds the endpoint this tray is watching. A stopped service has removed its
        // discovery note, so that endpoint is only the default one — and refusing on the strength
        // of it would give a confident, wrong reason to a service installed against another port.
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            foreach (var daemon in Enum.GetValues<DaemonPresence>())
            {
                Assert.AreEqual(
                    service is ServicePresence.Stopped,
                    TrayStatePolicy.Describe(Observe(service, daemon)).Start.Enabled,
                    $"{service}/{daemon}");
            }
        }
    }

    [TestMethod]
    public void Describe_StopIsOfferedOnlyForARunningService()
    {
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            foreach (var daemon in Enum.GetValues<DaemonPresence>())
            {
                Assert.AreEqual(
                    service is ServicePresence.Running,
                    TrayStatePolicy.Describe(Observe(service, daemon)).Stop.Enabled,
                    $"{service}/{daemon}");
            }
        }
    }

    [TestMethod]
    public void Describe_WillNotOfferToStopADaemonTheServiceDidNotStart()
    {
        // The case a `rin serve` in a terminal produces. Stopping it is not the tray's to do, and
        // saying so is the whole difference from ollama's tray, which reaps sibling servers by
        // image name.
        foreach (var service in new[] { ServicePresence.NotInstalled, ServicePresence.Stopped })
        {
            var view = TrayStatePolicy.Describe(Observe(service, DaemonPresence.Ours));

            Assert.IsFalse(view.Stop.Enabled);
            Assert.AreEqual(
                "this daemon was not started by the service; stop it where it was started",
                view.Stop.Reason);
        }
    }

    [TestMethod]
    public void Describe_NamesTheInstallCommandWhenNoServiceIsRegistered()
    {
        var view = TrayStatePolicy.Describe(Observe(ServicePresence.NotInstalled, DaemonPresence.Unreachable));

        Assert.AreEqual("Not running, no service installed", view.Summary);
        Assert.IsTrue(
            view.Start.Reason!.Contains("rin service install", StringComparison.Ordinal),
            "a user who cannot start anything needs the command that changes that.");
    }

    [TestMethod]
    public void Describe_StillNamesTheForeignProcessWithoutRefusingToStart()
    {
        // The summary and the icon report the stranger, because that is observed fact. The start
        // action does not act on it, because the port the service would bind is not known here.
        var view = TrayStatePolicy.Describe(Observe(ServicePresence.Stopped, DaemonPresence.Unrecognized));

        Assert.AreEqual(TrayCondition.Foreign, view.Condition);
        Assert.IsTrue(view.Summary.Contains("Another process is answering", StringComparison.Ordinal));
        Assert.IsTrue(view.Start.Enabled);
    }

    [TestMethod]
    public void Describe_SeparatesARunningServiceFromAnAnsweringDaemon()
    {
        var view = TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.Unreachable));

        Assert.AreEqual("Service is running, not answering yet", view.Summary);
        Assert.AreEqual(TrayCondition.Stopped, view.Condition);
        Assert.IsTrue(view.Stop.Enabled, "a service that is up can still be stopped.");
    }

    [TestMethod]
    public void Describe_ReportsATransitionAsItself()
    {
        foreach (var (service, expected) in new[]
        {
            (ServicePresence.Starting, "Service is starting"),
            (ServicePresence.Stopping, "Service is stopping"),
        })
        {
            var view = TrayStatePolicy.Describe(Observe(service, DaemonPresence.Unreachable));

            Assert.AreEqual(expected, view.Summary);
            Assert.IsFalse(view.Start.Enabled);
            Assert.IsFalse(view.Stop.Enabled);
        }
    }

    [TestMethod]
    public void Describe_ShowsNoEndpointWhenNothingIsAnswering()
    {
        // An endpoint printed under "not running" reads as somewhere to connect to.
        Assert.IsNull(TrayStatePolicy.Describe(Observe(ServicePresence.Stopped, DaemonPresence.Unreachable)).Endpoint);
        Assert.AreEqual(
            Endpoint.ToString(),
            TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.Ours)).Endpoint);
    }

    [TestMethod]
    public void IsLocalEndpoint_DistinguishesLoopbackFromRemoteHosts()
    {
        Assert.IsTrue(TrayStatePolicy.IsLocalEndpoint(null));
        Assert.IsTrue(TrayStatePolicy.IsLocalEndpoint(new Uri("http://127.0.0.1:11922/")));
        Assert.IsTrue(TrayStatePolicy.IsLocalEndpoint(new Uri("http://127.0.1.1:11922/")));
        Assert.IsTrue(TrayStatePolicy.IsLocalEndpoint(new Uri("http://[::1]:11922/")));
        Assert.IsTrue(TrayStatePolicy.IsLocalEndpoint(new Uri("http://localhost:11922/")));

        Assert.IsFalse(TrayStatePolicy.IsLocalEndpoint(new Uri("http://192.168.1.50:11922/")));
        Assert.IsFalse(TrayStatePolicy.IsLocalEndpoint(new Uri("https://gpu-box.lan:11922/")));
        Assert.IsFalse(TrayStatePolicy.IsLocalEndpoint(new Uri("http://[2001:db8::1]:11922/")));
        Assert.IsFalse(TrayStatePolicy.IsLocalEndpoint(new Uri("http://10.0.0.8:11922/")));
    }

    [TestMethod]
    public void Describe_RemoteDaemonEndpoint_DoesNotAssociateWithLocalWindowsServiceScm()
    {
        Uri[] remoteEndpoints =
        [
            new("http://192.168.1.50:11922/"),
            new("https://gpu-box.lan:11922/"),
            new("http://[2001:db8::1]:11922/"),
        ];

        foreach (var remote in remoteEndpoints)
        {
            // Pointing at a remote daemon while a local Windows service happens to be running must NOT
            // label the remote daemon as the local service and must NOT enable "Stop service".
            var running = TrayStatePolicy.Describe(new TrayObservation(
                ServicePresence.Running,
                DaemonPresence.Ours,
                remote,
                ResidencyState.Empty,
                []));

            Assert.AreEqual(TrayCondition.Running, running.Condition);
            Assert.AreEqual("Running (remote daemon)", running.Summary);
            Assert.IsFalse(running.Summary.Contains("as a service", StringComparison.OrdinalIgnoreCase));
            Assert.IsFalse(running.Start.Enabled);
            Assert.IsNotNull(running.Start.Reason);
            Assert.IsFalse(running.Stop.Enabled);
            Assert.IsNotNull(running.Stop.Reason);
            Assert.AreEqual(remote.ToString(), running.Endpoint);

            // Local service transitions or running status must not be attributed to an unreachable remote daemon.
            foreach (var service in Enum.GetValues<ServicePresence>())
            {
                var unreachable = TrayStatePolicy.Describe(new TrayObservation(
                    service,
                    DaemonPresence.Unreachable,
                    remote,
                    ResidencyState.NotQueried,
                    []));

                Assert.AreEqual(TrayCondition.Stopped, unreachable.Condition);
                Assert.IsFalse(unreachable.Summary.Contains("Service is", StringComparison.OrdinalIgnoreCase));
                Assert.IsTrue(unreachable.Summary.Contains("Remote daemon", StringComparison.Ordinal));
                Assert.IsFalse(unreachable.Start.Enabled);
                Assert.IsFalse(unreachable.Stop.Enabled);
            }
        }
    }

    [TestMethod]
    public void PendingViews_ReportHonestCheckingOrUnavailableStatusWithActionsDisabled()
    {
        foreach (var view in new[] { TrayStatePolicy.Pending, TrayStatePolicy.PendingUnavailable })
        {
            Assert.IsFalse(string.IsNullOrWhiteSpace(view.Summary));
            Assert.IsFalse(view.Summary.Contains("Not running", StringComparison.OrdinalIgnoreCase));
            Assert.IsFalse(view.Summary.Contains("no service installed", StringComparison.OrdinalIgnoreCase));
            Assert.IsNull(view.Endpoint);
            Assert.AreEqual(ResidencyState.Unavailable, view.Residency);
            Assert.IsFalse(view.Start.Enabled);
            Assert.IsNotNull(view.Start.Reason);
            Assert.IsFalse(view.Start.Label.Contains(view.Start.Reason, StringComparison.Ordinal));
            Assert.IsFalse(view.Stop.Enabled);
            Assert.IsNotNull(view.Stop.Reason);
            Assert.IsFalse(view.Stop.Label.Contains(view.Stop.Reason, StringComparison.Ordinal));
            Assert.IsTrue(view.ExitLabel.StartsWith("Exit tray", StringComparison.Ordinal));
            Assert.IsFalse(view.ExitLabel.Contains("stop", StringComparison.OrdinalIgnoreCase));
        }

        Assert.AreEqual("Status unavailable — checking service...", TrayStatePolicy.PendingUnavailable.Summary);
    }

    private static TrayObservation Observe(
        ServicePresence service,
        DaemonPresence daemon,
        ResidencyState residency = ResidencyState.NotQueried) =>
        new(service, daemon, Endpoint, residency, []);
}

/// <summary>The menu the tray renders for a state.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class TrayMenuTests
{
    [TestMethod]
    public void BuildMenu_ShowsResidentModelsOnlyWhenADaemonIsAnswering()
    {
        var residents = new[] { Resident("qwen3-0.6b", 1_288_490_188UL) };

        var running = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Loaded, residents),
            residents,
            LogonState.Off,
            notice: null);

        Assert.IsTrue(running.Any(row => row.Text?.Contains("qwen3-0.6b", StringComparison.Ordinal) == true));

        var foreign = TrayApplication.BuildMenu(
            View(ServicePresence.Stopped, DaemonPresence.Unrecognized, ResidencyState.Loaded, residents),
            residents,
            LogonState.Off,
            notice: null);

        Assert.IsFalse(foreign.Any(row => row.Text?.Contains("qwen3-0.6b", StringComparison.Ordinal) == true));
    }

    [TestMethod]
    public void BuildMenu_ShowsNoModelLoadedOnlyWhenResidencySucceededEmpty()
    {
        var empty = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Empty),
            [],
            LogonState.Off,
            notice: null);

        Assert.IsTrue(empty.Any(row => row.Text == "No model loaded"));

        var unavailable = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Unavailable),
            [],
            LogonState.Off,
            notice: null);

        Assert.IsFalse(unavailable.Any(row => row.Text == "No model loaded"));
        Assert.IsTrue(unavailable.Any(row => row.Text == "Loaded models unavailable"));

        var notQueried = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.NotQueried),
            [],
            LogonState.Off,
            notice: null);

        Assert.IsFalse(notQueried.Any(row => row.Text == "No model loaded"));
        Assert.IsTrue(notQueried.Any(row => row.Text == "Checking loaded models..."));
    }

    [TestMethod]
    public void BuildMenu_AuthRequired_ShowsApiKeyGuidanceWithoutResidencySection()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.AuthRequired, ResidencyState.NotQueried),
            [],
            LogonState.Off,
            notice: null);

        Assert.IsTrue(rows.Any(row => row.Text?.Contains("RODEL_INFERENCE_API_KEY", StringComparison.Ordinal) == true));
        Assert.IsFalse(rows.Any(row => row.Text == "No model loaded"));
        Assert.IsFalse(rows.Any(row => row.Text == "Loaded"));
    }

    [TestMethod]
    public void BuildMenu_EveryCommandIsReachableAndSeparatorsCarryNone()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Empty),
            [],
            LogonState.On,
            notice: null);

        foreach (var row in rows.Where(row => row.Text is null))
        {
            Assert.AreEqual(0U, row.Command, "a separator cannot be invoked.");
        }

        var commands = rows.Where(row => row.Command != 0).Select(row => row.Command).ToArray();
        CollectionAssert.AllItemsAreUnique(commands, "two rows sharing a command are indistinguishable on click.");
        Assert.AreEqual(6, commands.Length, "start, stop, models, documentation, logon and exit.");
    }

    [TestMethod]
    public void BuildMenu_ShowsADisabledActionsReasonOnItsOwnRow()
    {
        // The reason must reach the user. Keeping it out of the label keeps the row a normal width;
        // rendering it underneath is what stops the greyed item being a dead end.
        var view = View(ServicePresence.NotInstalled, DaemonPresence.Unreachable, ResidencyState.NotQueried);
        var rows = TrayApplication.BuildMenu(view, [], LogonState.Off, notice: null);

        Assert.IsFalse(view.Start.Enabled);
        Assert.IsTrue(
            rows.Any(row => row.Text?.Contains(view.Start.Reason!, StringComparison.Ordinal) == true),
            "the start action's reason is not rendered anywhere.");

        Assert.IsTrue(
            rows.Any(row => row.Text?.Contains(view.Stop.Reason!, StringComparison.Ordinal) == true),
            "the stop action's reason is not rendered anywhere.");
    }

    [TestMethod]
    public void BuildMenu_ShowsNoReasonRowForAnEnabledAction()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Empty),
            [],
            LogonState.Off,
            notice: null);

        var stop = IndexOf(rows, "Stop service");
        Assert.IsTrue(stop >= 0);
        Assert.IsNull(rows[stop + 1].Text, "an enabled action is followed by the separator, not a reason.");
    }

    [TestMethod]
    public void BuildMenu_ReportsWhenWindowsDisabledTheLogonEntryRatherThanShowingItOn()
    {
        // Windows leaves the Run value in place and records the user's choice separately, so a tray
        // that only read Run would tick a box for something Windows will not launch.
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Empty),
            [],
            LogonState.BlockedByWindows,
            notice: null);

        var index = IndexOf(rows, "Start with Windows");
        Assert.IsTrue(index >= 0);

        Assert.IsFalse(rows[index].Checked, "it is not going to start, so it must not claim it will.");
        Assert.IsFalse(rows[index].Enabled);
        Assert.AreEqual("   turned off in Windows Startup Apps", rows[index + 1].Text);
    }

    [TestMethod]
    public void BuildMenu_ChecksTheLogonEntryWhenItIsOn()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours, ResidencyState.Empty),
            [],
            LogonState.On,
            notice: null);

        var logon = rows.First(row => row.Text == "Start with Windows");

        Assert.IsTrue(logon.Checked);
        Assert.IsTrue(logon.Enabled);
    }

    [TestMethod]
    public void Describe_RendersMemoryDevicesAndKeepAlive()
    {
        var resident = Resident("qwen3-0.6b", 1_288_490_188UL);

        Assert.AreEqual("qwen3-0.6b · 1.2 GB on CUDA0 · keep-alive 0:05:00", TrayApplication.Describe(resident));
    }

    [TestMethod]
    public void Describe_ReportsRequestsInFlightInsteadOfKeepAlive()
    {
        var resident = Resident("qwen3-0.6b", 1_288_490_188UL);
        resident.ActiveRequests = 2;

        Assert.IsTrue(TrayApplication.Describe(resident).EndsWith("2 in flight", StringComparison.Ordinal));
    }

    [TestMethod]
    public void KeepAlive_NamesTheTwoEndsOfTheRange()
    {
        Assert.AreEqual("until evicted", TrayApplication.KeepAlive(-1));
        Assert.AreEqual("none", TrayApplication.KeepAlive(0));
    }

    private static int IndexOf(IReadOnlyList<MenuRow> rows, string text)
    {
        for (var i = 0; i < rows.Count; i++)
        {
            if (string.Equals(rows[i].Text, text, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }

    private static TrayView View(
        ServicePresence service,
        DaemonPresence daemon,
        ResidencyState residency,
        IReadOnlyList<ResidentModelReport>? residents = null) =>
        TrayStatePolicy.Describe(
            new TrayObservation(
                service,
                daemon,
                new Uri("http://127.0.0.1:11922/"),
                residency,
                residents ?? []));

    private static ResidentModelReport Resident(string model, ulong bytes) => new()
    {
        Model = model,
        DeviceMemoryBytes = new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = bytes },
        KeepAliveSeconds = 300,
    };
}

/// <summary>HTTP observation classification and deadline enforcement for <see cref="DaemonObserver"/>.</summary>
[SupportedOSPlatform("windows")]
[TestClass]
public sealed class DaemonObserverTests
{
    [TestMethod]
    public async Task ObserveAsync_ClassifiesAuthRequiredForeignUnreachableAndResidencyStates()
    {
        static HttpResponseMessage JsonResponse(HttpStatusCode status, string json) =>
            new(status) { Content = new StringContent(json, Encoding.UTF8, "application/json") };

        // 1. Healthy + empty /ps -> ResidencyState.Empty
        using (var http = new HttpClient(new ScriptedHandler((req, _) => Task.FromResult(
            req.RequestUri!.AbsolutePath == "/health"
                ? JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}""")
                : JsonResponse(HttpStatusCode.OK, """{"models":[]}""")))))
        using (var observer = CreateObserver(http))
        {
            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.Ours, obs.Daemon);
            Assert.AreEqual(ResidencyState.Empty, obs.Residency);
            Assert.AreEqual(0, obs.Residents.Count);
        }

        // 2. Healthy + /ps failure (500) -> ResidencyState.Unavailable (never Empty)
        using (var http = new HttpClient(new ScriptedHandler((req, _) => Task.FromResult(
            req.RequestUri!.AbsolutePath == "/health"
                ? JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}""")
                : new HttpResponseMessage(HttpStatusCode.InternalServerError)))))
        using (var observer = CreateObserver(http))
        {
            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.Ours, obs.Daemon);
            Assert.AreEqual(ResidencyState.Unavailable, obs.Residency);
        }

        // 3. Healthy + /ps malformed JSON -> ResidencyState.Unavailable
        using (var http = new HttpClient(new ScriptedHandler((req, _) => Task.FromResult(
            req.RequestUri!.AbsolutePath == "/health"
                ? JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}""")
                : JsonResponse(HttpStatusCode.OK, "{not-json")))))
        using (var observer = CreateObserver(http))
        {
            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.Ours, obs.Daemon);
            Assert.AreEqual(ResidencyState.Unavailable, obs.Residency);
        }

        // 4. 401/403 on /health -> AuthRequired (distinct from Unrecognized)
        foreach (var status in new[] { HttpStatusCode.Unauthorized, HttpStatusCode.Forbidden })
        {
            using var http = new HttpClient(new ScriptedHandler((_, _) => Task.FromResult(new HttpResponseMessage(status))));
            using var observer = CreateObserver(http);

            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.AuthRequired, obs.Daemon);
            Assert.AreEqual(ResidencyState.NotQueried, obs.Residency);
        }

        // 5. Foreign listener (wrong service or non-JSON 200) -> Unrecognized
        using (var http = new HttpClient(new ScriptedHandler((_, _) => Task.FromResult(
            JsonResponse(HttpStatusCode.OK, """{"service":"other-service"}""")))))
        using (var observer = CreateObserver(http))
        {
            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.Unrecognized, obs.Daemon);
        }

        // 6. Connection error -> Unreachable
        using (var http = new HttpClient(new ScriptedHandler((_, _) => throw new HttpRequestException("refused"))))
        using (var observer = CreateObserver(http))
        {
            var obs = await observer.ObserveAsync(includeResidents: true);
            Assert.AreEqual(DaemonPresence.Unreachable, obs.Daemon);
        }
    }

    [TestMethod]
    public async Task ObserveAsync_ForwardsBearerApiKeyAndHonorsConfiguredEndpoint()
    {
        var seenAuth = new List<(string Path, string? Auth)>();

        using var http = new HttpClient(new ScriptedHandler((req, _) =>
        {
            seenAuth.Add((req.RequestUri!.ToString(), req.Headers.Authorization?.ToString()));
            var json = req.RequestUri.AbsolutePath == "/health"
                ? """{"service":"rodel-inference"}"""
                : """{"models":[{"model":"hf:org/m:Q4_0","device_memory_bytes":{"CUDA0":1024},"keep_alive_seconds":60}]}""";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json"),
            });
        }));

        using var observer = new DaemonObserver(
            serviceStatus: _ => "Running",
            httpClient: http,
            readRegistration: _ => ValueTask.FromResult<Uri?>(null),
            environment: name => name switch
            {
                "RODEL_INFERENCE_ENDPOINT" => "http://[::]:12345",
                "RODEL_INFERENCE_API_KEY" => "secret-token",
                _ => null,
            },
            timeProvider: TimeProvider.System,
            overallTimeout: DaemonObserver.DefaultOverallTimeout,
            bodyReadTimeout: DaemonObserver.DefaultBodyReadTimeout);

        var obs = await observer.ObserveAsync(includeResidents: true);

        Assert.AreEqual(DaemonPresence.Ours, obs.Daemon);
        Assert.AreEqual(ResidencyState.Loaded, obs.Residency);
        Assert.AreEqual(1, obs.Residents.Count);
        Assert.AreEqual("http://[::1]:12345/", obs.Endpoint?.ToString());
        Assert.AreEqual(2, seenAuth.Count);
        Assert.AreEqual("Bearer secret-token", seenAuth[0].Auth);
        Assert.AreEqual("Bearer secret-token", seenAuth[1].Auth);
    }

    [TestMethod]
    public async Task ObserveAsync_EnforcesSingleOverallDeadlineAcrossHealthAndResidency()
    {
        var time = new TrayTestTimeProvider();
        var psStarted = new SemaphoreSlim(0);

        using var http = new HttpClient(new ScriptedHandler(async (req, token) =>
        {
            if (req.RequestUri!.AbsolutePath == "/health")
            {
                // Consume 1.5s of the 2s overall budget during /health.
                time.Advance(TimeSpan.FromMilliseconds(1500));
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("""{"service":"rodel-inference"}""", Encoding.UTF8, "application/json"),
                };
            }

            psStarted.Release();
            var tcs = new TaskCompletionSource<HttpResponseMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration = token.Register(() => tcs.TrySetCanceled(token));
            return await tcs.Task.ConfigureAwait(false);
        }));

        using var observer = new DaemonObserver(
            serviceStatus: _ => "Running",
            httpClient: http,
            readRegistration: _ => ValueTask.FromResult<Uri?>(null),
            environment: _ => null,
            timeProvider: time,
            overallTimeout: TimeSpan.FromSeconds(2),
            bodyReadTimeout: TimeSpan.FromSeconds(10));

        var observeTask = observer.ObserveAsync(includeResidents: true);
        Assert.IsTrue(await psStarted.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsFalse(observeTask.IsCompleted);

        // Advancing by only 500ms hits the 2s overall deadline (1500ms + 500ms), aborting /ps.
        time.Advance(TimeSpan.FromMilliseconds(500));
        var observation = await observeTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.AreEqual(DaemonPresence.Ours, observation.Daemon);
        Assert.AreEqual(ResidencyState.Unavailable, observation.Residency);
    }

    [TestMethod]
    public async Task ObserveAsync_EnforcesBodyReadDeadlineWhenResidencyBodyStalls()
    {
        var time = new TrayTestTimeProvider();
        var bodyReadStarted = new SemaphoreSlim(0);

        using var http = new HttpClient(new ScriptedHandler((req, _) =>
        {
            if (req.RequestUri!.AbsolutePath == "/health")
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("""{"service":"rodel-inference"}""", Encoding.UTF8, "application/json"),
                });
            }

            // Headers arrive immediately, then the response body stream stalls indefinitely.
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StreamContent(new StallingStream(bodyReadStarted)),
            });
        }));

        using var observer = new DaemonObserver(
            serviceStatus: _ => "Running",
            httpClient: http,
            readRegistration: _ => ValueTask.FromResult<Uri?>(null),
            environment: _ => null,
            timeProvider: time,
            overallTimeout: TimeSpan.FromSeconds(10),
            bodyReadTimeout: TimeSpan.FromSeconds(1));

        var observeTask = observer.ObserveAsync(includeResidents: true);
        Assert.IsTrue(await bodyReadStarted.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsFalse(observeTask.IsCompleted);

        // Advancing 1s fires the body-read deadline well before the 10s overall deadline.
        time.Advance(TimeSpan.FromSeconds(1));
        var observation = await observeTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.AreEqual(DaemonPresence.Ours, observation.Daemon);
        Assert.AreEqual(ResidencyState.Unavailable, observation.Residency);
    }

    [TestMethod]
    public async Task ObserveAsync_InvalidExplicitEndpoint_MakesZeroHttpCallsSendsZeroAuthHeadersAndNeverFallsBack()
    {
        var httpCalls = 0;
        var registrationCalls = 0;
        var seenAuthHeaders = new List<string?>();

        using var http = new HttpClient(new ScriptedHandler((req, _) =>
        {
            httpCalls++;
            seenAuthHeaders.Add(req.Headers.Authorization?.ToString());
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK));
        }));

        using var observer = new DaemonObserver(
            serviceStatus: _ => "Running",
            httpClient: http,
            readRegistration: _ =>
            {
                registrationCalls++;
                return ValueTask.FromResult<Uri?>(new Uri("http://127.0.0.1:19999/"));
            },
            environment: name => name switch
            {
                "RODEL_INFERENCE_ENDPOINT" => "https://localhost:99999",
                "RODEL_INFERENCE_API_KEY" => "never-leak-this-token",
                _ => null,
            },
            timeProvider: TimeProvider.System,
            overallTimeout: DaemonObserver.DefaultOverallTimeout,
            bodyReadTimeout: DaemonObserver.DefaultBodyReadTimeout);

        var obs = await observer.ObserveAsync(includeResidents: true);

        Assert.AreEqual(0, httpCalls, "invalid explicit endpoint must make zero HTTP requests.");
        Assert.AreEqual(0, seenAuthHeaders.Count, "invalid explicit endpoint must transmit zero credentials.");
        Assert.AreEqual(0, registrationCalls, "invalid explicit endpoint must never fall back to daemon.json.");
        Assert.AreEqual(DaemonPresence.Unreachable, obs.Daemon);
        Assert.IsNull(obs.Endpoint);
        Assert.AreEqual("https://localhost:99999", obs.InvalidEndpoint);
        Assert.AreEqual(ResidencyState.NotQueried, obs.Residency);

        var view = TrayStatePolicy.Describe(obs);
        Assert.AreEqual(TrayCondition.Stopped, view.Condition);
        Assert.IsNull(view.Endpoint);
        Assert.IsTrue(view.Summary.Contains("RODEL_INFERENCE_ENDPOINT", StringComparison.Ordinal));
        Assert.IsFalse(view.Start.Enabled);
        Assert.IsFalse(view.Stop.Enabled);
    }

    [TestMethod]
    [DataRow("{}")]
    [DataRow("""{"models":null}""")]
    [DataRow("""{"models":[null]}""")]
    [DataRow("""{"models":[{}]}""")]
    [DataRow("""{"models":[{"model":"hf:org/m:Q4_0","device_memory_bytes":null}]}""")]
    [DataRow("""{"models":[{"model":"\uD800"}]}""")]
    [DataRow("""{"models":[{"model":"hf:org/m:Q4_0","device_memory_bytes":{"\uD800":1024}}]}""")]
    public async Task ObserveAsync_RejectsInvalidPsPayloadsAsUnavailableNeverEmptyOrLoaded(string invalidPsJson)
    {
        using var http = new HttpClient(new ScriptedHandler((req, _) => Task.FromResult(
            req.RequestUri!.AbsolutePath == "/health"
                ? new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("""{"service":"rodel-inference"}""", Encoding.UTF8, "application/json"),
                }
                : new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(invalidPsJson, Encoding.UTF8, "application/json"),
                })));

        using var observer = CreateObserver(http);
        var obs = await observer.ObserveAsync(includeResidents: true);

        Assert.AreEqual(DaemonPresence.Ours, obs.Daemon);
        Assert.AreEqual(ResidencyState.Unavailable, obs.Residency, $"Payload '{invalidPsJson}' must map to Unavailable.");
        Assert.AreEqual(0, obs.Residents.Count);
    }

    [TestMethod]
    public async Task ObserveAsync_PropagatesCallerCancellation()
    {
        var healthStarted = new SemaphoreSlim(0);
        using var cts = new CancellationTokenSource();

        using var http = new HttpClient(new ScriptedHandler(async (_, token) =>
        {
            healthStarted.Release();
            var tcs = new TaskCompletionSource<HttpResponseMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration = token.Register(() => tcs.TrySetCanceled(token));
            return await tcs.Task.ConfigureAwait(false);
        }));

        using var observer = CreateObserver(http);
        var observeTask = observer.ObserveAsync(includeResidents: false, cts.Token);

        Assert.IsTrue(await healthStarted.WaitAsync(TimeSpan.FromSeconds(5)));
        cts.Cancel();

        _ = await Assert.ThrowsExactlyAsync<TaskCanceledException>(() => observeTask);
    }

    private static DaemonObserver CreateObserver(HttpClient http) => new(
        serviceStatus: _ => "Running",
        httpClient: http,
        readRegistration: _ => ValueTask.FromResult<Uri?>(null),
        environment: _ => null,
        timeProvider: TimeProvider.System,
        overallTimeout: DaemonObserver.DefaultOverallTimeout,
        bodyReadTimeout: DaemonObserver.DefaultBodyReadTimeout);

    private sealed class ScriptedHandler(
        Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> handler) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            handler(request, cancellationToken);
    }

    private sealed class StallingStream(SemaphoreSlim readStarted) : Stream
    {
        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            readStarted.Release();
            var tcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration = cancellationToken.Register(() => tcs.TrySetCanceled(cancellationToken));
            return await tcs.Task.ConfigureAwait(false);
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
