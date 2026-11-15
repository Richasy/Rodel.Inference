// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Tray;
using System.Runtime.Versioning;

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
        Assert.AreEqual(3, daemons.Length, "a new daemon state needs a row in this matrix.");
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
    public void Describe_ExitSaysTheDaemonSurvivesWheneverOneIsRunning()
    {
        foreach (var service in Enum.GetValues<ServicePresence>())
        {
            var running = TrayStatePolicy.Describe(Observe(service, DaemonPresence.Ours));
            Assert.AreEqual("Exit tray (the daemon keeps running)", running.ExitLabel);

            var stopped = TrayStatePolicy.Describe(Observe(service, DaemonPresence.None));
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
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.None)).Condition);

            Assert.AreEqual(
                TrayCondition.Foreign,
                TrayStatePolicy.Describe(Observe(service, DaemonPresence.Unrecognized)).Condition);
        }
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
        var view = TrayStatePolicy.Describe(Observe(ServicePresence.NotInstalled, DaemonPresence.None));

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
        var view = TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.None));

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
            var view = TrayStatePolicy.Describe(Observe(service, DaemonPresence.None));

            Assert.AreEqual(expected, view.Summary);
            Assert.IsFalse(view.Start.Enabled);
            Assert.IsFalse(view.Stop.Enabled);
        }
    }

    [TestMethod]
    public void Describe_ShowsNoEndpointWhenNothingIsAnswering()
    {
        // An endpoint printed under "not running" reads as somewhere to connect to.
        Assert.IsNull(TrayStatePolicy.Describe(Observe(ServicePresence.Stopped, DaemonPresence.None)).Endpoint);
        Assert.AreEqual(
            Endpoint.ToString(),
            TrayStatePolicy.Describe(Observe(ServicePresence.Running, DaemonPresence.Ours)).Endpoint);
    }

    private static TrayObservation Observe(ServicePresence service, DaemonPresence daemon) =>
        new(service, daemon, Endpoint, []);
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
            View(ServicePresence.Running, DaemonPresence.Ours),
            residents,
            LogonState.Off,
            notice: null);

        Assert.IsTrue(running.Any(row => row.Text?.Contains("qwen3-0.6b", StringComparison.Ordinal) == true));

        var foreign = TrayApplication.BuildMenu(
            View(ServicePresence.Stopped, DaemonPresence.Unrecognized),
            residents,
            LogonState.Off,
            notice: null);

        Assert.IsFalse(foreign.Any(row => row.Text?.Contains("qwen3-0.6b", StringComparison.Ordinal) == true));
    }

    [TestMethod]
    public void BuildMenu_SaysNothingIsLoadedRatherThanShowingAnEmptySection()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours),
            [],
            LogonState.Off,
            notice: null);

        Assert.IsTrue(rows.Any(row => row.Text == "No model loaded"));
    }

    [TestMethod]
    public void BuildMenu_EveryCommandIsReachableAndSeparatorsCarryNone()
    {
        var rows = TrayApplication.BuildMenu(
            View(ServicePresence.Running, DaemonPresence.Ours),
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
        var view = View(ServicePresence.NotInstalled, DaemonPresence.None);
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
            View(ServicePresence.Running, DaemonPresence.Ours),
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
            View(ServicePresence.Running, DaemonPresence.Ours),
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
            View(ServicePresence.Running, DaemonPresence.Ours),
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

    private static TrayView View(ServicePresence service, DaemonPresence daemon) =>
        TrayStatePolicy.Describe(
            new TrayObservation(service, daemon, new Uri("http://127.0.0.1:11922/"), []));

    private static ResidentModelReport Resident(string model, ulong bytes) => new()
    {
        Model = model,
        DeviceMemoryBytes = new Dictionary<string, ulong>(StringComparer.Ordinal) { ["CUDA0"] = bytes },
        KeepAliveSeconds = 300,
    };
}
