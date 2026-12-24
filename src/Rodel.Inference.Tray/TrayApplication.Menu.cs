// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Globalization;

namespace Rodel.Inference.Tray;

internal sealed partial class TrayApplication
{
    /// <summary>
    /// Resolves the models folder from environment variables, persisted <c>config.json</c>, or default.
    /// </summary>
    /// <param name="configurationPath">Optional configuration file path; defaults to <see cref="StorePaths.DefaultConfigurationPath"/>.</param>
    /// <param name="environment">Optional environment lookup; defaults to the process environment.</param>
    /// <param name="cancellationToken">Cancels the configuration read.</param>
    /// <returns>The configured models folder path.</returns>
    internal static async ValueTask<string> ResolveModelsFolderAsync(
        string? configurationPath,
        Func<string, string?>? environment,
        CancellationToken cancellationToken)
    {
        var configuration = await StorePaths
            .LoadConfigurationAsync(configurationPath, cancellationToken)
            .ConfigureAwait(false);

        return StorePaths
            .Resolve(configuration: configuration, environment: environment)
            .Models
            .Path;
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

        if (view.Condition is TrayCondition.AuthRequired)
        {
            rows.Add(MenuRow.Caption("   set RODEL_INFERENCE_API_KEY to inspect loaded models"));
        }

        if (notice is not null)
        {
            rows.Add(MenuRow.Caption($"   {notice}"));
        }

        rows.Add(MenuRow.Separator);

        if (view.Condition is TrayCondition.Running)
        {
            switch (view.Residency)
            {
                case ResidencyState.Loaded when residents.Count > 0:
                    rows.Add(MenuRow.Caption("Loaded"));
                    foreach (var resident in residents)
                    {
                        rows.Add(MenuRow.Caption($"   {Describe(resident)}"));
                    }

                    break;

                case ResidencyState.Empty:
                    rows.Add(MenuRow.Caption("No model loaded"));
                    break;

                case ResidencyState.Unavailable:
                    rows.Add(MenuRow.Caption("Loaded models unavailable"));
                    break;

                default:
                    rows.Add(MenuRow.Caption("Checking loaded models..."));
                    break;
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

    private static void AddReason(List<MenuRow> rows, TrayAction action)
    {
        if (action.Reason is { } reason)
        {
            rows.Add(MenuRow.Caption($"   {reason}"));
        }
    }

    private static string Bytes(ulong value) => value switch
    {
        >= 1024UL * 1024 * 1024 => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0 / 1024 / 1024:F1} GB"),
        >= 1024UL * 1024 => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0 / 1024:F0} MB"),
        _ => string.Create(CultureInfo.InvariantCulture, $"{value / 1024.0:F0} KB"),
    };
}
