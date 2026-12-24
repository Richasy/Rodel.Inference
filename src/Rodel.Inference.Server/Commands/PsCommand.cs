// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Spectre.Console;
using System.Globalization;
using System.Net;

namespace Rodel.Inference.Server;

/// <summary>Shows what the running daemon currently holds in memory.</summary>
internal static class PsCommand
{
    internal static readonly TimeSpan RequestTimeout = TimeSpan.FromSeconds(10);

    public static Task<int> ExecuteAsync(
        string? host,
        int? explicitPort,
        string? apiKey,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        return ExecuteCoreAsync(
            host,
            explicitPort,
            apiKey,
            Environment.GetEnvironmentVariable,
            token => DaemonRegistration.ReadAsync(cancellationToken: token),
            httpClient: null,
            reporter,
            TimeProvider.System,
            RequestTimeout,
            cancellationToken);
    }

    internal static async ValueTask<(Uri? Endpoint, string? Error)> ResolveEndpointAsync(
        string? host,
        int? explicitPort,
        Func<string, string?> environment,
        Func<CancellationToken, ValueTask<Uri?>> readRegistration,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(environment);
        ArgumentNullException.ThrowIfNull(readRegistration);

        if (string.IsNullOrWhiteSpace(host) && explicitPort is null)
        {
            var configured = environment(InferenceEngineOptions.EndpointVariable);
            if (!string.IsNullOrWhiteSpace(configured))
            {
                return DaemonEndpoint.TryParse(configured, out var parsed)
                    ? (parsed, null)
                    : (null, $"{InferenceEngineOptions.EndpointVariable} is set to '{configured.Trim()}', "
                        + "which is not a valid endpoint.");
            }

            var registered = await readRegistration(cancellationToken).ConfigureAwait(false);
            if (registered is not null)
            {
                return (DaemonEndpoint.Normalize(registered), null);
            }

            return (DaemonEndpoint.Normalize(DaemonEndpoint.Default), null);
        }

        var port = explicitPort ?? DaemonEndpoint.DefaultPort;
        if (port is < 1 or > 65535)
        {
            return (null, $"port {port} is out of range. Choose a TCP port between 1 and 65535.");
        }

        if (string.IsNullOrWhiteSpace(host))
        {
            return (DaemonEndpoint.Normalize(DaemonEndpoint.ToConnectable(IPAddress.Loopback, port)), null);
        }

        var candidate = host.Trim();
        if (candidate.StartsWith('[') && candidate.EndsWith(']'))
        {
            candidate = candidate[1..^1];
        }

        if (candidate.Length == 0
            || candidate.Contains('[', StringComparison.Ordinal)
            || candidate.Contains(']', StringComparison.Ordinal))
        {
            return (null, $"'{host}' is not a valid host or IP address.");
        }

        if (IPAddress.TryParse(candidate, out var ip))
        {
            return (DaemonEndpoint.Normalize(DaemonEndpoint.ToConnectable(ip, port)), null);
        }

        if (candidate.Contains("://", StringComparison.Ordinal)
            || candidate.Contains('/', StringComparison.Ordinal)
            || candidate.Contains(':', StringComparison.Ordinal))
        {
            return (null, $"'{host}' is not a valid host or IP address.");
        }

        var built = string.Create(CultureInfo.InvariantCulture, $"http://{candidate}:{port}");
        if (!Uri.TryCreate(built, UriKind.Absolute, out var uri) || uri.Host.Length == 0)
        {
            return (null, $"'{host}' is not a valid host or IP address.");
        }

        return (DaemonEndpoint.Normalize(uri), null);
    }

    internal static Task<int> ExecuteCoreAsync(
        string? host,
        int? explicitPort,
        string? apiKey,
        Func<string, string?> environment,
        Func<CancellationToken, ValueTask<Uri?>> readRegistration,
        HttpClient? httpClient,
        ConsoleReporter reporter,
        CancellationToken cancellationToken) =>
        ExecuteCoreAsync(
            host,
            explicitPort,
            apiKey,
            environment,
            readRegistration,
            httpClient,
            reporter,
            TimeProvider.System,
            RequestTimeout,
            cancellationToken);

    internal static async Task<int> ExecuteCoreAsync(
        string? host,
        int? explicitPort,
        string? apiKey,
        Func<string, string?> environment,
        Func<CancellationToken, ValueTask<Uri?>> readRegistration,
        HttpClient? httpClient,
        ConsoleReporter reporter,
        TimeProvider timeProvider,
        TimeSpan requestTimeout,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(reporter);
        ArgumentNullException.ThrowIfNull(timeProvider);

        var (endpoint, endpointError) = await ResolveEndpointAsync(
            host,
            explicitPort,
            environment,
            readRegistration,
            cancellationToken).ConfigureAwait(false);

        if (endpointError is not null || endpoint is null)
        {
            reporter.Failure(endpointError ?? "could not resolve daemon endpoint.");
            return 2;
        }

        var effectiveApiKey = apiKey is { Length: > 0 }
            ? apiKey
            : CommandContext.Trimmed(environment(InferenceEngineOptions.ApiKeyVariable));

        using var owned = httpClient is null ? LoopbackHttp.For(endpoint, Timeout.InfiniteTimeSpan) : null;
        var client = httpClient ?? owned!;

        var health = await DaemonHealthProbe
            .ProbeAsync(client, endpoint, effectiveApiKey, requestTimeout, cancellationToken)
            .ConfigureAwait(false);

        if (health.Status is DaemonHealthStatus.Unreachable)
        {
            reporter.Failure($"no daemon is listening on {endpoint}.");
            reporter.Rich("start one with  [blue]rin serve[/]");
            return 1;
        }

        if (health.Status is DaemonHealthStatus.AuthRequired)
        {
            reporter.Failure($"the daemon at {endpoint} rejected authentication.");
            reporter.Detail($"pass --api-key <token> or set {InferenceEngineOptions.ApiKeyVariable}");
            return 1;
        }

        if (health.Status is DaemonHealthStatus.Unrecognized)
        {
            reporter.Failure($"the service at {endpoint} is not a Rodel.Inference daemon.");
            if (health.Detail is { Length: > 0 } detail)
            {
                reporter.Detail(detail);
            }

            return 1;
        }

        var residency = await DaemonResidencyReader
            .ReadAsync(
                client,
                endpoint,
                effectiveApiKey,
                overallTimeout: requestTimeout,
                bodyReadTimeout: null,
                timeProvider,
                cancellationToken)
            .ConfigureAwait(false);

        if (residency.Status is DaemonResidencyStatus.AuthRequired)
        {
            reporter.Failure($"the daemon at {endpoint} rejected authentication.");
            reporter.Detail($"pass --api-key <token> or set {InferenceEngineOptions.ApiKeyVariable}");
            return 1;
        }

        if (residency.Status is DaemonResidencyStatus.Unavailable)
        {
            reporter.Failure(residency.StatusCode is { } statusCode && (int)statusCode >= 400
                ? $"the daemon answered {(int)statusCode}."
                : $"could not read daemon residency from {endpoint}: {residency.Detail}");
            return 1;
        }

        reporter.Blank();
        if (residency.Status is DaemonResidencyStatus.Empty)
        {
            reporter.Section("Loaded", "nothing");
            reporter.Blank();
            return 0;
        }

        var held = residency.Models.Sum(m => (long)m.DeviceMemoryBytes.Values.Aggregate(0UL, (s, b) => s + b));
        reporter.Section("Loaded", $"{residency.Models.Count} model(s) {reporter.Glyphs.Separator} "
            + $"{ConsoleReporter.Format(held)} on device");

        var rows = new List<ConsoleRow>();
        foreach (var model in residency.Models)
        {
            var device = model.DeviceMemoryBytes.Values.Aggregate(0UL, (sum, bytes) => sum + bytes);

            // A model that is answering right now is the one thing a reader is scanning for, so it
            // is the only row that carries a colour of its own.
            var state = model.ActiveRequests > 0
                ? $"[green]{model.ActiveRequests} request(s) in flight[/]"
                : $"[grey]idle since {model.LastUsed.ToLocalTime():HH:mm:ss}[/]";

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(model.Model)),
                ConsoleCell.Right(ConsoleReporter.Format((long)device)),
                ConsoleCell.Left(state)));

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left($"[grey]ctx {model.ContextLength?.ToString(CultureInfo.InvariantCulture) ?? "backend default"}"
                    + $" {reporter.Glyphs.Separator} keep-alive {Describe(model.KeepAliveSeconds)}[/]"),
                ConsoleCell.Right(string.Empty),
                ConsoleCell.Left(string.Empty)));
        }

        reporter.Columns(rows);
        reporter.Blank();
        return 0;
    }

    private static string Describe(double seconds) => seconds switch
    {
        < 0 => "until evicted",
        0 => "none",
        _ => TimeSpan.FromSeconds(seconds).ToString("g", CultureInfo.InvariantCulture),
    };
}
