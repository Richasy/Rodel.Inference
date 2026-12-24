// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.ComponentModel;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// Finds out what is actually happening on this machine.
/// </summary>
/// <remarks>
/// <para>
/// The daemon is looked for exactly the way the SDK and CLI look for it — <c>RODEL_INFERENCE_ENDPOINT</c>,
/// then the note it leaves in <c>%ProgramData%</c>, then the well-known endpoint — and it is recognised
/// through <see cref="DaemonHealthProbe"/> so authentication required, foreign listeners, and
/// unreachable endpoints are never collapsed into one bucket.
/// </para>
/// <para>
/// Every observation runs under a single overall deadline covering registration lookup, <c>/health</c>,
/// and <c>/ps</c>, plus a dedicated body-read deadline so a server that sends headers and stalls mid-body
/// can never pin the observer.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed class DaemonObserver : IDisposable
{
    private const string EndpointVariable = "RODEL_INFERENCE_ENDPOINT";
    private const string ApiKeyVariable = "RODEL_INFERENCE_API_KEY";

    internal static readonly TimeSpan DefaultOverallTimeout = TimeSpan.FromSeconds(2);
    internal static readonly TimeSpan DefaultBodyReadTimeout = TimeSpan.FromSeconds(1);

    private readonly HttpClient _client;
    private readonly bool _ownsClient;
    private readonly Func<string, string?> _serviceStatus;
    private readonly Func<CancellationToken, ValueTask<Uri?>> _readRegistration;
    private readonly Func<string, string?> _environment;
    private readonly TimeProvider _timeProvider;
    private readonly TimeSpan _overallTimeout;
    private readonly TimeSpan _bodyReadTimeout;
    private bool _disposed;

    /// <summary>Creates a production observer using system service, discovery, loopback HTTP, and clock defaults.</summary>
    public DaemonObserver()
        : this(
            ServiceStatus,
            httpClient: null,
            token => DaemonRegistration.ReadAsync(cancellationToken: token),
            Environment.GetEnvironmentVariable,
            TimeProvider.System,
            DefaultOverallTimeout,
            DefaultBodyReadTimeout)
    {
    }

    /// <summary>Creates an observer with explicit collaborators for deterministic testing.</summary>
    /// <param name="serviceStatus">Reports a service's status text, or null when not registered.</param>
    /// <param name="httpClient">Optional HTTP client; when null, a proxy-disabled loopback client is created and owned.</param>
    /// <param name="readRegistration">Daemon registration reader.</param>
    /// <param name="environment">Environment lookup.</param>
    /// <param name="timeProvider">Clock and timer source.</param>
    /// <param name="overallTimeout">Single overall deadline covering one observation.</param>
    /// <param name="bodyReadTimeout">Dedicated body-read deadline after response headers arrive.</param>
    internal DaemonObserver(
        Func<string, string?> serviceStatus,
        HttpClient? httpClient,
        Func<CancellationToken, ValueTask<Uri?>> readRegistration,
        Func<string, string?> environment,
        TimeProvider timeProvider,
        TimeSpan overallTimeout,
        TimeSpan bodyReadTimeout)
    {
        ArgumentNullException.ThrowIfNull(serviceStatus);
        ArgumentNullException.ThrowIfNull(readRegistration);
        ArgumentNullException.ThrowIfNull(environment);
        ArgumentNullException.ThrowIfNull(timeProvider);

        if (overallTimeout <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(overallTimeout), "Overall timeout must be positive.");
        }

        if (bodyReadTimeout <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(bodyReadTimeout), "Body-read timeout must be positive.");
        }

        _ownsClient = httpClient is null;
        _client = httpClient ?? LoopbackHttp.Create(Timeout.InfiniteTimeSpan);
        _serviceStatus = serviceStatus;
        _readRegistration = readRegistration;
        _environment = environment;
        _timeProvider = timeProvider;
        _overallTimeout = overallTimeout;
        _bodyReadTimeout = bodyReadTimeout;
    }

    /// <summary>
    /// Maps the Service Control Manager's status text onto what the tray needs to know.
    /// </summary>
    /// <param name="status">The status text, or null when nothing is registered.</param>
    /// <returns>The presence.</returns>
    /// <remarks>
    /// Paused counts as stopped: it is not serving, and the remedy is the same. Continuing counts
    /// as starting for the same reason.
    /// </remarks>
    public static ServicePresence Interpret(string? status) => status switch
    {
        null => ServicePresence.NotInstalled,
        "Running" => ServicePresence.Running,
        "StartPending" or "ContinuePending" => ServicePresence.Starting,
        "StopPending" or "PausePending" => ServicePresence.Stopping,
        _ => ServicePresence.Stopped,
    };

    /// <summary>
    /// Observes the machine.
    /// </summary>
    /// <param name="includeResidents">Whether to also ask what is loaded.</param>
    /// <param name="cancellationToken">Cancels the observation.</param>
    /// <returns>What was found.</returns>
    public async Task<TrayObservation> ObserveAsync(
        bool includeResidents,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        var deadlineAt = _timeProvider.GetUtcNow() + _overallTimeout;
        using var overallTimer = new CancellationTokenSource(_overallTimeout, _timeProvider);
        using var overallCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, overallTimer.Token);
        var overallToken = overallCts.Token;

        var service = Interpret(_serviceStatus(DaemonEndpoint.WindowsServiceName));
        var (endpoint, invalidEndpoint) = await ResolveEndpointAsync(overallToken, cancellationToken).ConfigureAwait(false);
        if (invalidEndpoint is not null || endpoint is null)
        {
            // Never fall back to daemon.json or the default port and never transmit credentials
            // when RODEL_INFERENCE_ENDPOINT is explicitly set to an invalid URI.
            return new TrayObservation(
                service,
                DaemonPresence.Unreachable,
                Endpoint: null,
                ResidencyState.NotQueried,
                [],
                InvalidEndpoint: invalidEndpoint);
        }

        var apiKey = Trimmed(_environment(ApiKeyVariable));

        DaemonPresence daemon;
        try
        {
            var health = await DaemonHealthProbe
                .ProbeAsync(_client, endpoint, apiKey, timeout: null, cancellationToken: overallToken)
                .ConfigureAwait(false);

            daemon = MapHealth(health.Status);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            daemon = DaemonPresence.Unreachable;
        }

        if (daemon is not DaemonPresence.Ours || !includeResidents)
        {
            return new TrayObservation(service, daemon, endpoint, ResidencyState.NotQueried, []);
        }

        cancellationToken.ThrowIfCancellationRequested();

        var remaining = deadlineAt - _timeProvider.GetUtcNow();
        if (remaining <= TimeSpan.Zero)
        {
            return new TrayObservation(service, daemon, endpoint, ResidencyState.Unavailable, []);
        }

        var residencyObservation = await DaemonResidencyReader
            .ReadAsync(
                _client,
                endpoint,
                apiKey,
                overallTimeout: remaining,
                bodyReadTimeout: _bodyReadTimeout,
                _timeProvider,
                cancellationToken)
            .ConfigureAwait(false);

        var (residency, residents) = residencyObservation.Status switch
        {
            DaemonResidencyStatus.Loaded => (ResidencyState.Loaded, residencyObservation.Models),
            DaemonResidencyStatus.Empty => (ResidencyState.Empty, Array.Empty<ResidentModelReport>()),
            _ => (ResidencyState.Unavailable, Array.Empty<ResidentModelReport>()),
        };

        return new TrayObservation(service, daemon, endpoint, residency, residents);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_ownsClient)
        {
            _client.Dispose();
        }
    }

    private async ValueTask<(Uri? Endpoint, string? InvalidEndpoint)> ResolveEndpointAsync(
        CancellationToken overallToken,
        CancellationToken callerToken)
    {
        var configured = _environment(EndpointVariable);
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return DaemonEndpoint.TryParse(configured, out var parsed)
                ? (parsed, null)
                : (null, configured.Trim());
        }

        Uri? registered;
        try
        {
            registered = await _readRegistration(overallToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!callerToken.IsCancellationRequested)
        {
            registered = null;
        }

        return (DaemonEndpoint.Normalize(registered ?? DaemonEndpoint.Default), null);
    }

    private static DaemonPresence MapHealth(DaemonHealthStatus status) => status switch
    {
        DaemonHealthStatus.Healthy => DaemonPresence.Ours,
        DaemonHealthStatus.AuthRequired => DaemonPresence.AuthRequired,
        DaemonHealthStatus.Unrecognized => DaemonPresence.Unrecognized,
        _ => DaemonPresence.Unreachable,
    };

    private static string? Trimmed(string? value) =>
        string.IsNullOrWhiteSpace(value) ? null : value.Trim();

    private static string? ServiceStatus(string name)
    {
        // Querying a service needs no elevation, unlike starting or stopping one, so this is the
        // one part of service control the tray can do on its own.
        using var controller = new System.ServiceProcess.ServiceController(name);
        try
        {
            return controller.Status.ToString();
        }
        catch (Exception failure) when (failure is InvalidOperationException or Win32Exception)
        {
            return null;
        }
    }
}
