// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.ComponentModel;
using System.Net.Http.Headers;
using System.Runtime.Versioning;
using System.Text.Json;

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

        using var overallTimer = new CancellationTokenSource(_overallTimeout, _timeProvider);
        using var overallCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, overallTimer.Token);
        var overallToken = overallCts.Token;

        var service = Interpret(_serviceStatus(DaemonEndpoint.WindowsServiceName));
        var endpoint = await ResolveEndpointAsync(overallToken, cancellationToken).ConfigureAwait(false);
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

        var (residency, residents) = await ReadResidencyAsync(
            endpoint,
            apiKey,
            overallToken,
            cancellationToken).ConfigureAwait(false);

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

    private async ValueTask<Uri> ResolveEndpointAsync(
        CancellationToken overallToken,
        CancellationToken callerToken)
    {
        var configured = _environment(EndpointVariable);
        if (!string.IsNullOrWhiteSpace(configured) && DaemonEndpoint.TryParse(configured, out var parsed))
        {
            return parsed;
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

        return DaemonEndpoint.Normalize(registered ?? DaemonEndpoint.Default);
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

    private async Task<(ResidencyState State, IReadOnlyList<ResidentModelReport> Residents)> ReadResidencyAsync(
        Uri endpoint,
        string? apiKey,
        CancellationToken overallToken,
        CancellationToken callerToken)
    {
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(endpoint, "ps"));
            if (apiKey is { Length: > 0 })
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
            }

            using var response = await _client
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, overallToken)
                .ConfigureAwait(false);

            if (!response.IsSuccessStatusCode)
            {
                return (ResidencyState.Unavailable, []);
            }

            using var bodyTimer = new CancellationTokenSource(_bodyReadTimeout, _timeProvider);
            using var bodyCts = CancellationTokenSource.CreateLinkedTokenSource(overallToken, bodyTimer.Token);
            var bodyToken = bodyCts.Token;

            var stream = await response.Content
                .ReadAsStreamAsync(bodyToken)
                .ConfigureAwait(false);

            DaemonResidency? residency;
            await using (stream.ConfigureAwait(false))
            {
                residency = await JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Residency, bodyToken)
                    .ConfigureAwait(false);
            }

            if (residency is null)
            {
                return (ResidencyState.Unavailable, []);
            }

            return residency.Models.Count == 0
                ? (ResidencyState.Empty, [])
                : (ResidencyState.Loaded, residency.Models);
        }
        catch (OperationCanceledException) when (!callerToken.IsCancellationRequested)
        {
            return (ResidencyState.Unavailable, []);
        }
        catch (Exception failure) when (failure is HttpRequestException or JsonException or IOException)
        {
            // The daemon answered the handshake a moment ago and will not say what it holds. Report
            // residency as unavailable rather than claiming nothing is loaded.
            return (ResidencyState.Unavailable, []);
        }
    }
}
