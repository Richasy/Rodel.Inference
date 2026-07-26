using System.ComponentModel;
using System.Runtime.Versioning;
using System.Text.Json;

using Rodel.Inference.Core;

namespace Rodel.Inference.Tray;

/// <summary>
/// Finds out what is actually happening on this machine.
/// </summary>
/// <remarks>
/// <para>
/// The daemon is looked for exactly the way the SDK looks for it — the note it leaves in
/// <c>%ProgramData%</c>, then the well-known endpoint — and it is recognised the same way, by
/// asking <c>/health</c> who is answering. Neither is re-implemented here:
/// <see cref="DaemonRegistration"/> and <see cref="DaemonEndpoint"/> already carry the rules,
/// including the one that says a bind address is not a connect address.
/// </para>
/// <para>
/// The two questions are asked at different rates on purpose. Whether a daemon is answering
/// decides the icon, so it is asked on a timer and the icon can never be stale for long — a status
/// display that is only correct once you click it is the failure in Jan
/// <a href="https://github.com/janhq/jan/issues/8517">#8517</a>. What it is holding only appears
/// inside the menu, so it is asked when the menu opens and never otherwise; polling <c>/ps</c>
/// continuously would wake the daemon several times a minute for nobody.
/// </para>
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed class DaemonObserver : IDisposable
{
    private readonly HttpClient _client;
    private readonly Func<string, string?> _serviceStatus;
    private bool _disposed;

    /// <summary>Creates an observer.</summary>
    /// <param name="serviceStatus">
    /// Reports a service's status text, or null when it is not registered. Injected so the whole
    /// observation can be exercised without a Service Control Manager.
    /// </param>
    public DaemonObserver(Func<string, string?>? serviceStatus = null)
    {
        // Short, because it runs on a timer against loopback. A daemon that has not answered in two
        // seconds is not one the user is about to send a prompt to. No proxy, because a daemon on
        // this machine must never be reached through one.
        _client = LoopbackHttp.Create(TimeSpan.FromSeconds(2));
        _serviceStatus = serviceStatus ?? ServiceStatus;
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
        var service = Interpret(_serviceStatus(DaemonEndpoint.WindowsServiceName));

        var endpoint = await DaemonRegistration.ReadAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false) ?? DaemonEndpoint.Default;

        endpoint = DaemonEndpoint.EnsureBase(endpoint);

        var daemon = await ProbeAsync(endpoint, cancellationToken).ConfigureAwait(false);

        IReadOnlyList<ResidentModelReport> residents = daemon is DaemonPresence.Ours && includeResidents
            ? await ReadResidencyAsync(endpoint, cancellationToken).ConfigureAwait(false)
            : [];

        return new TrayObservation(service, daemon, endpoint, residents);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _client.Dispose();
    }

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

    private async Task<DaemonPresence> ProbeAsync(Uri endpoint, CancellationToken cancellationToken)
    {
        try
        {
            using var response = await _client
                .GetAsync(new Uri(endpoint, "health"), cancellationToken)
                .ConfigureAwait(false);

            // Anything that answers at all is something. Whether it is *ours* is the handshake's
            // question, and the two failures are not interchangeable: attaching to a stranger and
            // reporting "nothing is running" while a process holds the port are both wrong, in
            // opposite directions.
            if (!response.IsSuccessStatusCode)
            {
                return DaemonPresence.Unrecognized;
            }

            var stream = await response.Content
                .ReadAsStreamAsync(cancellationToken)
                .ConfigureAwait(false);

            DaemonIdentity? identity;
            await using (stream.ConfigureAwait(false))
            {
                identity = await JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Identity, cancellationToken)
                    .ConfigureAwait(false);
            }

            return identity is { IsRodelInference: true }
                ? DaemonPresence.Ours
                : DaemonPresence.Unrecognized;
        }
        catch (Exception failure) when (failure is JsonException)
        {
            // A body that will not parse still came from a live process holding the endpoint. This
            // machine has one: an older build answers /health with an empty body, from before the
            // handshake existed.
            return DaemonPresence.Unrecognized;
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException or TaskCanceledException)
        {
            return DaemonPresence.None;
        }
    }

    private async Task<IReadOnlyList<ResidentModelReport>> ReadResidencyAsync(
        Uri endpoint,
        CancellationToken cancellationToken)
    {
        try
        {
            var stream = await _client
                .GetStreamAsync(new Uri(endpoint, "ps"), cancellationToken)
                .ConfigureAwait(false);

            DaemonResidency? residency;
            await using (stream.ConfigureAwait(false))
            {
                residency = await JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Residency, cancellationToken)
                    .ConfigureAwait(false);
            }

            return residency?.Models ?? [];
        }
        catch (Exception failure) when (failure is HttpRequestException
            or JsonException
            or IOException
            or TaskCanceledException)
        {
            // The daemon answered the handshake a moment ago and will not say what it holds. That
            // is worth showing as "nothing reported", never as "nothing loaded".
            return [];
        }
    }
}
