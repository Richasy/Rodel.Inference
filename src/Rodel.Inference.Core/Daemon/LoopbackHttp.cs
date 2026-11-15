// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Clients for talking to something on this machine.
/// </summary>
/// <remarks>
/// <para>
/// <b>A proxy must never sit between this process and a daemon or worker on loopback.</b> The
/// daemon reaches <c>llama-server</c> at <c>http://127.0.0.1:{port}</c>, and the command line, the
/// tray and the package reach the daemon the same way. Routing any of that through a corporate
/// proxy does not degrade inference — it stops it, with an error that looks like a network fault.
/// </para>
/// <para>
/// This is not hypothetical, and it is not what a casual measurement suggests. Probing a loopback
/// address with only <c>HTTPS_PROXY</c> set reports it as bypassed, which is easy to read as "the
/// framework handles it" — but that is only because an <c>https</c> proxy does not apply to an
/// <c>http</c> URL. Measured properly, with <c>HTTP_PROXY</c> or <c>ALL_PROXY</c> set:
/// </para>
/// <code>
/// HTTP_PROXY = ALL_PROXY = http://127.0.0.1:9   (a dead port)
/// HttpClient.DefaultProxy : HttpEnvironmentProxy
///   bypassed(http://127.0.0.1:11925/health) = False
///   proxy   (http://127.0.0.1:11925/health) = http://127.0.0.1:9/
///
///   plain HttpClient           -> FAILED: the target machine actively refused the connection
///   HttpClient UseProxy=false  -> 200 OK
/// </code>
/// <para>
/// .NET's environment-variable proxy consults <c>NO_PROXY</c> and nothing else, so it has no
/// implicit loopback exemption. ollama documents the same trap and answers it the same way, by
/// giving its local client no proxy at all. Relying on every user to add <c>127.0.0.1</c> to
/// <c>NO_PROXY</c> is not an answer: they would have to know to.
/// </para>
/// </remarks>
public static class LoopbackHttp
{
    /// <summary>
    /// Creates a client for an address on this machine, with no proxy.
    /// </summary>
    /// <param name="timeout">How long a request may take.</param>
    /// <returns>A client that always connects directly.</returns>
    public static HttpClient Create(TimeSpan? timeout = null)
    {
        var client = new HttpClient(new HttpClientHandler { UseProxy = false });
        if (timeout is { } limit)
        {
            client.Timeout = limit;
        }

        return client;
    }

    /// <summary>
    /// Creates a client for an endpoint that may or may not be on this machine.
    /// </summary>
    /// <param name="endpoint">Where the client will connect.</param>
    /// <param name="timeout">How long a request may take.</param>
    /// <returns>A client that bypasses the proxy only when the endpoint is local.</returns>
    /// <remarks>
    /// A stated endpoint can legitimately be a service on another host, reached through the proxy
    /// like anything else. The decision is made from the address rather than applied to everything,
    /// so remote use keeps working.
    /// </remarks>
    public static HttpClient For(Uri endpoint, TimeSpan? timeout = null)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        return IsLocal(endpoint) ? Create(timeout) : Remote(timeout);
    }

    /// <summary>
    /// Whether an endpoint names this machine.
    /// </summary>
    /// <param name="endpoint">The endpoint.</param>
    /// <returns><see langword="true"/> when no proxy should be involved.</returns>
    /// <remarks>
    /// <c>Uri.IsLoopback</c> covers <c>127.0.0.0/8</c>, <c>::1</c> and the literal name
    /// <c>localhost</c>. The machine's own name is deliberately not treated as local: it resolves
    /// through DNS and may legitimately go through a proxy on a managed network.
    /// </remarks>
    public static bool IsLocal(Uri endpoint)
    {
        ArgumentNullException.ThrowIfNull(endpoint);
        return endpoint.IsLoopback;
    }

    private static HttpClient Remote(TimeSpan? timeout)
    {
        // Plain, so it follows the system proxy, HTTPS_PROXY and NO_PROXY like everything else that
        // leaves this machine.
        var client = new HttpClient();
        if (timeout is { } limit)
        {
            client.Timeout = limit;
        }

        return client;
    }
}
