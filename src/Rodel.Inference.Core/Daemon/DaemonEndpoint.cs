// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Net;

namespace Rodel.Inference.Core;

/// <summary>
/// Where the daemon listens, and how a client turns that into something it can connect to.
/// </summary>
/// <remarks>
/// <para>
/// A bind address and a connect address are not the same value, and treating them as one is the
/// most reliably repeated mistake in this problem space. <c>0.0.0.0</c> and <c>::</c> mean "every
/// interface" to a listening socket and are not routable targets for a client; connecting to one
/// fails outright on Windows. ollama shipped
/// <a href="https://github.com/ollama/ollama/issues/13377">#13377</a> — a desktop application stuck
/// on a loading screen forever — and fixed it in
/// <a href="https://github.com/ollama/ollama/pull/14885">#14885</a> by adding a dedicated
/// <c>ConnectableHost()</c>, because one setting had been serving both jobs. Its Python client shows
/// the same failure unfixed in
/// <a href="https://github.com/ollama/ollama-python/issues/407">ollama-python#407</a>, and llama.cpp
/// reproduced it inside its own router in
/// <a href="https://github.com/ggml-org/llama.cpp/issues/17862">#17862</a>, where a child launched
/// under <c>--host 0.0.0.0</c> reported "failed to notify router server: Could not establish
/// connection". Three independent implementations, one mistake.
/// </para>
/// <para>
/// The conversion therefore happens where a bind address is <em>written down</em> rather than where
/// it is later read, so nothing downstream has to remember the distinction.
/// </para>
/// </remarks>
public static class DaemonEndpoint
{
    /// <summary>What the daemon calls itself when a client asks who is listening.</summary>
    public const string ServiceName = "rodel-inference";

    /// <summary>The name the daemon is registered under with the Service Control Manager.</summary>
    /// <remarks>
    /// Here rather than in the executable that installs it, because a second executable — the tray —
    /// has to name the same service to query it, and two constants that must agree eventually will
    /// not.
    /// </remarks>
    public const string WindowsServiceName = "RodelInference";

    /// <summary>
    /// The port the daemon listens on and clients look for.
    /// </summary>
    /// <remarks>
    /// Deliberately not 11434. Answering on another tool's port would make a client that found this
    /// daemon believe it had found that one, and the first protocol difference would surface as a
    /// parse error with nothing pointing at the cause.
    /// </remarks>
    public const int DefaultPort = 11922;

    /// <summary>Where a client looks when nothing has told it otherwise.</summary>
    /// <remarks>
    /// Spelled as a literal IPv4 loopback rather than <c>localhost</c>. Measured on Windows,
    /// <c>localhost</c> resolves to <c>::1</c> before <c>127.0.0.1</c>, and a daemon bound to
    /// <c>127.0.0.1</c> refuses the IPv6 attempt. A client that takes the first resolved address
    /// therefore concludes that no daemon is running, which here would mean hosting a second engine
    /// and loading the same model into memory twice.
    /// </remarks>
    public static Uri Default { get; } = new(
        string.Create(CultureInfo.InvariantCulture, $"http://127.0.0.1:{DefaultPort}"));

    /// <summary>
    /// Turns a listening address into one a client can dial.
    /// </summary>
    /// <param name="address">The interface the daemon bound.</param>
    /// <param name="port">The port it bound.</param>
    /// <returns>An absolute URI a client can connect to.</returns>
    public static Uri ToConnectable(IPAddress address, int port)
    {
        ArgumentNullException.ThrowIfNull(address);

        var target = Unspecify(address);

        return new Uri(target.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6
            ? string.Create(CultureInfo.InvariantCulture, $"http://[{target}]:{port}")
            : string.Create(CultureInfo.InvariantCulture, $"http://{target}:{port}"));
    }

    /// <summary>
    /// Rewrites an endpoint whose host cannot be connected to.
    /// </summary>
    /// <param name="endpoint">The endpoint as configured.</param>
    /// <returns>The same endpoint, with an unspecified host replaced by its loopback equivalent.</returns>
    /// <remarks>
    /// Only the two unspecified addresses are touched. A named host such as <c>localhost</c> is left
    /// exactly as written: .NET's HTTP stack already tries every address the name resolves to, and
    /// silently rewriting a name the caller chose would defeat a hosts-file entry that exists on
    /// purpose.
    /// </remarks>
    public static Uri ToConnectable(Uri endpoint)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        if (!IPAddress.TryParse(endpoint.Host.Trim('[', ']'), out var address))
        {
            return endpoint;
        }

        var target = Unspecify(address);
        if (target.Equals(address))
        {
            return endpoint;
        }

        return BuildUri(endpoint, target);
    }

    /// <summary>
    /// Reads an endpoint written by a person.
    /// </summary>
    /// <param name="value">The configured text, such as an environment variable's value.</param>
    /// <param name="endpoint">The parsed, connectable endpoint.</param>
    /// <returns>Whether the value was usable.</returns>
    /// <remarks>
    /// A bare <c>host:port</c> or bare IPv6 literal is accepted because that is how these values are
    /// habitually written, while anything genuinely unusable fails rather than falling back.
    /// </remarks>
    public static bool TryParse(string? value, out Uri endpoint)
    {
        endpoint = Default;

        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        var text = value.Trim();
        if (!text.Contains("://", StringComparison.Ordinal))
        {
            // Only bracket genuinely unbracketed bare IPv6 literals such as "::1" or "::".
            // IPAddress.TryParse also accepts bracketed forms like "[::1]:11922" (dropping the port)
            // and invalid ports like "[::1]:65536", so bracketed inputs go straight to Uri.TryCreate.
            if (!text.Contains('[', StringComparison.Ordinal)
                && !text.Contains(']', StringComparison.Ordinal)
                && IPAddress.TryParse(text, out var bareIp)
                && bareIp.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6)
            {
                text = $"http://[{bareIp}]";
            }
            else
            {
                text = "http://" + text;
            }
        }

        if (!Uri.TryCreate(text, UriKind.Absolute, out var parsed)
            || parsed.Scheme is not ("http" or "https")
            || parsed.Host.Length == 0)
        {
            return false;
        }

        endpoint = Normalize(parsed);
        return true;
    }

    /// <summary>
    /// Normalizes a daemon endpoint across SDK, CLI, and tray: validates http/https scheme,
    /// converts unspecified hosts to connectable loopback with proper IPv6 bracketing, and ensures
    /// a trailing slash on the base path.
    /// </summary>
    internal static Uri Normalize(Uri endpoint)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        if (!endpoint.IsAbsoluteUri || endpoint.Scheme is not ("http" or "https") || endpoint.Host.Length == 0)
        {
            throw new ArgumentException($"'{endpoint}' is not an absolute http/https daemon endpoint.", nameof(endpoint));
        }

        return EnsureBase(ToConnectable(endpoint));
    }

    /// <summary>
    /// Makes an endpoint safe to combine a relative path with.
    /// </summary>
    /// <param name="endpoint">The endpoint as configured.</param>
    /// <returns>The same endpoint, ending in a slash.</returns>
    /// <remarks>
    /// <see cref="Uri(Uri, string)"/> resolves against the containing directory, so combining
    /// <c>v1/models</c> with <c>https://gateway/inference</c> yields <c>https://gateway/v1/models</c>
    /// and quietly drops the prefix a reverse proxy is serving under. The trailing slash is the
    /// difference between that and <c>https://gateway/inference/v1/models</c>.
    /// </remarks>
    public static Uri EnsureBase(Uri endpoint)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        if (endpoint.AbsolutePath.EndsWith('/'))
        {
            return endpoint;
        }

        var builder = new UriBuilder(endpoint) { Path = endpoint.AbsolutePath + "/" };
        if (endpoint.IsDefaultPort)
        {
            builder.Port = -1;
        }

        return builder.Uri;
    }

    private static Uri BuildUri(Uri original, IPAddress host)
    {
        var formattedHost = host.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6
            ? $"[{host}]"
            : host.ToString();

        var builder = new UriBuilder(original) { Host = formattedHost };
        if (original.IsDefaultPort)
        {
            builder.Port = -1;
        }

        return builder.Uri;
    }

    private static IPAddress Unspecify(IPAddress address)
    {
        if (address.Equals(IPAddress.Any))
        {
            return IPAddress.Loopback;
        }

        return address.Equals(IPAddress.IPv6Any) ? IPAddress.IPv6Loopback : address;
    }
}
