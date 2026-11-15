// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;

namespace Rodel.Inference.Core;

/// <summary>A registry endpoint, and what decided it.</summary>
/// <param name="Endpoint">Where the registry is reached.</param>
/// <param name="Origin">Which layer supplied it.</param>
/// <param name="Source">The name of that layer, as a user would recognise it.</param>
public sealed record ResolvedRegistry(Uri Endpoint, PathOrigin Origin, string Source)
{
    /// <summary>Whether this is the public hub rather than something a user chose.</summary>
    public bool IsDefault => Origin is PathOrigin.Default;

    /// <inheritdoc />
    public override string ToString() => $"{Endpoint} ({Source})";
}

/// <summary>
/// Where the Hugging Face Hub is reached, and how a mirror replaces it.
/// </summary>
/// <remarks>
/// <para>
/// For a large part of this project's audience the public hub is not reachable at all, and a mirror
/// is not a preference but the only way to pull a model. That is a different problem from a
/// corporate proxy and it is not solved by one: a proxy relays a connection to a host, and here the
/// host itself has to change.
/// </para>
/// <para>
/// <b>The variable is <c>HF_ENDPOINT</c>, which is not a name this project invented.</b> It is what
/// <c>huggingface_hub</c> reads, so it is already set on the machines that need it and already in
/// the instructions those users have followed before. Inventing
/// <c>RODEL_INFERENCE_HUGGINGFACE_ENDPOINT</c> would have been a second name for a thing that has a
/// standard one, and the user would have had to discover it.
/// </para>
/// <para>
/// Resolution is the ordered list <see cref="StorePaths"/> already uses, for the reason recorded
/// there: a nested fallback silently ranks a setting below every earlier tier, and that is the one
/// precedence defect this repository has had. The configuration file matters here for the same
/// reason it matters for paths — a service runs as another account and never sees a variable
/// exported into somebody's shell.
/// </para>
/// <para>
/// Only Hugging Face has this. ModelScope is the registry people reach <em>for</em> when the hub is
/// blocked, and giving it a mirror setting nobody would set would be a knob for its own sake.
/// </para>
/// </remarks>
public static class RegistryEndpoints
{
    /// <summary>The variable <c>huggingface_hub</c> reads, and therefore the one read here.</summary>
    public const string HuggingFaceVariable = "HF_ENDPOINT";

    /// <summary>The public hub.</summary>
    public static Uri HuggingFaceDefault { get; } = new("https://huggingface.co/");

    /// <summary>
    /// Resolves where Hugging Face is reached.
    /// </summary>
    /// <param name="configuration">Settings read from disk, if any.</param>
    /// <param name="environment">Environment lookup; defaults to the process environment.</param>
    /// <returns>The endpoint and what decided it.</returns>
    public static ResolvedRegistry HuggingFace(
        StoreConfiguration? configuration = null,
        Func<string, string?>? environment = null)
    {
        var lookup = environment ?? Environment.GetEnvironmentVariable;

        // One ordered list, most immediate first. Anything unparseable is skipped rather than
        // coerced: reporting the value as written is what stops a typo becoming a client talking
        // confidently to the wrong place.
        foreach (var (value, origin, source) in new (string?, PathOrigin, string)[]
        {
            (lookup(HuggingFaceVariable), PathOrigin.Environment, HuggingFaceVariable),
            (configuration?.HuggingFaceEndpoint, PathOrigin.ConfigurationFile, "config.json"),
        })
        {
            if (TryParse(value, out var endpoint))
            {
                return new ResolvedRegistry(endpoint, origin, source);
            }
        }

        return new ResolvedRegistry(HuggingFaceDefault, PathOrigin.Default, "default");
    }

    /// <summary>
    /// Resolves where the published model index is fetched from.
    /// </summary>
    /// <remarks>
    /// Configurable for the same reason a hub mirror is: the default is served from GitHub, which
    /// is unreachable on exactly the networks that need ModelScope. A machine that can reach
    /// neither still resolves aliases from its cached copy or the built-in snapshot.
    /// </remarks>
    /// <param name="configuration">Settings read from disk, if any.</param>
    /// <returns>The endpoint and what decided it.</returns>
    public static ResolvedRegistry ModelIndex(StoreConfiguration? configuration = null)
    {
        // Parsed without the trailing slash a registry base needs: this addresses one document, and
        // appending a slash to it would request a directory that does not exist.
        var value = configuration?.ModelIndexEndpoint;
        if (!string.IsNullOrWhiteSpace(value)
            && Uri.TryCreate(value.Trim(), UriKind.Absolute, out var parsed)
            && parsed.Scheme is "http" or "https")
        {
            return new ResolvedRegistry(parsed, PathOrigin.ConfigurationFile, "config.json");
        }

        return new ResolvedRegistry(ModelIndexCache.DefaultEndpoint, PathOrigin.Default, "default");
    }

    /// <summary>
    /// Reads an endpoint a user wrote.
    /// </summary>
    /// <param name="value">The value as configured.</param>
    /// <param name="endpoint">The parsed endpoint, with a trailing slash.</param>
    /// <returns>Whether it is usable.</returns>
    /// <remarks>
    /// The trailing slash is not cosmetic. <c>new Uri(new Uri("https://mirror/hf"), "api/models")</c>
    /// resolves against the containing directory and yields <c>https://mirror/api/models</c>,
    /// quietly dropping the prefix — the same trap <see cref="DaemonEndpoint"/> records.
    /// </remarks>
    public static bool TryParse(string? value, out Uri endpoint)
    {
        endpoint = HuggingFaceDefault;

        if (string.IsNullOrWhiteSpace(value)
            || !Uri.TryCreate(value.Trim(), UriKind.Absolute, out var parsed)
            || parsed.Scheme is not ("http" or "https"))
        {
            return false;
        }

        endpoint = parsed.AbsoluteUri.EndsWith('/') ? parsed : new Uri(parsed.AbsoluteUri + "/");
        return true;
    }
}

/// <summary>What is between this machine and a registry.</summary>
/// <param name="Proxy">The proxy that would be used, or null when the connection is direct.</param>
/// <param name="Source">How that was decided, as a user would recognise it.</param>
public sealed record ProxyReport(Uri? Proxy, string Source)
{
    /// <inheritdoc />
    public override string ToString() => Proxy is null ? $"direct ({Source})" : $"{Proxy} ({Source})";
}

/// <summary>
/// Reports the proxy .NET would use, without configuring one.
/// </summary>
/// <remarks>
/// <para>
/// <b>Nothing here sets a proxy for registry traffic, deliberately.</b> Measured on this machine:
/// with no variables set, <c>HttpClient.DefaultProxy</c> is <c>HttpWindowsProxy</c> and follows the
/// Windows system settings including a PAC script; setting <c>HTTPS_PROXY</c> or <c>https_proxy</c>
/// switches it to <c>HttpEnvironmentProxy</c> and both casings are honoured; and <c>NO_PROXY</c> is
/// applied. Every registry <see cref="HttpClient"/> in this project is constructed plainly, so all
/// of that already applies. Adding a proxy setting of our own would duplicate the framework and
/// introduce a second answer to one question.
/// </para>
/// <para>
/// Loopback is the exception, and it is not the framework's doing — see
/// <see cref="Rodel.Inference.Core.LoopbackHttp"/>. There is no implicit loopback exemption, so this
/// project gives its local clients no proxy at all. That is why a loopback target is reported as
/// direct here regardless of what the environment says: it describes what this build will actually
/// do, not what <c>DefaultProxy</c> would have done.
/// </para>
/// <para>
/// What is missing is not configuration but <em>diagnosis</em>. When a download fails there is
/// nothing on screen that says whether a proxy was even involved, and "it does not work behind our
/// firewall" is unanswerable without it.
/// </para>
/// </remarks>
public static class ProxyProbe
{
    /// <summary>
    /// Reports what would happen to a request for one address.
    /// </summary>
    /// <param name="target">Where the request would go.</param>
    /// <returns>The proxy in effect, and how it was decided.</returns>
    public static ProxyReport Describe(Uri target)
    {
        ArgumentNullException.ThrowIfNull(target);

        // Answered before consulting DefaultProxy, because the answer does not come from it.
        if (LoopbackHttp.IsLocal(target))
        {
            return new ProxyReport(null, "loopback is never proxied");
        }

        var configured =
            Environment.GetEnvironmentVariable("HTTPS_PROXY")
            ?? Environment.GetEnvironmentVariable("https_proxy")
            ?? Environment.GetEnvironmentVariable("ALL_PROXY")
            ?? Environment.GetEnvironmentVariable("all_proxy");

        var source = configured is { Length: > 0 } ? "HTTPS_PROXY" : "Windows settings";

        try
        {
            var proxy = HttpClient.DefaultProxy;
            return proxy.IsBypassed(target)
                ? new ProxyReport(null, "bypassed")
                : new ProxyReport(proxy.GetProxy(target), source);
        }
        catch (PlatformNotSupportedException)
        {
            return new ProxyReport(null, "unavailable");
        }
    }
}
