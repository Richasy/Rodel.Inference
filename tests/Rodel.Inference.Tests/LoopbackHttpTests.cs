// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Reflection;

namespace Rodel.Inference.Tests;

/// <summary>
/// Whether a proxy can end up between this process and something on the same machine.
/// </summary>
/// <remarks>
/// <para>
/// This exists because the opposite was believed and shipped. A first measurement set
/// <c>https_proxy</c> while probing an <c>http://</c> URL, saw loopback reported as bypassed, and
/// concluded the framework exempts it. It does not: <c>HttpEnvironmentProxy</c> consults
/// <c>NO_PROXY</c> and nothing else, so with <c>HTTP_PROXY</c> or <c>ALL_PROXY</c> set,
/// <c>127.0.0.1</c> reports <c>bypassed=False</c> and every daemon and worker call would be sent to
/// a corporate proxy.
/// </para>
/// <para>
/// These assertions are made against the handler rather than against the environment, because a
/// test that sets proxy variables would depend on process-wide state that <c>DefaultProxy</c>
/// caches on first use — the very thing that made the original measurement wrong.
/// </para>
/// </remarks>
[TestClass]
public sealed class LoopbackHttpTests
{
    [TestMethod]
    public void IsLocal_CoversEveryFormOfThisMachine()
    {
        foreach (var local in new[]
        {
            "http://127.0.0.1:11922/",
            "http://127.0.0.5:11922/",
            "http://localhost:11922/",
            "http://[::1]:11922/",
            "https://localhost/v1/models",
        })
        {
            Assert.IsTrue(LoopbackHttp.IsLocal(new Uri(local)), local);
        }
    }

    [TestMethod]
    public void IsLocal_TreatsAnythingReachedByNameOrAddressAsRemote()
    {
        // The machine's own name is deliberately remote: it resolves through DNS and on a managed
        // network may legitimately be proxied. Only literal loopback is exempt.
        foreach (var remote in new[]
        {
            "http://192.168.1.10:11922/",
            "https://huggingface.co/",
            "http://gpu-box.corp.example:11922/",
            "http://" + Environment.MachineName + ":11922/",
        })
        {
            Assert.IsFalse(LoopbackHttp.IsLocal(new Uri(remote)), remote);
        }
    }

    [TestMethod]
    public void Create_ProducesAClientThatCannotBeProxied()
    {
        using var client = LoopbackHttp.Create();

        Assert.IsFalse(UsesProxy(client));
    }

    [TestMethod]
    public void For_DisablesTheProxyOnlyForLocalEndpoints()
    {
        using var local = LoopbackHttp.For(new Uri("http://127.0.0.1:11922/"));
        using var remote = LoopbackHttp.For(new Uri("http://gpu-box.corp.example:11922/"));

        Assert.IsFalse(UsesProxy(local));

        // A stated remote endpoint keeps the proxy. Turning it off everywhere would be the simpler
        // rule and would break the one case a proxy exists for.
        Assert.IsTrue(UsesProxy(remote));
    }

    [TestMethod]
    public void For_AppliesTheTimeoutEitherWay()
    {
        var limit = TimeSpan.FromSeconds(7);

        using var local = LoopbackHttp.For(new Uri("http://127.0.0.1:11922/"), limit);
        using var remote = LoopbackHttp.For(new Uri("https://huggingface.co/"), limit);

        Assert.AreEqual(limit, local.Timeout);
        Assert.AreEqual(limit, remote.Timeout);
    }

    /// <summary>
    /// Reads the handler's <c>UseProxy</c>, which is what actually decides at request time.
    /// </summary>
    /// <param name="client">The client to inspect.</param>
    /// <returns>Whether a proxy can be interposed.</returns>
    /// <remarks>
    /// <see cref="HttpClient"/> does not expose its handler, and asserting on an observable request
    /// would need a proxy to exist. The private field is the honest thing to read: the alternative
    /// is asserting on a property this code does not set, which would pass either way.
    /// </remarks>
    private static bool UsesProxy(HttpClient client)
    {
        var handler = typeof(HttpMessageInvoker)
            .GetField("_handler", BindingFlags.Instance | BindingFlags.NonPublic)
            ?.GetValue(client);

        Assert.IsNotNull(handler, "HttpMessageInvoker no longer stores its handler in _handler.");

        return handler is not HttpClientHandler { UseProxy: false };
    }
}
