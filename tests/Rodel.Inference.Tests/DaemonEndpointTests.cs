// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net;

namespace Rodel.Inference.Tests;

/// <summary>
/// Turning a listening address into one a client can dial.
/// </summary>
/// <remarks>
/// Three independent projects shipped the same defect here — ollama
/// <see href="https://github.com/ollama/ollama/issues/13377">#13377</see>, ollama-python
/// <see href="https://github.com/ollama/ollama-python/issues/407">#407</see> and llama.cpp
/// <see href="https://github.com/ggml-org/llama.cpp/issues/17862">#17862</see> — so it is pinned
/// rather than assumed.
/// </remarks>
[TestClass]
public sealed class DaemonEndpointTests
{
    [TestMethod]
    public void Default_UsesTheLiteralLoopbackAddress()
    {
        // Measured on Windows: "localhost" resolves to ::1 first, and a daemon bound to 127.0.0.1
        // refuses that. A client that concluded "nothing is running" would host a second engine.
        Assert.AreEqual("127.0.0.1", DaemonEndpoint.Default.Host);
        Assert.AreEqual(11922, DaemonEndpoint.Default.Port);
    }

    [TestMethod]
    public void ToConnectable_RewritesTheUnspecifiedIPv4Address()
        => Assert.AreEqual(
            new Uri("http://127.0.0.1:11922"),
            DaemonEndpoint.ToConnectable(IPAddress.Any, 11922));

    [TestMethod]
    public void ToConnectable_RewritesTheUnspecifiedIPv6Address()
        => Assert.AreEqual(
            new Uri("http://[::1]:11922"),
            DaemonEndpoint.ToConnectable(IPAddress.IPv6Any, 11922));

    [TestMethod]
    public void ToConnectable_LeavesARealAddressAlone()
        => Assert.AreEqual(
            new Uri("http://192.168.1.10:9999"),
            DaemonEndpoint.ToConnectable(IPAddress.Parse("192.168.1.10"), 9999));

    [TestMethod]
    public void ToConnectable_BracketsAnIPv6Literal()
        => Assert.AreEqual(
            new Uri("http://[::1]:11922"),
            DaemonEndpoint.ToConnectable(IPAddress.IPv6Loopback, 11922));

    [TestMethod]
    public void ToConnectable_RewritesAnUnspecifiedHostInAUri()
    {
        Assert.AreEqual(
            new Uri("http://127.0.0.1:11922"),
            DaemonEndpoint.ToConnectable(new Uri("http://0.0.0.0:11922")));

        Assert.AreEqual(
            new Uri("http://[::1]:11922"),
            DaemonEndpoint.ToConnectable(new Uri("http://[::]:11922")));
    }

    /// <summary>
    /// A name the caller chose is left alone: .NET already tries every address it resolves to, and
    /// rewriting it would defeat a hosts-file entry that exists on purpose.
    /// </summary>
    [TestMethod]
    public void ToConnectable_LeavesANamedHostAlone()
        => Assert.AreEqual(
            new Uri("http://localhost:11922"),
            DaemonEndpoint.ToConnectable(new Uri("http://localhost:11922")));

    [TestMethod]
    public void TryParse_AcceptsABareHostAndPort()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("127.0.0.1:9999", out var endpoint));
        Assert.AreEqual(new Uri("http://127.0.0.1:9999"), endpoint);
    }

    [TestMethod]
    public void TryParse_AcceptsAFullUrl()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("https://example.test:8443", out var endpoint));
        Assert.AreEqual(new Uri("https://example.test:8443"), endpoint);
    }

    [TestMethod]
    public void TryParse_NormalizesAnUnspecifiedAddress()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("0.0.0.0:11922", out var endpoint));
        Assert.AreEqual("127.0.0.1", endpoint.Host);
    }

    /// <summary>
    /// Refused rather than coerced onto the default. ollama warns and substitutes, which turns a
    /// typo into a client talking confidently to the wrong place.
    /// </summary>
    [TestMethod]
    [DataRow("")]
    [DataRow("   ")]
    [DataRow("not an endpoint")]
    [DataRow("ftp://127.0.0.1:11922")]
    public void TryParse_RefusesWhatItCannotUse(string value)
        => Assert.IsFalse(DaemonEndpoint.TryParse(value, out _));

    [TestMethod]
    public void TryParse_RefusesNull() => Assert.IsFalse(DaemonEndpoint.TryParse(null, out _));

    /// <summary>
    /// A reverse proxy serving this under a prefix is the case that breaks without a trailing
    /// slash: <c>new Uri(base, "v1/models")</c> resolves against the containing directory, so
    /// <c>https://gateway/inference</c> silently becomes <c>https://gateway/v1/models</c>.
    /// </summary>
    [TestMethod]
    public void TryParse_KeepsAPathPrefixUsable()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("https://gateway.test/inference", out var endpoint));

        Assert.AreEqual(new Uri("https://gateway.test/inference/v1/models"), new Uri(endpoint, "v1/models"));
    }

    [TestMethod]
    public void EnsureBase_LeavesAnAlreadyUsableEndpointAlone()
    {
        var endpoint = new Uri("https://gateway.test/inference/");

        Assert.AreEqual(endpoint, DaemonEndpoint.EnsureBase(endpoint));
        Assert.AreEqual(DaemonEndpoint.Default, DaemonEndpoint.EnsureBase(DaemonEndpoint.Default));
    }

    /// <summary>
    /// The exact body the documentation shows, and the exact string a client compares against.
    /// </summary>
    [TestMethod]
    public void Identity_NamesTheService()
    {
        var json = System.Text.Json.JsonSerializer.Serialize(
            new DaemonIdentity { Version = "0.1.0-preview.1+7aaaca4" },
            DaemonJson.Identity);

        // The default Service is DaemonEndpoint.ServiceName, so this pins the constant as well as
        // the field name a client compares against.
        StringAssert.Contains(json, "\"service\": \"rodel-inference\"");

        // The relaxed encoder, like every other frame this project writes. The default renders the
        // '+' of a build version as \u002B, which nothing else does.
        StringAssert.Contains(json, "0.1.0-preview.1+7aaaca4");
    }

    [TestMethod]
    public void Identity_RecognisesOnlyItsOwnService()
    {
        Assert.IsTrue(new DaemonIdentity().IsRodelInference);
        Assert.IsFalse(new DaemonIdentity { Service = "ollama" }.IsRodelInference);
        Assert.IsFalse(new DaemonIdentity { Service = string.Empty }.IsRodelInference);
    }

    [TestMethod]
    public void Normalize_BracketsBareIPv6AndNormalizesSchemeAndTrailingSlash()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("::1", out var loopbackV6));
        Assert.AreEqual("http://[::1]/", loopbackV6.AbsoluteUri);

        Assert.IsTrue(DaemonEndpoint.TryParse("::", out var unspecifiedV6));
        Assert.AreEqual("http://[::1]/", unspecifiedV6.AbsoluteUri);

        var normalized = DaemonEndpoint.Normalize(new Uri("HTTPS://[::]:8443/prefix"));
        Assert.AreEqual("https://[::1]:8443/prefix/", normalized.AbsoluteUri);

        Assert.ThrowsExactly<ArgumentException>(() => DaemonEndpoint.Normalize(new Uri("ftp://127.0.0.1:21/")));
    }

    [TestMethod]
    public void TryParse_PreservesValidIPv6PortsAndRejectsInvalidPorts()
    {
        Assert.IsTrue(DaemonEndpoint.TryParse("[::1]:11922", out var bracketedLoopback));
        Assert.AreEqual("http://[::1]:11922/", bracketedLoopback.AbsoluteUri);
        Assert.AreEqual(11922, bracketedLoopback.Port);

        Assert.IsTrue(DaemonEndpoint.TryParse("[::]:11922", out var bracketedUnspecified));
        Assert.AreEqual("http://[::1]:11922/", bracketedUnspecified.AbsoluteUri);
        Assert.AreEqual(11922, bracketedUnspecified.Port);

        Assert.IsTrue(DaemonEndpoint.TryParse("http://[::1]:11922", out var fullIpv6));
        Assert.AreEqual("http://[::1]:11922/", fullIpv6.AbsoluteUri);
        Assert.AreEqual(11922, fullIpv6.Port);

        Assert.IsTrue(DaemonEndpoint.TryParse("::1", out var bareLoopback));
        Assert.AreEqual("http://[::1]/", bareLoopback.AbsoluteUri);

        Assert.IsFalse(DaemonEndpoint.TryParse("[::1]:65536", out _));
        Assert.IsFalse(DaemonEndpoint.TryParse("http://[::1]:65536", out _));
    }

    [TestMethod]
    public async Task HealthProbe_ClassifiesHealthyAuthRequiredUnrecognizedAndUnreachable()
    {
        var endpoint = new Uri("http://127.0.0.1:11922");

        using (var healthyClient = new HttpClient(new StubHealthHandler(_ =>
            new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"service":"rodel-inference","version":"1.0.0"}"""),
            })))
        {
            var result = await DaemonHealthProbe.ProbeAsync(healthyClient, endpoint);
            Assert.AreEqual(DaemonHealthStatus.Healthy, result.Status);
            Assert.AreEqual("1.0.0", result.Identity!.Version);
        }

        foreach (var authStatus in new[] { HttpStatusCode.Unauthorized, HttpStatusCode.Forbidden })
        {
            using var authClient = new HttpClient(new StubHealthHandler(_ => new HttpResponseMessage(authStatus)));
            var result = await DaemonHealthProbe.ProbeAsync(authClient, endpoint);
            Assert.AreEqual(DaemonHealthStatus.AuthRequired, result.Status);
            Assert.AreEqual(authStatus, result.StatusCode);
        }

        using (var strangerClient = new HttpClient(new StubHealthHandler(_ =>
            new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"service":"ollama"}"""),
            })))
        {
            var result = await DaemonHealthProbe.ProbeAsync(strangerClient, endpoint);
            Assert.AreEqual(DaemonHealthStatus.Unrecognized, result.Status);
        }

        using (var badJsonClient = new HttpClient(new StubHealthHandler(_ =>
            new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("{not-json"),
            })))
        {
            var result = await DaemonHealthProbe.ProbeAsync(badJsonClient, endpoint);
            Assert.AreEqual(DaemonHealthStatus.Unrecognized, result.Status);
        }

        using (var unreachableClient = new HttpClient(new StubHealthHandler(_ => throw new HttpRequestException("refused"))))
        {
            var result = await DaemonHealthProbe.ProbeAsync(unreachableClient, endpoint);
            Assert.AreEqual(DaemonHealthStatus.Unreachable, result.Status);
        }
    }

    private sealed class StubHealthHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(respond(request));
    }
}

/// <summary>The note a running daemon leaves so a client can find it on a port nobody guessed.</summary>
[TestClass]
public sealed class DaemonRegistrationTests
{
    private string _root = null!;

    private string Path => System.IO.Path.Combine(_root, "daemon.json");

    [TestInitialize]
    public void Initialize()
    {
        _root = System.IO.Path.Combine(
            System.IO.Path.GetTempPath(),
            "rodel-inference-daemon-tests",
            Guid.NewGuid().ToString("N"));

        Directory.CreateDirectory(_root);
    }

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [TestMethod]
    public async Task WriteThenRead_ReturnsTheEndpoint()
    {
        Assert.IsTrue(await DaemonRegistration.WriteAsync(new Uri("http://127.0.0.1:9999"), Path));

        Assert.AreEqual(new Uri("http://127.0.0.1:9999"), await DaemonRegistration.ReadAsync(Path));
    }

    [TestMethod]
    public async Task Read_ReturnsNothingWhenThereIsNoNote()
        => Assert.IsNull(await DaemonRegistration.ReadAsync(Path));

    [TestMethod]
    public async Task Delete_RemovesTheNote()
    {
        await DaemonRegistration.WriteAsync(DaemonEndpoint.Default, Path);
        DaemonRegistration.Delete(Path);

        Assert.IsNull(await DaemonRegistration.ReadAsync(Path));
    }

    [TestMethod]
    public void Delete_IsSilentWhenThereIsNothingToRemove() => DaemonRegistration.Delete(Path);

    /// <summary>
    /// A malformed note is worth exactly one failed handshake, not a refusal to start.
    /// </summary>
    [TestMethod]
    public async Task Read_ReturnsNothingForAnUnreadableNote()
    {
        await File.WriteAllTextAsync(Path, "{ this is not json");

        Assert.IsNull(await DaemonRegistration.ReadAsync(Path));
    }

    [TestMethod]
    public async Task Read_ReturnsNothingWhenTheNoteNamesNoEndpoint()
    {
        await File.WriteAllTextAsync(Path, "{}");

        Assert.IsNull(await DaemonRegistration.ReadAsync(Path));
    }

    /// <summary>
    /// The bind-to-connect conversion happens when the value is written, so nothing downstream has
    /// to remember the distinction.
    /// </summary>
    [TestMethod]
    public async Task Write_RecordsAConnectableEndpointForAnExposedBinding()
    {
        await DaemonRegistration.WriteAsync(DaemonEndpoint.ToConnectable(System.Net.IPAddress.Any, 11922), Path);

        Assert.AreEqual(new Uri("http://127.0.0.1:11922"), await DaemonRegistration.ReadAsync(Path));
    }

    /// <summary>
    /// Machine-wide, not per-user. The daemon and its clients are not necessarily the same account:
    /// a service logs on as <c>LocalService</c>, whose <c>%LOCALAPPDATA%</c> lives under
    /// <c>C:\Windows\ServiceProfiles</c>, and a note left there is invisible to every application
    /// that would want to read it.
    /// </summary>
    [TestMethod]
    public void DefaultPath_IsMachineWideRatherThanPerUser()
    {
        var directory = System.IO.Path.GetDirectoryName(DaemonRegistration.DefaultPath)!;
        var userLocal = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

        Assert.AreEqual(
            Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
            System.IO.Path.GetDirectoryName(directory));

        Assert.IsFalse(
            directory.StartsWith(userLocal, StringComparison.OrdinalIgnoreCase),
            "A per-user discovery note cannot be read by clients running as another account.");
    }
}
