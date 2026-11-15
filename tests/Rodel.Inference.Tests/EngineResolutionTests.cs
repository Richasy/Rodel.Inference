// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net;

namespace Rodel.Inference.Tests;

/// <summary>
/// Which mode an engine picks, for every combination of inputs, asserted as data.
/// </summary>
/// <remarks>
/// <para>
/// No daemon, no sockets, no hardware. The whole decision is a function of four inputs — what the
/// caller asked for, the environment, the discovery file and whether an endpoint answered — so all
/// four are supplied directly and the outcome is checked exactly.
/// </para>
/// <para>
/// Every ordered pair of precedence layers is exercised, not only adjacent ones. Testing each layer
/// against the one below it is what left a gap in <see cref="StorePaths"/>, and the untested pair is
/// where that defect lived.
/// </para>
/// </remarks>
[TestClass]
public sealed class EngineResolutionTests
{
    private static readonly Uri Stated = new("http://127.0.0.1:1111");
    private static readonly Uri Registered = new("http://127.0.0.1:3333");

    private static Func<string, string?> Env(params (string Key, string Value)[] entries)
    {
        var map = entries.ToDictionary(e => e.Key, e => e.Value, StringComparer.Ordinal);
        return key => map.GetValueOrDefault(key);
    }

    private static Func<CancellationToken, ValueTask<Uri?>> Registration(Uri? endpoint = null)
        => _ => ValueTask.FromResult(endpoint);

    private static Func<ResolvedEndpoint, CancellationToken, ValueTask<EndpointProbeResult>> Answers(
        bool answers = true)
        => (_, _) => ValueTask.FromResult(
            answers ? EndpointProbeResult.Available : EndpointProbeResult.Absent);

    private static Func<ResolvedEndpoint, CancellationToken, ValueTask<EndpointProbeResult>> AnswersOnly(
        Uri endpoint)
        => (candidate, _) => ValueTask.FromResult(
            candidate.Endpoint == endpoint ? EndpointProbeResult.Available : EndpointProbeResult.Absent);

    private static async Task<(ModeResolution? Resolution, string? Failure)> DecideAsync(
        InferenceEngineOptions options,
        Func<string, string?>? environment = null,
        Uri? registration = null,
        bool answers = true)
        => await EngineResolution.DecideAsync(
            options,
            environment ?? Env(),
            Registration(registration),
            Answers(answers));

    // ---- The default path: look, then host --------------------------------------------------

    [TestMethod]
    public async Task Decide_AttachesWhenTheWellKnownEndpointAnswers()
    {
        var (resolution, failure) = await DecideAsync(new InferenceEngineOptions());

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Client, resolution!.Mode);
        Assert.AreEqual(DaemonEndpoint.Default, resolution.Endpoint!.Endpoint);
        Assert.AreEqual(EndpointOrigin.Default, resolution.Endpoint.Origin);
    }

    [TestMethod]
    public async Task Decide_HostsWhenNothingAnswers()
    {
        var (resolution, failure) = await DecideAsync(new InferenceEngineOptions(), answers: false);

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Embedded, resolution!.Mode);
        Assert.IsNull(resolution.Endpoint);
    }

    /// <summary>
    /// The explanation is the whole point of the mode being transparent, so it is pinned rather than
    /// left to drift: an application that silently hosts its own engine holds a second copy of the
    /// model, and this sentence is the only place that says so.
    /// </summary>
    [TestMethod]
    public async Task Decide_ExplainsBothOutcomes()
    {
        var (attached, _) = await DecideAsync(new InferenceEngineOptions());
        var (hosted, _) = await DecideAsync(new InferenceEngineOptions(), answers: false);

        StringAssert.Contains(attached!.Explanation, "attached to the service at");
        StringAssert.Contains(attached.Explanation, "127.0.0.1:11922");
        StringAssert.Contains(hosted!.Explanation, "hosted in this process");
        StringAssert.Contains(hosted.Explanation, "127.0.0.1:11922");
    }

    // ---- Precedence, every ordered pair ------------------------------------------------------

    [TestMethod]
    public async Task Decide_CallerOptionsBeatEveryOtherSource()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions { Endpoint = Stated },
            Env((InferenceEngineOptions.EndpointVariable, "http://127.0.0.1:2222")),
            Registered);

        Assert.AreEqual(EndpointOrigin.CallerOptions, resolution!.Endpoint!.Origin);
        Assert.AreEqual(Stated, resolution.Endpoint.Endpoint);
    }

    [TestMethod]
    public async Task Decide_CallerOptionsBeatTheRegistrationFile()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions { Endpoint = Stated },
            registration: Registered);

        Assert.AreEqual(EndpointOrigin.CallerOptions, resolution!.Endpoint!.Origin);
    }

    [TestMethod]
    public async Task Decide_CallerOptionsBeatTheDefault()
    {
        var (resolution, _) = await DecideAsync(new InferenceEngineOptions { Endpoint = Stated });

        Assert.AreEqual(EndpointOrigin.CallerOptions, resolution!.Endpoint!.Origin);
        Assert.AreEqual(Stated, resolution.Endpoint.Endpoint);
    }

    [TestMethod]
    public async Task Decide_EnvironmentBeatsTheRegistrationFile()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions(),
            Env((InferenceEngineOptions.EndpointVariable, "http://127.0.0.1:2222")),
            Registered);

        Assert.AreEqual(EndpointOrigin.Environment, resolution!.Endpoint!.Origin);
        Assert.AreEqual(new Uri("http://127.0.0.1:2222"), resolution.Endpoint.Endpoint);
    }

    [TestMethod]
    public async Task Decide_EnvironmentBeatsTheDefault()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions(),
            Env((InferenceEngineOptions.EndpointVariable, "http://127.0.0.1:2222")));

        Assert.AreEqual(EndpointOrigin.Environment, resolution!.Endpoint!.Origin);
    }

    [TestMethod]
    public async Task Decide_RegistrationFileBeatsTheDefault()
    {
        var (resolution, _) = await DecideAsync(new InferenceEngineOptions(), registration: Registered);

        Assert.AreEqual(EndpointOrigin.DaemonRegistration, resolution!.Endpoint!.Origin);
        Assert.AreEqual(Registered, resolution.Endpoint.Endpoint);
    }

    /// <summary>
    /// The reason the discovery file exists: a service on a port nobody guessed is still found, so
    /// two applications share it instead of each hosting an engine and loading the model twice.
    /// </summary>
    [TestMethod]
    public async Task Decide_FindsAServiceOnANonDefaultPort()
    {
        var (resolution, failure) = await EngineResolution.DecideAsync(
            new InferenceEngineOptions(),
            Env(),
            Registration(Registered),
            AnswersOnly(Registered));

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Client, resolution!.Mode);
        Assert.AreEqual(Registered, resolution.Endpoint!.Endpoint);
    }

    /// <summary>
    /// Exactly one candidate is tried. Walking on to the next source after a failure would let a
    /// stated endpoint be silently replaced by a guessed one.
    /// </summary>
    [TestMethod]
    public async Task Decide_DoesNotFallThroughToTheDefaultWhenTheRegistrationIsStale()
    {
        var (resolution, failure) = await EngineResolution.DecideAsync(
            new InferenceEngineOptions(),
            Env(),
            Registration(Registered),
            AnswersOnly(DaemonEndpoint.Default));

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Embedded, resolution!.Mode);
    }

    // ---- Explicit sources fail loudly; probed ones fall through ------------------------------

    [TestMethod]
    public async Task Decide_FailsWhenAStatedEndpointDoesNotAnswer()
    {
        var (resolution, failure) = await DecideAsync(
            new InferenceEngineOptions { Endpoint = Stated },
            answers: false);

        Assert.IsNull(resolution);
        StringAssert.Contains(failure!, "127.0.0.1:1111");
        StringAssert.Contains(failure, "rin serve");
    }

    [TestMethod]
    public async Task Decide_FailsWhenAConfiguredEndpointDoesNotAnswer()
    {
        var (resolution, failure) = await DecideAsync(
            new InferenceEngineOptions(),
            Env((InferenceEngineOptions.EndpointVariable, "http://127.0.0.1:2222")),
            answers: false);

        Assert.IsNull(resolution);
        StringAssert.Contains(failure!, "127.0.0.1:2222");
    }

    [TestMethod]
    public async Task Decide_HostsWhenTheRegistrationFileIsStale()
    {
        var (resolution, failure) = await DecideAsync(
            new InferenceEngineOptions(),
            registration: Registered,
            answers: false);

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Embedded, resolution!.Mode);
    }

    [TestMethod]
    public async Task Decide_DoesNotHostWhenADiscoveredServiceRejectsTheProbe()
    {
        var (resolution, failure) = await EngineResolution.DecideAsync(
            new InferenceEngineOptions(),
            Env(),
            Registration(Registered),
            (_, _) => ValueTask.FromResult(EndpointProbeResult.Rejected("authentication failed")));

        Assert.IsNull(resolution);
        StringAssert.Contains(failure, "authentication failed");
    }

    [TestMethod]
    public async Task ShakeHands_ReportsAuthenticationInsteadOfClaimingTheServiceIsAbsent()
    {
        using var http = new HttpClient(new StatusHandler(HttpStatusCode.Unauthorized));

        var result = await InferenceEngine.ShakeHandsAsync(
            http,
            Registered,
            apiKey: null,
            CancellationToken.None);

        Assert.IsFalse(result.Answered);
        StringAssert.Contains(result.Failure, InferenceEngineOptions.ApiKeyVariable);
    }

    /// <summary>
    /// A typo must not become an application quietly holding its own copy of the model. The value as
    /// written is handed back, rather than being coerced onto the default port the way ollama's
    /// <c>envconfig</c> does.
    /// </summary>
    [TestMethod]
    public async Task Decide_RejectsAnUnusableEndpointRatherThanFallingBack()
    {
        var (resolution, failure) = await DecideAsync(
            new InferenceEngineOptions(),
            Env((InferenceEngineOptions.EndpointVariable, "not an endpoint")));

        Assert.IsNull(resolution);
        StringAssert.Contains(failure!, InferenceEngineOptions.EndpointVariable);
        StringAssert.Contains(failure, "not an endpoint");
    }

    // ---- The mode switch turns the looking off ------------------------------------------------

    [TestMethod]
    public async Task Decide_EmbeddedIsHonouredWithoutLookingForAService()
    {
        var probed = false;

        var (resolution, failure) = await EngineResolution.DecideAsync(
            new InferenceEngineOptions { Mode = InferenceMode.Embedded },
            Env((InferenceEngineOptions.EndpointVariable, "http://127.0.0.1:2222")),
            Registration(Registered),
            (_, _) =>
            {
                probed = true;
                return ValueTask.FromResult(EndpointProbeResult.Available);
            });

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Embedded, resolution!.Mode);
        Assert.IsFalse(probed, "Embedded mode must not look for a service.");
        StringAssert.Contains(resolution.Explanation, "Embedded mode was requested");
    }

    [TestMethod]
    public async Task Decide_ClientFailsRatherThanHosting()
    {
        var (resolution, failure) = await DecideAsync(
            new InferenceEngineOptions { Mode = InferenceMode.Client },
            answers: false);

        Assert.IsNull(resolution);
        StringAssert.Contains(failure!, "Client mode was requested");
        StringAssert.Contains(failure, "rin serve");
    }

    [TestMethod]
    public async Task Decide_ClientAttachesWhenTheServiceAnswers()
    {
        var (resolution, failure) = await DecideAsync(new InferenceEngineOptions { Mode = InferenceMode.Client });

        Assert.IsNull(failure);
        Assert.AreEqual(InferenceMode.Client, resolution!.Mode);
    }

    /// <summary>
    /// Reading the discovery file is work that can only fail, so it is not done when a higher source
    /// has already decided.
    /// </summary>
    [TestMethod]
    public async Task Decide_DoesNotReadTheRegistrationWhenAnEndpointWasStated()
    {
        var read = false;

        await EngineResolution.DecideAsync(
            new InferenceEngineOptions { Endpoint = Stated },
            Env(),
            _ =>
            {
                read = true;
                return ValueTask.FromResult<Uri?>(Registered);
            },
            Answers());

        Assert.IsFalse(read, "A stated endpoint outranks the discovery file, so it must not be read.");
    }

    // ---- A bind address is not a connect address ---------------------------------------------

    /// <summary>
    /// ollama <see href="https://github.com/ollama/ollama/issues/13377">#13377</see>: a desktop
    /// application hung forever because the address it was told to bind was reused to connect.
    /// </summary>
    [TestMethod]
    public async Task Decide_RewritesAnUnspecifiedAddressBeforeConnecting()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions { Endpoint = new Uri("http://0.0.0.0:11922") });

        Assert.AreEqual(new Uri("http://127.0.0.1:11922"), resolution!.Endpoint!.Endpoint);
    }

    [TestMethod]
    public async Task Decide_RewritesAnUnspecifiedAddressFromTheEnvironment()
    {
        var (resolution, _) = await DecideAsync(
            new InferenceEngineOptions(),
            Env((InferenceEngineOptions.EndpointVariable, "0.0.0.0:11922")));

        Assert.AreEqual(new Uri("http://127.0.0.1:11922"), resolution!.Endpoint!.Endpoint);
    }

    private sealed class StatusHandler : HttpMessageHandler
    {
        private readonly HttpStatusCode _status;

        public StatusHandler(HttpStatusCode status) => _status = status;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(_status));
    }
}
