// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Net;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the daemon's HTTP surface: which routes exist, in what order, and how a request without a
/// valid key is refused.
/// </summary>
/// <remarks>
/// Neither upstream reference project has this. ollama
/// <see href="https://github.com/ollama/ollama/issues/3053">#3053</see> is an endpoint that stopped
/// answering with nothing to catch it, and llama.cpp's <c>server_routes</c> has no check that a
/// declared handler reached <c>init_routes</c>; both projects find a dropped route when a user
/// reports a 404. Splitting a 1356-line file is exactly the change that drops one.
/// </remarks>
[TestClass]
public sealed class ControlPlaneRouteTests
{
    /// <summary>
    /// The routes the daemon answers, in registration order.
    /// </summary>
    /// <remarks>
    /// Order is asserted, not just membership: a catch-all such as <c>/v1/models/{*id}</c> placed
    /// before <c>/v1/models</c> would swallow the list endpoint, and that is invisible to a test
    /// that only checks a set.
    /// </remarks>
    private static readonly string[] ExpectedRoutes =
    [
        "GET /health",
        "GET /v1/models",
        "GET /v1/models/{*id}",
        "GET /ps",
        "POST /v1/chat/completions",
        "POST /v1/messages",
        "POST /v1/responses",
        "POST /v1/embeddings",
        "POST /v1/audio/speech",
        "POST /v1/rerank",
        "POST /rerank",
        "POST /models/load",
        "POST /models/unload",
    ];

    [TestMethod]
    public async Task MapRoutes_RegistersExactlyTheDocumentedSurface()
    {
        var routes = await MappedRoutesAsync().ConfigureAwait(false);

        CollectionAssert.AreEqual(
            ExpectedRoutes,
            routes,
            "The daemon's route table changed. Every entry is a contract with a client, so update "
            + "the expected list deliberately and say so in the pull request.");
    }

    [TestMethod]
    public async Task MapRoutes_PutsTheModelListBeforeItsCatchAll()
    {
        var routes = await MappedRoutesAsync().ConfigureAwait(false);

        Assert.IsTrue(
            Array.IndexOf(routes, "GET /v1/models") < Array.IndexOf(routes, "GET /v1/models/{*id}"),
            "A catch-all registered first would match the list endpoint.");
    }

    [TestMethod]
    public void LoadPurpose_PreloadsAudioModelsForSpeech()
    {
        Assert.AreEqual(
            WorkerPurpose.Synthesize,
            ControlPlane.LoadPurpose(ModelArtifacts.AudioCppDirectory(@"C:\models\qwen", "qwen3_tts")));
        Assert.AreEqual(
            WorkerPurpose.Generate,
            ControlPlane.LoadPurpose(new ModelArtifacts(@"C:\models\model.gguf")));
    }

    [TestMethod]
    public void ServeBanner_AdvertisesTheSpeechEndpoint()
    {
        Assert.IsTrue(
            ServeCommand.EndpointDescriptions.Any(line =>
                line.StartsWith("POST /v1/audio/speech ", StringComparison.Ordinal)));
    }

    [TestMethod]
    public void IsAuthorized_AcceptsTheKeyAsAnApiKeyHeader()
    {
        var http = new DefaultHttpContext();
        http.Request.Headers["x-api-key"] = "secret";

        Assert.IsTrue(ControlPlane.IsAuthorized(http, "secret"));
    }

    [TestMethod]
    public void IsAuthorized_AcceptsTheSameKeyAsABearerToken()
    {
        var http = new DefaultHttpContext();
        http.Request.Headers.Authorization = "Bearer secret";

        Assert.IsTrue(ControlPlane.IsAuthorized(http, "secret"));
    }

    [TestMethod]
    public void IsAuthorized_RejectsAMissingHeader()
        => Assert.IsFalse(ControlPlane.IsAuthorized(new DefaultHttpContext(), "secret"));

    [TestMethod]
    public void IsAuthorized_RejectsAWrongKey()
    {
        var http = new DefaultHttpContext();
        http.Request.Headers["x-api-key"] = "wrong";

        Assert.IsFalse(ControlPlane.IsAuthorized(http, "secret"));
    }

    [TestMethod]
    public void IsAuthorized_RejectsAKeyThatIsOnlyAPrefixOfTheRealOne()
    {
        var http = new DefaultHttpContext();
        http.Request.Headers["x-api-key"] = "sec";

        Assert.IsFalse(ControlPlane.IsAuthorized(http, "secret"));
    }

    [TestMethod]
    public void IsAuthorized_RejectsABearerHeaderWithoutItsScheme()
    {
        var http = new DefaultHttpContext();
        http.Request.Headers.Authorization = "secret";

        Assert.IsFalse(ControlPlane.IsAuthorized(http, "secret"));
    }

    [TestMethod]
    public async Task WriteUnauthorized_UsesTheAnthropicEnvelopeOnTheMessagesRoute()
    {
        var body = await RefusalBodyAsync("/v1/messages").ConfigureAwait(false);

        using var document = JsonDocument.Parse(body);
        Assert.AreEqual(
            "error",
            document.RootElement.GetProperty("type").GetString(),
            "An Anthropic SDK branches on the outer type discriminator; the OpenAI shape has none.");
        Assert.AreEqual(
            "authentication_error",
            document.RootElement.GetProperty("error").GetProperty("type").GetString());
    }

    [TestMethod]
    public async Task WriteUnauthorized_UsesTheOpenAiEnvelopeEverywhereElse()
    {
        var body = await RefusalBodyAsync("/v1/chat/completions").ConfigureAwait(false);

        using var document = JsonDocument.Parse(body);
        Assert.IsFalse(
            document.RootElement.TryGetProperty("type", out _),
            "The OpenAI envelope has no outer discriminator; only the Anthropic one does. That "
            + "difference is the whole reason two envelopes exist, and a proxy that got it wrong "
            + "delivered \"type\":\"None\" to Claude Code (BerriAI/litellm#16679).");
        Assert.AreEqual(
            "authentication_error",
            document.RootElement.GetProperty("error").GetProperty("type").GetString());
    }

    [TestMethod]
    public async Task WriteUnauthorized_Answers401OnBothSurfaces()
    {
        foreach (var path in new[] { "/v1/messages", "/v1/chat/completions" })
        {
            var http = new DefaultHttpContext();
            http.Request.Path = path;
            http.Response.Body = new MemoryStream();

            await ControlPlane.WriteUnauthorizedAsync(http).ConfigureAwait(false);

            Assert.AreEqual(401, http.Response.StatusCode, path);
        }
    }

    private static async Task<string> RefusalBodyAsync(string path)
    {
        var http = new DefaultHttpContext();
        http.Request.Path = path;
        using var body = new MemoryStream();
        http.Response.Body = body;

        await ControlPlane.WriteUnauthorizedAsync(http).ConfigureAwait(false);

        return System.Text.Encoding.UTF8.GetString(body.ToArray());
    }

    [TestMethod]
    [DataRow(false, "\"required\"")]
    [DataRow(true, "\"required\"")]
    [DataRow(false, "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}")]
    [DataRow(true, "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}")]
    [DataRow(false, "\"unknown\"")]
    [DataRow(true, "\"unknown\"")]
    public async Task ChatRoute_RejectsInvalidToolChoiceBeforeModelResolution(bool stream, string choice)
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-tool-choice-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(Path.Combine(root, "models"), Path.Combine(root, "runtimes"));
            var runtime = new LlamaCppRuntime(context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var scheduler = new ModelScheduler(runtime);
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, runtime, context);
            var route = ((IEndpointRouteBuilder)app).DataSources.SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>().Single(endpoint => endpoint.RoutePattern.RawText == "/v1/chat/completions");

            var json = "{\"model\":\"hf:fixture/missing:latest\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
                + "\"stream\":" + (stream ? "true" : "false") + ",\"tool_choice\":" + choice + "}";
            using var input = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            using var output = new MemoryStream();
            var http = new DefaultHttpContext { RequestServices = app.Services };
            http.Request.Method = "POST";
            http.Request.Path = "/v1/chat/completions";
            http.Request.ContentType = "application/json";
            http.Request.Body = input;
            http.Response.Body = output;
            await route.RequestDelegate!(http);

            Assert.AreEqual(400, http.Response.StatusCode);
            using var body = JsonDocument.Parse(output.ToArray());
            Assert.AreEqual("invalid_request_error", body.RootElement.GetProperty("error").GetProperty("type").GetString());
            StringAssert.Contains(body.RootElement.GetProperty("error").GetProperty("message").GetString()!, "'tool_choice'");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task ChatRoute_RejectsMediaBeforeAcquisitionWhenProfileDisablesProjector(bool stream)
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-proj-off-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(Path.Combine(root, "models"), Path.Combine(root, "runtimes"));
            var modelBytes = GgufBuilder.Model().Build();
            var modelDigest = "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(modelBytes));
            var projBytes = GgufBuilder.Model("clip").BoolValue("clip.has_vision_encoder", true).Build();
            var projDigest = "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(projBytes));
            Directory.CreateDirectory(context.Store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(context.Store.Layout.GetBlobPath(modelDigest), modelBytes);
            await File.WriteAllBytesAsync(context.Store.Layout.GetBlobPath(projDigest), projBytes);

            var reference = ModelReference.Parse("hf:fixture/vision:Q4_0");
            await context.Store.WriteAsync(reference, new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "fixture/vision",
                Revision = "rev1",
                Quantization = "Q4_0",
                PulledAt = DateTimeOffset.UtcNow,
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "vision-Q4_0.gguf", modelDigest, modelBytes.Length),
                    new ModelLayer(ModelLayerRole.Projector, "mmproj-vision.gguf", projDigest, projBytes.Length),
                ],
            });

            Directory.CreateDirectory(context.Profiles.Root);
            await File.WriteAllTextAsync(
                context.Profiles.GetPath("text-only"),
                "---\nmodel: hf:fixture/vision:Q4_0\nprojector: off\n---\n");

            var runtime = new LlamaCppRuntime(context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var scheduler = new ModelScheduler(runtime);
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, runtime, context);
            var route = ((IEndpointRouteBuilder)app).DataSources.SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>().Single(endpoint => endpoint.RoutePattern.RawText == "/v1/chat/completions");

            var json = "{\"model\":\"text-only\",\"stream\":" + (stream ? "true" : "false")
                + ",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\"}}]}]}";
            using var input = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            using var output = new MemoryStream();
            var http = new DefaultHttpContext { RequestServices = app.Services };
            http.Request.Method = "POST";
            http.Request.Path = "/v1/chat/completions";
            http.Request.ContentType = "application/json";
            http.Request.Body = input;
            http.Response.Body = output;
            await route.RequestDelegate!(http);

            Assert.AreEqual(400, http.Response.StatusCode);
            using var body = JsonDocument.Parse(output.ToArray());
            Assert.AreEqual("invalid_request_error", body.RootElement.GetProperty("error").GetProperty("type").GetString());
            StringAssert.Contains(body.RootElement.GetProperty("error").GetProperty("message").GetString()!, "projector: off");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    [DataRow("hf:owner/repo:latest", "hf:owner/repo")]
    [DataRow("hf:owner/repo", "hf:owner/repo:latest")]
    [DataRow("hf:owner/repo:latest", "hf:owner/repo:latest")]
    public async Task UnloadModelRoute_MatchesOmittedAndExplicitLatestEvenAfterStoreRemoval(
        string loadedName,
        string unloadRequestName)
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-unload-route-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(
                Path.Combine(root, "models"),
                Path.Combine(root, "runtimes"));
            var runtime = new ScriptedRuntime
            {
                Hardware = SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            };
            const string modelPath = @"C:\models\removed.gguf";
            runtime.Register(modelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));

            await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
            var loadedId = new ModelId { Name = loadedName, Digest = "sha256:" + new string('b', 64) };
            (await scheduler.AcquireAsync(loadedId, new ModelArtifacts(modelPath), new ModelLoadOptions())).Dispose();
            Assert.AreEqual(1, scheduler.Residents.Count);

            // Model is intentionally NOT present in context.Store (simulating post-removal unload).
            var llama = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, llama, context);
            var route = ((IEndpointRouteBuilder)app).DataSources
                .SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>()
                .Single(endpoint => endpoint.RoutePattern.RawText == "/models/unload");

            var json = $"{{\"model\":\"{unloadRequestName}\"}}";
            using var input = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            using var output = new MemoryStream();
            var http = new DefaultHttpContext { RequestServices = app.Services };
            http.Request.Method = "POST";
            http.Request.Path = "/models/unload";
            http.Request.ContentType = "application/json";
            http.Request.Body = input;
            http.Response.Body = output;
            await route.RequestDelegate!(http);

            Assert.AreEqual(200, http.Response.StatusCode);
            using var body = JsonDocument.Parse(output.ToArray());
            Assert.IsTrue(body.RootElement.GetProperty("unloaded").GetBoolean());
            Assert.AreEqual(0, scheduler.Residents.Count);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task UnloadModelRoute_ClientDisconnectDuringBusyLeaseCancelsHttpWaitWhileCompletingRetirement()
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-unload-abort-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(
                Path.Combine(root, "models"),
                Path.Combine(root, "runtimes"));
            var runtime = new ScriptedRuntime
            {
                Hardware = SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib),
            };
            const string modelPath = @"C:\models\busy.gguf";
            runtime.Register(modelPath, SchedulerFixtures.Model(2 * SchedulerFixtures.Gib));

            await using var scheduler = new ModelScheduler(runtime, new TestTimeProvider());
            var modelId = new ModelId { Name = "hf:owner/busy:Q4_K_M", Digest = "sha256:" + new string('c', 64) };
            var busyLease = await scheduler.AcquireAsync(modelId, new ModelArtifacts(modelPath), new ModelLoadOptions());
            var worker = runtime.Launched.Single();

            var llama = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, llama, context);
            var route = ((IEndpointRouteBuilder)app).DataSources
                .SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>()
                .Single(endpoint => endpoint.RoutePattern.RawText == "/models/unload");

            using var disconnect = new CancellationTokenSource();
            using var input = new MemoryStream(Encoding.UTF8.GetBytes("""{"model":"hf:owner/busy:Q4_K_M"}"""));
            using var output = new MemoryStream();
            var http = new DefaultHttpContext { RequestServices = app.Services, RequestAborted = disconnect.Token };
            http.Request.Method = "POST";
            http.Request.Path = "/models/unload";
            http.Request.ContentType = "application/json";
            http.Request.Body = input;
            http.Response.Body = output;

            var unloadTask = route.RequestDelegate!(http);

            // Wait deterministically until UnloadAsync has removed the resident from the registry.
            while (scheduler.Residents.Count > 0)
            {
                await Task.Yield();
            }

            // Simulate HTTP client disconnect while the worker is still serving the active lease.
            await disconnect.CancelAsync();
            await Assert.ThrowsAsync<OperationCanceledException>(async () => await unloadTask);
            Assert.IsFalse(worker.Disposed.IsCompleted, "Busy worker must not be torn down while leased.");

            // Once the active lease releases, scheduler-owned retirement completes worker teardown.
            busyLease.Dispose();
            await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.AreEqual(1, worker.DisposeCount);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void TryValidateBinding_EnforcesUnifiedHostPortApiKeyAndDynamicPortRules()
    {
        // Defaults to 127.0.0.1 loopback.
        Assert.IsTrue(ControlPlane.TryValidateBinding(null, 11922, null, allowDynamicPort: false, out var loopback, out _));
        Assert.AreEqual(IPAddress.Loopback, loopback.Address);
        Assert.AreEqual(11922, loopback.Port);
        Assert.IsFalse(loopback.IsExposed);

        // IPv6 loopback and IPv4-mapped IPv6 loopback are loopback, not exposed.
        Assert.IsTrue(ControlPlane.TryValidateBinding("[::1]", 11922, null, allowDynamicPort: false, out var ipv6Loopback, out _));
        Assert.AreEqual(IPAddress.IPv6Loopback, ipv6Loopback.Address);
        Assert.IsFalse(ipv6Loopback.IsExposed);
        Assert.IsTrue(ControlPlane.TryValidateBinding("::ffff:127.0.0.1", 11922, null, allowDynamicPort: false, out var mappedLoopback, out _));
        Assert.IsFalse(mappedLoopback.IsExposed);

        // Rejects invalid hosts and bracketed host+port trap.
        Assert.IsFalse(ControlPlane.TryValidateBinding("not-an-ip", 11922, null, allowDynamicPort: true, out _, out var badHost));
        StringAssert.Contains(badHost.Summary, "IP address");
        Assert.IsFalse(ControlPlane.TryValidateBinding("[::1]:11922", 11922, null, allowDynamicPort: true, out _, out _));

        // Port bounds: 0 allowed only when allowDynamicPort is true; negative / >65535 always rejected.
        Assert.IsTrue(ControlPlane.TryValidateBinding("127.0.0.1", 0, null, allowDynamicPort: true, out var dynamicPort, out _));
        Assert.AreEqual(0, dynamicPort.Port);
        Assert.IsFalse(ControlPlane.TryValidateBinding("127.0.0.1", 0, null, allowDynamicPort: false, out _, out var zeroService));
        StringAssert.Contains(zeroService.Summary, "out of range");
        Assert.IsFalse(ControlPlane.TryValidateBinding("127.0.0.1", -1, null, allowDynamicPort: true, out _, out _));
        Assert.IsFalse(ControlPlane.TryValidateBinding("127.0.0.1", 65536, null, allowDynamicPort: true, out _, out _));

        // Exposed listeners require a non-blank API key; whitespace keys are rejected everywhere.
        Assert.IsFalse(ControlPlane.TryValidateBinding("0.0.0.0", 11922, null, allowDynamicPort: true, out _, out var exposedNoKey));
        StringAssert.Contains(exposedNoKey.Summary, "API key");
        Assert.IsFalse(ControlPlane.TryValidateBinding("::", 11922, "   ", allowDynamicPort: true, out _, out _));
        Assert.IsFalse(ControlPlane.TryValidateBinding("127.0.0.1", 11922, "   ", allowDynamicPort: true, out _, out _));
        Assert.IsTrue(ControlPlane.TryValidateBinding("0.0.0.0", 11922, "secret", allowDynamicPort: false, out var exposedWithKey, out _));
        Assert.IsTrue(exposedWithKey.IsExposed);
        Assert.AreEqual("secret", exposedWithKey.ApiKey);
    }

    [TestMethod]
    public async Task ResolveBoundOptions_ResolvesActualEphemeralPortFromKestrelListener()
    {
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.ConfigureKestrel(kestrel => kestrel.Listen(IPAddress.Loopback, 0));
        await using var app = builder.Build();
        await app.StartAsync();

        try
        {
            var addresses = app.Services
                .GetRequiredService<IServer>()
                .Features
                .Get<IServerAddressesFeature>()!.Addresses;
            var requested = new ControlPlaneOptions(IPAddress.Loopback, 0, null);
            var bound = ControlPlane.ResolveBoundOptions(requested, addresses);

            Assert.IsGreaterThan(0, bound.Port);
            Assert.AreEqual(bound.Port, bound.ConnectableEndpoint.Port);
            Assert.AreEqual($"http://127.0.0.1:{bound.Port}", bound.Url);
        }
        finally
        {
            await app.StopAsync();
        }
    }

    [TestMethod]
    [DataRow("/v1/chat/completions", """{"model":"m","messages":[{"role":"user","content":[{"type":123}]}]}""", false)]
    [DataRow("/v1/messages", """{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":123}]}]}""", true)]
    [DataRow("/v1/responses", """{"model":"m","input":[{"role":"user","content":[{"type":123}]}]}""", false)]
    public async Task ProtocolRoutes_ReturnHttp400InProtocolSpecificEnvelopeForWronglyTypedBlocks(
        string path,
        string requestJson,
        bool expectAnthropicEnvelope)
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-bad-json-shape-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(
                Path.Combine(root, "models"),
                Path.Combine(root, "runtimes"));
            var runtime = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var scheduler = new ModelScheduler(runtime);
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, runtime, context);
            var route = ((IEndpointRouteBuilder)app).DataSources
                .SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>()
                .Single(endpoint => endpoint.RoutePattern.RawText == path);

            using var input = new MemoryStream(Encoding.UTF8.GetBytes(requestJson));
            using var output = new MemoryStream();
            var http = new DefaultHttpContext { RequestServices = app.Services };
            http.Request.Method = "POST";
            http.Request.Path = path;
            http.Request.ContentType = "application/json";
            http.Request.Body = input;
            http.Response.Body = output;

            await route.RequestDelegate!(http);

            Assert.AreEqual(400, http.Response.StatusCode);
            using var body = JsonDocument.Parse(output.ToArray());
            Assert.AreEqual(expectAnthropicEnvelope, body.RootElement.TryGetProperty("type", out var outer) && outer.GetString() == "error");
            Assert.AreEqual("invalid_request_error", body.RootElement.GetProperty("error").GetProperty("type").GetString());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task ProtocolRoutes_ServeDirectUtf8SseIncrementalNonStreamingAndDirectEmbeddings()
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-e2e-proto-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(
                Path.Combine(root, "models"),
                Path.Combine(root, "runtimes"));
            var modelBytes = GgufBuilder.Model().Build();
            var modelDigest = "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(modelBytes));
            Directory.CreateDirectory(context.Store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(context.Store.Layout.GetBlobPath(modelDigest), modelBytes);

            var reference = ModelReference.Parse("hf:fixture/e2e:Q4_0");
            await context.Store.WriteAsync(reference, new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "fixture/e2e",
                Revision = "rev1",
                Quantization = "Q4_0",
                PulledAt = DateTimeOffset.UtcNow,
                Layers = [new ModelLayer(ModelLayerRole.Model, "e2e-Q4_0.gguf", modelDigest, modelBytes.Length)],
            });

            var fakeRuntime = new StreamingRouteRuntime();
            await using var scheduler = new ModelScheduler(fakeRuntime, new TestTimeProvider());
            var llama = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });
            await using var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, llama, context);

            async Task<(int Status, string ContentType, string Body)> PostAsync(string path, string json)
            {
                var route = ((IEndpointRouteBuilder)app).DataSources
                    .SelectMany(source => source.Endpoints)
                    .OfType<RouteEndpoint>()
                    .Single(endpoint => endpoint.RoutePattern.RawText == path);
                using var input = new MemoryStream(Encoding.UTF8.GetBytes(json));
                using var output = new MemoryStream();
                var http = new DefaultHttpContext { RequestServices = app.Services };
                http.Request.Method = "POST";
                http.Request.Path = path;
                http.Request.ContentType = "application/json";
                http.Request.Body = input;
                http.Response.Body = output;
                await route.RequestDelegate!(http);
                return (http.Response.StatusCode, http.Response.ContentType ?? string.Empty, Encoding.UTF8.GetString(output.ToArray()));
            }

            // Streaming + non-streaming on all 3 generation surfaces.
            var chatStream = await PostAsync("/v1/chat/completions", """{"model":"hf:fixture/e2e:Q4_0","stream":true,"messages":[{"role":"user","content":"hi"}]}""");
            Assert.AreEqual(200, chatStream.Status);
            Assert.AreEqual("text/event-stream", chatStream.ContentType);
            StringAssert.Contains(chatStream.Body, "\"content\":\"你好\"");
            StringAssert.EndsWith(chatStream.Body, "data: [DONE]\n\n");

            var chatComplete = await PostAsync("/v1/chat/completions", """{"model":"hf:fixture/e2e:Q4_0","stream":false,"messages":[{"role":"user","content":"hi"}]}""");
            Assert.AreEqual(200, chatComplete.Status);
            using (var doc = JsonDocument.Parse(chatComplete.Body))
            {
                Assert.AreEqual("你好!", doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
            }

            var msgStream = await PostAsync("/v1/messages", """{"model":"hf:fixture/e2e:Q4_0","max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hi"}]}""");
            Assert.AreEqual(200, msgStream.Status);
            StringAssert.Contains(msgStream.Body, "\"text\":\"你好\"");
            StringAssert.EndsWith(msgStream.Body, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

            var msgComplete = await PostAsync("/v1/messages", """{"model":"hf:fixture/e2e:Q4_0","max_tokens":32,"stream":false,"messages":[{"role":"user","content":"hi"}]}""");
            Assert.AreEqual(200, msgComplete.Status);
            using (var doc = JsonDocument.Parse(msgComplete.Body))
            {
                Assert.AreEqual("你好!", doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString());
            }

            var respStream = await PostAsync("/v1/responses", """{"model":"hf:fixture/e2e:Q4_0","stream":true,"input":"hi"}""");
            Assert.AreEqual(200, respStream.Status);
            StringAssert.Contains(respStream.Body, "\"delta\":\"你好\"");
            StringAssert.Contains(respStream.Body, "event: response.completed\n");

            var respComplete = await PostAsync("/v1/responses", """{"model":"hf:fixture/e2e:Q4_0","stream":false,"input":"hi"}""");
            Assert.AreEqual(200, respComplete.Status);
            using (var doc = JsonDocument.Parse(respComplete.Body))
            {
                Assert.AreEqual("你好!", doc.RootElement.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
            }

            // Direct UTF-8 embeddings writer (base64 & float).
            var embedBase64 = await PostAsync("/v1/embeddings", """{"model":"hf:fixture/e2e:Q4_0","input":["hi"],"encoding_format":"base64"}""");
            Assert.AreEqual(200, embedBase64.Status);
            using (var doc = JsonDocument.Parse(embedBase64.Body))
            {
                Assert.AreEqual(JsonValueKind.String, doc.RootElement.GetProperty("data")[0].GetProperty("embedding").ValueKind);
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class StreamingRouteRuntime : IInferenceRuntime
    {
        public string Id => "route-test";

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default)
            => ValueTask.FromResult<HardwareProfile?>(
                SchedulerFixtures.Gpu(24 * SchedulerFixtures.Gib, totalBytes: 24 * SchedulerFixtures.Gib));

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default)
            => ValueTask.FromResult(SchedulerFixtures.Model(1 * SchedulerFixtures.Gib));

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware)
            => new(1 * SchedulerFixtures.Gib, 0, 0, 1 * SchedulerFixtures.Gib, 0, model.BlockCount);

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default)
            => ValueTask.FromResult<IInferenceWorker>(new StreamingRouteWorker(model, options));
    }

    private sealed class StreamingRouteWorker(ModelId model, ModelLoadOptions options) : IInferenceWorker
    {
        public ModelId Model => model;

        public ModelLoadOptions LoadOptions => options;

        public bool IsHealthy => true;

        public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default)
            => ValueTask.FromResult(new WorkerMetrics(
                0,
                new Dictionary<string, ulong> { ["CUDA0"] = 1 * SchedulerFixtures.Gib },
                0,
                null));

        public async IAsyncEnumerable<InferenceEvent> InferAsync(
            InferenceRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return new InferenceEvent.Started("e2e", model, DateTimeOffset.UtcNow);
            yield return new InferenceEvent.TextDelta("你好");
            yield return new InferenceEvent.TextDelta("!");
            yield return new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(4, 2));
        }

        public ValueTask<EmbeddingResult> EmbedAsync(EmbeddingRequest request, CancellationToken cancellationToken = default)
            => ValueTask.FromResult(new EmbeddingResult([new float[] { 0.5f, -0.25f }], new InferenceUsage(2, 0)));

        public ValueTask<RerankResult> RerankAsync(RerankRequest request, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    /// <summary>
    /// Builds the endpoint table the daemon would serve, without listening on a port.
    /// </summary>
    /// <remarks>
    /// The handlers are registered, never invoked, so the dependencies below only have to exist.
    /// They are pointed at a temporary directory so nothing reads the developer's own store.
    /// </remarks>
    /// <returns>Each route as "METHOD pattern", in registration order.</returns>
    private static async Task<string[]> MappedRoutesAsync()
    {
        var root = Path.Combine(Path.GetTempPath(), "rodel-routes-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);

        try
        {
            using var context = await CommandContext
                .CreateAsync(Path.Combine(root, "models"), Path.Combine(root, "runtimes"))
                .ConfigureAwait(false);

            var runtime = new LlamaCppRuntime(
                context.Payloads,
                new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.LlamaCppPayloads });

            await using var scheduler = new ModelScheduler(runtime);

            var app = WebApplication.CreateSlimBuilder().Build();
            ControlPlane.MapRoutes(app, scheduler, runtime, context);

            return [.. ((IEndpointRouteBuilder)app).DataSources
                .SelectMany(source => source.Endpoints)
                .OfType<RouteEndpoint>()
                .Select(endpoint => string.Join(
                    ',',
                    endpoint.Metadata.GetMetadata<HttpMethodMetadata>()?.HttpMethods ?? ["?"])
                    + " "
                    + endpoint.RoutePattern.RawText)];
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
