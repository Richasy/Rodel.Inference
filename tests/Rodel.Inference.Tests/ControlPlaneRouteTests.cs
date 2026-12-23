// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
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
