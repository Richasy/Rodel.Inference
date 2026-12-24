// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;
using System.CommandLine;
using System.Net;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class AttachedRunTests
{
    private const string TestModel = "hf:org/qwen-test:Q4_0";

    // ---- AttachedRun discovery & single lookup -------------------------------------------------

    [TestMethod]
    public async Task DiscoverAsync_AcquiresChatClientOnceWithoutListingModels()
    {
        var requests = new List<string>();
        using var handler = new StubHttpMessageHandler(request =>
        {
            requests.Add($"{request.Method} {request.RequestUri!.AbsolutePath}");
            return request.RequestUri.AbsolutePath switch
            {
                "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference","version":"1.0"}"""),
                "/v1/models/hf%3Aorg/qwen-test%3AQ4_0" => JsonResponse(HttpStatusCode.OK, """{"id":"hf:org/qwen-test:Q4_0","object":"model","owned_by":"local"}"""),
                _ => new HttpResponseMessage(HttpStatusCode.NotFound),
            };
        });
        using var http = new HttpClient(handler);

        var options = new InferenceEngineOptions
        {
            Endpoint = new Uri("http://127.0.0.1:11922"),
            HttpClient = http,
        };

        await using var discovery = await AttachedRun.DiscoverAsync(TestModel, options, CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.Attached, discovery.Status);
        Assert.IsNotNull(discovery.ChatClient);
        Assert.IsNotNull(discovery.Engine);
        Assert.AreEqual(new Uri("http://127.0.0.1:11922/"), discovery.Endpoint);

        // Must never hit the full model catalog endpoint, and must look up the single model once.
        Assert.IsFalse(requests.Contains("GET /v1/models"), string.Join(", ", requests));
        Assert.AreEqual(1, requests.Count(r => r.StartsWith("GET /v1/models/", StringComparison.Ordinal)));
    }

    [TestMethod]
    public async Task DiscoverAsync_AuthRejectionOnHealth_FailsWithoutFallback()
    {
        using var handler = new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.Unauthorized));
        using var http = new HttpClient(handler);

        var options = new InferenceEngineOptions
        {
            Endpoint = new Uri("http://127.0.0.1:11922"),
            HttpClient = http,
        };

        await using var discovery = await AttachedRun.DiscoverAsync(TestModel, options, CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.Failed, discovery.Status);
        StringAssert.Contains(discovery.FailureMessage, "authentication");
    }

    [TestMethod]
    public async Task DiscoverAsync_AuthRejectionOnModelLookup_FailsAndDisposesEngine()
    {
        var session = new TrackingSession(
            new Uri("http://127.0.0.1:11922/"),
            ensureAvailable: (_, _, _) => ValueTask.FromException(
                new ModelLoadException(new InferenceError(InferenceErrorKind.Unauthorized, "Invalid API key."))));
        var resolution = new ModeResolution(
            InferenceMode.Client,
            new ResolvedEndpoint(new Uri("http://127.0.0.1:11922/"), EndpointOrigin.Default, "default"),
            "attached");

        await using var discovery = await AttachedRun.DiscoverCoreAsync(
            TestModel,
            _ => Task.FromResult(new InferenceEngine(session, resolution)),
            CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.Failed, discovery.Status);
        Assert.IsTrue(session.Disposed, "Engine must be disposed on auth failure before ownership transfer.");
        StringAssert.Contains(discovery.FailureMessage, "Invalid API key");
    }

    [TestMethod]
    public async Task DiscoverAsync_ExplicitEndpointFailure_NeverFallsBackToPrivate()
    {
        using var unreachableHandler = new StubHttpMessageHandler(_ => throw new HttpRequestException("connection refused"));
        using var unreachableHttp = new HttpClient(unreachableHandler);

        await using var unreachable = await AttachedRun.DiscoverAsync(
            TestModel,
            new InferenceEngineOptions { Endpoint = new Uri("http://127.0.0.1:19999"), HttpClient = unreachableHttp },
            CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.Failed, unreachable.Status);

        using var missingModelHandler = new StubHttpMessageHandler(request => request.RequestUri!.AbsolutePath switch
        {
            "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
            _ => JsonResponse(HttpStatusCode.NotFound, """{"error":{"type":"not_found_error","message":"model missing"}}"""),
        });
        using var missingModelHttp = new HttpClient(missingModelHandler);

        await using var missing = await AttachedRun.DiscoverAsync(
            TestModel,
            new InferenceEngineOptions { Endpoint = new Uri("http://127.0.0.1:19999"), HttpClient = missingModelHttp },
            CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.Failed, missing.Status);
    }

    [TestMethod]
    public async Task DiscoverCoreAsync_NonExplicitServiceMissingModel_PreservesEndpointForPlacementExplanation()
    {
        var endpoint = new Uri("http://127.0.0.1:11922/");
        var session = new TrackingSession(
            endpoint,
            ensureAvailable: (_, _, _) => ValueTask.FromException(
                new ModelLoadException(new InferenceError(InferenceErrorKind.ModelNotFound, "Not served."))));
        var resolution = new ModeResolution(
            InferenceMode.Client,
            new ResolvedEndpoint(endpoint, EndpointOrigin.DaemonRegistration, "daemon.json"),
            "attached");

        await using var discovery = await AttachedRun.DiscoverCoreAsync(
            TestModel,
            _ => Task.FromResult(new InferenceEngine(session, resolution)),
            CancellationToken.None);

        Assert.AreEqual(AttachedDiscoveryStatus.ServiceDoesNotServeModel, discovery.Status);
        Assert.AreEqual(endpoint, discovery.Endpoint);
        Assert.IsTrue(session.Disposed);

        var placement = RunPlacementPolicy.Decide(
            local: false,
            contextLength: null,
            gpuLayers: null,
            discovery.Endpoint,
            serviceHasModel: false);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "does not serve this model");
        StringAssert.Contains(placement.Explanation, "127.0.0.1:11922");
    }

    [TestMethod]
    public async Task DiscoverCoreAsync_DisposesEngineWhenCancelledDuringModelLookup()
    {
        using var cts = new CancellationTokenSource();
        var session = new TrackingSession(
            new Uri("http://127.0.0.1:11922/"),
            ensureAvailable: (_, _, token) =>
            {
                cts.Cancel();
                token.ThrowIfCancellationRequested();
                return ValueTask.CompletedTask;
            });
        var resolution = new ModeResolution(
            InferenceMode.Client,
            new ResolvedEndpoint(new Uri("http://127.0.0.1:11922/"), EndpointOrigin.Default, "default"),
            "attached");

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(() =>
            AttachedRun.DiscoverCoreAsync(
                TestModel,
                _ => Task.FromResult(new InferenceEngine(session, resolution)),
                cts.Token));

        Assert.IsTrue(session.Disposed, "Engine must be disposed before propagating cancellation.");
    }

    // ---- RunCommand attached ordering & zero local prep ----------------------------------------

    [TestMethod]
    public async Task RunCommand_AttachedRun_PerformsZeroLocalPrepWritableChecksOrProbes()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "rin-attached-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);

        try
        {
            var requests = new List<string>();
            string? psAuthHeader = null;

            using var handler = new StubHttpMessageHandler(request =>
            {
                requests.Add($"{request.Method} {request.RequestUri!.AbsolutePath}");
                if (request.RequestUri.AbsolutePath == "/ps")
                {
                    psAuthHeader = request.Headers.Authorization?.ToString();
                    return JsonResponse(HttpStatusCode.OK, """{"models":[]}""");
                }

                return request.RequestUri.AbsolutePath switch
                {
                    "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference","version":"1.0"}"""),
                    "/v1/models/hf%3Aorg/qwen-test%3AQ4_0" => JsonResponse(HttpStatusCode.OK, """{"id":"hf:org/qwen-test:Q4_0","object":"model","owned_by":"local"}"""),
                    "/v1/chat/completions" => SseResponse(
                        """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello attached!"},"finish_reason":null}]}"""
                        + "\n\n"
                        + """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"""
                        + "\n\n"
                        + "data: [DONE]\n\n"),
                    _ => new HttpResponseMessage(HttpStatusCode.NotFound),
                };
            });
            using var http = new HttpClient(handler);

            var checkWritableCalls = 0;
            var acquireCalls = 0;
            var createRuntimesCalls = 0;
            using var output = new StringWriter();

            var env = new RunCommandEnvironment
            {
                Output = output,
                Interactive = false,
                DiscoverServiceAsync = (servedAs, token) =>
                    AttachedRun.DiscoverAsync(
                        servedAs,
                        new InferenceEngineOptions
                        {
                            Endpoint = new Uri("http://127.0.0.1:11922"),
                            ApiKey = "secret-key",
                            HttpClient = http,
                        },
                        token),
                ShowResidencyAsync = (reporter, endpoint, model, apiKey, token) =>
                    AttachedRun.ShowResidencyAsync(reporter, endpoint, model, apiKey, http, token),
                CheckWritable = _ =>
                {
                    checkWritableCalls++;
                    return "read-only filesystem";
                },
                AcquireModelAsync = (_, _, _, _) =>
                {
                    acquireCalls++;
                    throw new InvalidOperationException("Attached run must not acquire locally.");
                },
                CreateRuntimes = _ =>
                {
                    createRuntimesCalls++;
                    throw new InvalidOperationException("Attached run must not create runtimes when artifacts are absent locally.");
                },
                GetApiKey = () => "secret-key",
            };

            var exitCode = await RunCommand.ExecuteCoreAsync(
                TestModel,
                contextLength: null,
                gpuLayers: null,
                prompt: "Hi",
                local: false,
                ThinkingDisplay.Never,
                modelsDirectory: Path.Combine(tempRoot, "missing-readonly-models"),
                env,
                CancellationToken.None);

            Assert.AreEqual(0, exitCode, output.ToString());
            Assert.AreEqual(0, checkWritableCalls);
            Assert.AreEqual(0, acquireCalls);
            Assert.AreEqual(0, createRuntimesCalls);
            Assert.AreEqual("Bearer secret-key", psAuthHeader);
            Assert.IsFalse(requests.Contains("GET /v1/models"), string.Join(", ", requests));
            Assert.AreEqual(1, requests.Count(r => r == "GET /v1/models/hf%3Aorg/qwen-test%3AQ4_0"));
            StringAssert.Contains(output.ToString(), "Hello attached!");
            StringAssert.Contains(output.ToString(), "attached");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [TestMethod]
    public async Task RunCommand_AttachedRun_ShowsLocalFitInfoWhenArtifactsAlreadyPresentLocally()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "rin-attached-local-fit-" + Guid.NewGuid().ToString("N"));
        var modelsDir = Path.Combine(tempRoot, "models");
        Directory.CreateDirectory(modelsDir);

        try
        {
            var store = new ModelStore(modelsDir);
            var digest = "sha256:" + new string('a', 64);
            Directory.CreateDirectory(store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(digest), [1, 2, 3, 4]);
            await store.WriteAsync(
                ModelReference.Parse(TestModel),
                new ModelManifest
                {
                    Source = ModelSourceId.HuggingFace,
                    Repository = "org/qwen-test",
                    Revision = "rev1",
                    Quantization = "Q4_0",
                    PulledAt = DateTimeOffset.UnixEpoch,
                    Layers = [new ModelLayer(ModelLayerRole.Model, "qwen-test-Q4_0.gguf", digest, 4)],
                });

            using var handler = new StubHttpMessageHandler(request => request.RequestUri!.AbsolutePath switch
            {
                "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
                "/v1/models/hf%3Aorg/qwen-test%3AQ4_0" => JsonResponse(HttpStatusCode.OK, """{"id":"hf:org/qwen-test:Q4_0","object":"model","owned_by":"local"}"""),
                "/ps" => JsonResponse(HttpStatusCode.OK, """{"models":[]}"""),
                "/v1/chat/completions" => SseResponse(
                    """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{"role":"assistant","content":"Done"},"finish_reason":null}]}"""
                    + "\n\n"
                    + """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"""
                    + "\n\n"
                    + "data: [DONE]\n\n"),
                _ => new HttpResponseMessage(HttpStatusCode.NotFound),
            });
            using var http = new HttpClient(handler);

            var fakeRuntime = new FakeInspectRuntime();
            var acquireCalls = 0;
            var checkWritableCalls = 0;
            using var output = new StringWriter();

            var env = new RunCommandEnvironment
            {
                Output = output,
                Interactive = false,
                DiscoverServiceAsync = (servedAs, token) =>
                    AttachedRun.DiscoverAsync(
                        servedAs,
                        new InferenceEngineOptions { Endpoint = new Uri("http://127.0.0.1:11922"), HttpClient = http },
                        token),
                ShowResidencyAsync = (reporter, endpoint, model, apiKey, token) =>
                    AttachedRun.ShowResidencyAsync(reporter, endpoint, model, apiKey, http, token),
                CheckWritable = _ =>
                {
                    checkWritableCalls++;
                    return null;
                },
                AcquireModelAsync = (_, _, _, _) =>
                {
                    acquireCalls++;
                    throw new InvalidOperationException("Attached run must not acquire locally.");
                },
                CreateRuntimes = _ => new Dictionary<ModelArtifactFormat, IInferenceRuntime>
                {
                    [ModelArtifactFormat.Gguf] = fakeRuntime,
                },
                GetApiKey = () => null,
            };

            var exitCode = await RunCommand.ExecuteCoreAsync(
                TestModel,
                contextLength: null,
                gpuLayers: null,
                prompt: "Hi",
                local: false,
                ThinkingDisplay.Never,
                modelsDirectory: modelsDir,
                env,
                CancellationToken.None);

            Assert.AreEqual(0, exitCode, output.ToString());
            Assert.AreEqual(0, acquireCalls);
            Assert.AreEqual(0, checkWritableCalls);
            Assert.AreEqual(1, fakeRuntime.InspectCalls);
            Assert.AreEqual(0, fakeRuntime.StartWorkerCalls, "Attached run must never launch a local worker.");
            StringAssert.Contains(output.ToString(), "Plan");
            StringAssert.Contains(output.ToString(), "Done");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [TestMethod]
    public async Task RunCommand_AuthFailure_ExitsNonZeroWithoutFallingBackToPrivate()
    {
        var acquireCalls = 0;
        var checkWritableCalls = 0;
        using var output = new StringWriter();

        var env = new RunCommandEnvironment
        {
            Output = output,
            Interactive = false,
            DiscoverServiceAsync = (_, _) => Task.FromResult(AttachedDiscovery.Failed("rejected authentication")),
            ShowResidencyAsync = (_, _, _, _, _) => Task.CompletedTask,
            CheckWritable = _ =>
            {
                checkWritableCalls++;
                return null;
            },
            AcquireModelAsync = (_, _, _, _) =>
            {
                acquireCalls++;
                return Task.FromResult<AcquiredModel?>(null);
            },
            CreateRuntimes = _ => throw new InvalidOperationException("Must not construct runtimes."),
            GetApiKey = () => null,
        };

        var exitCode = await RunCommand.ExecuteCoreAsync(
            TestModel,
            contextLength: null,
            gpuLayers: null,
            prompt: "Hi",
            local: false,
            ThinkingDisplay.Never,
            modelsDirectory: null,
            env,
            CancellationToken.None);

        Assert.AreEqual(1, exitCode);
        Assert.AreEqual(0, checkWritableCalls);
        Assert.AreEqual(0, acquireCalls);
        StringAssert.Contains(output.ToString(), "rejected authentication");
    }

    [TestMethod]
    public async Task RunCommand_ExplicitLocalOrPinnedOptions_SkipServiceDiscovery()
    {
        foreach (var (local, ctx, layers) in new (bool, int?, int?)[]
        {
            (true, null, null),
            (false, 4096, null),
            (false, null, 0),
        })
        {
            var discoverCalls = 0;
            using var output = new StringWriter();

            var env = new RunCommandEnvironment
            {
                Output = output,
                Interactive = false,
                DiscoverServiceAsync = (_, _) =>
                {
                    discoverCalls++;
                    return Task.FromResult(AttachedDiscovery.NoService());
                },
                ShowResidencyAsync = (_, _, _, _, _) => Task.CompletedTask,
                CheckWritable = _ => "stop after placement check",
                AcquireModelAsync = (_, _, _, _) => Task.FromResult<AcquiredModel?>(null),
                CreateRuntimes = _ => new Dictionary<ModelArtifactFormat, IInferenceRuntime>(),
                GetApiKey = () => null,
            };

            var exitCode = await RunCommand.ExecuteCoreAsync(
                TestModel,
                ctx,
                layers,
                prompt: "Hi",
                local,
                ThinkingDisplay.Never,
                modelsDirectory: null,
                env,
                CancellationToken.None);

            Assert.AreEqual(1, exitCode);
            Assert.AreEqual(0, discoverCalls, $"Discovery must be skipped for local={local}, ctx={ctx}, layers={layers}.");
        }
    }

    [TestMethod]
    public async Task RunCommand_ServiceDoesNotServeModel_PrintsModelNotServedPlacementExplanation()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "rin-not-served-" + Guid.NewGuid().ToString("N"));
        var modelsDir = Path.Combine(tempRoot, "models");
        Directory.CreateDirectory(modelsDir);

        try
        {
            var store = new ModelStore(modelsDir);
            var digest = "sha256:" + new string('b', 64);
            Directory.CreateDirectory(store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(digest), [1, 2, 3, 4]);
            var manifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/qwen-test",
                Revision = "rev1",
                Quantization = "Q4_0",
                PulledAt = DateTimeOffset.UnixEpoch,
                Layers = [new ModelLayer(ModelLayerRole.Model, "qwen-test-Q4_0.gguf", digest, 4)],
            };
            await store.WriteAsync(ModelReference.Parse(TestModel), manifest);

            var fakeRuntime = new FakePrivateRuntime();
            using var output = new StringWriter();
            var serviceEndpoint = new Uri("http://127.0.0.1:11922/");

            var env = new RunCommandEnvironment
            {
                Output = output,
                Interactive = false,
                DiscoverServiceAsync = (_, _) => Task.FromResult(AttachedDiscovery.ServiceDoesNotServeModel(serviceEndpoint)),
                ShowResidencyAsync = (_, _, _, _, _) => Task.CompletedTask,
                CheckWritable = _ => null,
                AcquireModelAsync = (ctx, _, _, _) =>
                {
                    var artifacts = ModelAcquisition.Artifacts(ctx, manifest);
                    return Task.FromResult<AcquiredModel?>(new AcquiredModel(
                        manifest,
                        artifacts.ModelPath,
                        artifacts.ProjectorPath,
                        WasAlreadyStored: true));
                },
                CreateRuntimes = _ => new Dictionary<ModelArtifactFormat, IInferenceRuntime>
                {
                    [ModelArtifactFormat.Gguf] = fakeRuntime,
                },
                GetApiKey = () => null,
            };

            var exitCode = await RunCommand.ExecuteCoreAsync(
                TestModel,
                contextLength: null,
                gpuLayers: null,
                prompt: "Hi",
                local: false,
                ThinkingDisplay.Never,
                modelsDirectory: modelsDir,
                env,
                CancellationToken.None);

            Assert.AreEqual(0, exitCode, output.ToString());
            var normalizedOutput = System.Text.RegularExpressions.Regex.Replace(output.ToString(), @"\s+", " ");
            StringAssert.Contains(normalizedOutput, "private");
            StringAssert.Contains(normalizedOutput, "does not serve this model");
            StringAssert.Contains(normalizedOutput, "127.0.0.1:11922");
            StringAssert.Contains(normalizedOutput, "Private answer");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    // ---- Residency auth & IPv6 -----------------------------------------------------------------

    [TestMethod]
    public async Task ShowResidencyAsync_ForwardsAuthHeaderAndNormalizesIpv6Endpoint()
    {
        Uri? requestedUri = null;
        string? authHeader = null;

        using var handler = new StubHttpMessageHandler(request =>
        {
            requestedUri = request.RequestUri;
            authHeader = request.Headers.Authorization?.ToString();
            return JsonResponse(
                HttpStatusCode.OK,
                """{"models":[{"model":"hf:org/qwen-test:Q4_0","device_memory_bytes":{"CUDA0":1048576}}]}""");
        });
        using var http = new HttpClient(handler);
        using var output = new StringWriter();
        var reporter = new ConsoleReporter(output, interactive: false);

        await AttachedRun.ShowResidencyAsync(
            reporter,
            new Uri("http://[::]:11922"),
            TestModel,
            "my-token",
            http,
            CancellationToken.None);

        Assert.AreEqual(new Uri("http://[::1]:11922/ps"), requestedUri);
        Assert.AreEqual("Bearer my-token", authHeader);
        StringAssert.Contains(output.ToString(), "CUDA0 holds 1 MB in the service");
    }

    // ---- PsCommand endpoint resolution, IPv6, custom port & health probe -----------------------

    [TestMethod]
    public async Task PsCommand_ResolvesIpv6CustomRegisteredPortAndExplicitOverrides()
    {
        var noEnv = new Func<string, string?>(_ => null);
        var noReg = new Func<CancellationToken, ValueTask<Uri?>>(_ => ValueTask.FromResult<Uri?>(null));
        var customReg = new Func<CancellationToken, ValueTask<Uri?>>(_ => ValueTask.FromResult<Uri?>(new Uri("http://127.0.0.1:19876/")));

        // Plain `rin ps` honors custom port recorded in daemon.json.
        var (fromReg, regErr) = await PsCommand.ResolveEndpointAsync(null, null, noEnv, customReg, CancellationToken.None);
        Assert.IsNull(regErr);
        Assert.AreEqual(new Uri("http://127.0.0.1:19876/"), fromReg);

        // Explicit `--port` overrides daemon.json.
        var (explicitPort, portErr) = await PsCommand.ResolveEndpointAsync(null, 11922, noEnv, customReg, CancellationToken.None);
        Assert.IsNull(portErr);
        Assert.AreEqual(new Uri("http://127.0.0.1:11922/"), explicitPort);

        // IPv6 bare, bracketed, and unspecified addresses format with valid brackets.
        var (ipv6Bare, ipv6BareErr) = await PsCommand.ResolveEndpointAsync("::1", 11922, noEnv, noReg, CancellationToken.None);
        Assert.IsNull(ipv6BareErr);
        Assert.AreEqual(new Uri("http://[::1]:11922/"), ipv6Bare);

        var (ipv6Bracket, ipv6BracketErr) = await PsCommand.ResolveEndpointAsync("[::1]", 9999, noEnv, noReg, CancellationToken.None);
        Assert.IsNull(ipv6BracketErr);
        Assert.AreEqual(new Uri("http://[::1]:9999/"), ipv6Bracket);

        var (ipv6Any, ipv6AnyErr) = await PsCommand.ResolveEndpointAsync("::", 9999, noEnv, noReg, CancellationToken.None);
        Assert.IsNull(ipv6AnyErr);
        Assert.AreEqual(new Uri("http://[::1]:9999/"), ipv6Any);

        var (ipv4Any, ipv4AnyErr) = await PsCommand.ResolveEndpointAsync("0.0.0.0", 9999, noEnv, noReg, CancellationToken.None);
        Assert.IsNull(ipv4AnyErr);
        Assert.AreEqual(new Uri("http://127.0.0.1:9999/"), ipv4Any);

        // RODEL_INFERENCE_ENDPOINT outranks daemon.json when CLI flags are omitted.
        var (fromEnv, envErr) = await PsCommand.ResolveEndpointAsync(
            null,
            null,
            name => name == InferenceEngineOptions.EndpointVariable ? "http://[::1]:14444" : null,
            customReg,
            CancellationToken.None);
        Assert.IsNull(envErr);
        Assert.AreEqual(new Uri("http://[::1]:14444/"), fromEnv);
    }

    [TestMethod]
    public void PsCommand_ReadExplicitPort_DistinguishesDefaultFromExplicit()
    {
        var ps = CommandLineBuilder.BuildPsCommand(CancellationToken.None);
        var portOption = ps.Options.OfType<Option<int>>().Single(o => o.Name == "--port");

        var implicitResult = ps.Parse([]);
        var explicitCustom = ps.Parse(["--port", "9999"]);
        var explicitDefault = ps.Parse(["--port", "11922"]);

        Assert.IsNull(CommandLineBuilder.ReadExplicitPort(implicitResult, portOption));
        Assert.AreEqual(9999, CommandLineBuilder.ReadExplicitPort(explicitCustom, portOption));
        Assert.AreEqual(11922, CommandLineBuilder.ReadExplicitPort(explicitDefault, portOption));
    }

    [TestMethod]
    public async Task PsCommand_ExecuteCoreAsync_QueriesCustomPortIpv6AndDistinguishesForeignAndAuth()
    {
        var noEnv = new Func<string, string?>(_ => null);
        var customIpv6Reg = new Func<CancellationToken, ValueTask<Uri?>>(_ =>
            ValueTask.FromResult<Uri?>(new Uri("http://[::1]:18888/")));

        // 1. Healthy Rodel.Inference daemon on registered IPv6 custom port with API key.
        var seenAuth = new List<string?>();
        using var healthyHandler = new StubHttpMessageHandler(request =>
        {
            seenAuth.Add(request.Headers.Authorization?.ToString());
            Assert.AreEqual("[::1]", request.RequestUri!.Host);
            Assert.AreEqual(18888, request.RequestUri.Port);
            return request.RequestUri.AbsolutePath switch
            {
                "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
                "/ps" => JsonResponse(HttpStatusCode.OK, """{"models":[]}"""),
                _ => new HttpResponseMessage(HttpStatusCode.NotFound),
            };
        });
        using var healthyHttp = new HttpClient(healthyHandler);
        using var healthyOutput = new StringWriter();

        var healthyExit = await PsCommand.ExecuteCoreAsync(
            host: null,
            explicitPort: null,
            apiKey: "tok",
            noEnv,
            customIpv6Reg,
            healthyHttp,
            new ConsoleReporter(healthyOutput, interactive: false),
            CancellationToken.None);

        Assert.AreEqual(0, healthyExit, healthyOutput.ToString());
        Assert.AreEqual(2, seenAuth.Count);
        Assert.IsTrue(seenAuth.All(h => h == "Bearer tok"));
        StringAssert.Contains(healthyOutput.ToString(), "nothing");

        // 2. Foreign service returning 200 with non-Rodel JSON is rejected.
        using var foreignHandler = new StubHttpMessageHandler(_ =>
            JsonResponse(HttpStatusCode.OK, """{"service":"some-other-server"}"""));
        using var foreignHttp = new HttpClient(foreignHandler);
        using var foreignOutput = new StringWriter();

        var foreignExit = await PsCommand.ExecuteCoreAsync(
            host: "::1",
            explicitPort: 18888,
            apiKey: null,
            noEnv,
            customIpv6Reg,
            foreignHttp,
            new ConsoleReporter(foreignOutput, interactive: false),
            CancellationToken.None);

        Assert.AreEqual(1, foreignExit);
        StringAssert.Contains(foreignOutput.ToString(), "not a Rodel.Inference daemon");

        // 3. Unauthorized daemon reports auth failure clearly.
        using var authHandler = new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.Unauthorized));
        using var authHttp = new HttpClient(authHandler);
        using var authOutput = new StringWriter();

        var authExit = await PsCommand.ExecuteCoreAsync(
            host: "127.0.0.1",
            explicitPort: 18888,
            apiKey: null,
            noEnv,
            customIpv6Reg,
            authHttp,
            new ConsoleReporter(authOutput, interactive: false),
            CancellationToken.None);

        Assert.AreEqual(1, authExit);
        StringAssert.Contains(authOutput.ToString(), "rejected authentication");
    }

    [TestMethod]
    [DataRow("{}")]
    [DataRow("""{"models":null}""")]
    [DataRow("""{"models":[null]}""")]
    [DataRow("""{"models":[{}]}""")]
    [DataRow("""{"models":[{"model":"\uD800"}]}""")]
    [DataRow("""{"models":[{"model":"hf:org/m:Q4_0","digest":"\uDC00"}]}""")]
    [DataRow("""{"models":[{"model":"hf:org/m:Q4_0","device_memory_bytes":{"\uD800":1024}}]}""")]
    public async Task PsCommand_AndAttachedRun_RejectInvalidResidencyPayloadsNeverEmptyOrThrowing(string invalidPsJson)
    {
        var noEnv = new Func<string, string?>(_ => null);
        var noReg = new Func<CancellationToken, ValueTask<Uri?>>(_ => ValueTask.FromResult<Uri?>(null));

        using var handler = new StubHttpMessageHandler(request => request.RequestUri!.AbsolutePath switch
        {
            "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
            "/ps" => JsonResponse(HttpStatusCode.OK, invalidPsJson),
            _ => new HttpResponseMessage(HttpStatusCode.NotFound),
        });
        using var http = new HttpClient(handler);

        using var psOutput = new StringWriter();
        var psExit = await PsCommand.ExecuteCoreAsync(
            host: "127.0.0.1",
            explicitPort: 11922,
            apiKey: null,
            noEnv,
            noReg,
            http,
            new ConsoleReporter(psOutput, interactive: false),
            TimeProvider.System,
            PsCommand.RequestTimeout,
            CancellationToken.None);

        Assert.AreEqual(1, psExit, $"Invalid /ps payload '{invalidPsJson}' must fail rather than report empty.");
        Assert.IsFalse(psOutput.ToString().Contains("nothing", StringComparison.OrdinalIgnoreCase));

        using var attachedOutput = new StringWriter();
        await AttachedRun.ShowResidencyAsync(
            new ConsoleReporter(attachedOutput, interactive: false),
            new Uri("http://127.0.0.1:11922/"),
            TestModel,
            apiKey: null,
            http,
            TimeProvider.System,
            PsCommand.RequestTimeout,
            CancellationToken.None);

        StringAssert.Contains(attachedOutput.ToString(), "did not report its residency");
        Assert.IsFalse(attachedOutput.ToString().Contains("not loaded yet", StringComparison.OrdinalIgnoreCase));
    }

    [TestMethod]
    public async Task PsCommand_AndAttachedRun_EnforceOverallDeadlineWhenResidencyBodyStallsAfterHeaders()
    {
        var time = new TrayTestTimeProvider();
        var psBodyStarted = new SemaphoreSlim(0);
        var noEnv = new Func<string, string?>(_ => null);
        var noReg = new Func<CancellationToken, ValueTask<Uri?>>(_ => ValueTask.FromResult<Uri?>(null));

        using var psHandler = new StubHttpMessageHandler(request => request.RequestUri!.AbsolutePath switch
        {
            "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
            "/ps" => new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StreamContent(new StallingBodyStream(psBodyStarted)),
            },
            _ => new HttpResponseMessage(HttpStatusCode.NotFound),
        });
        using var psHttp = new HttpClient(psHandler);
        using var psOutput = new StringWriter();

        var psTask = PsCommand.ExecuteCoreAsync(
            host: "127.0.0.1",
            explicitPort: 11922,
            apiKey: null,
            noEnv,
            noReg,
            psHttp,
            new ConsoleReporter(psOutput, interactive: false),
            time,
            TimeSpan.FromSeconds(2),
            CancellationToken.None);

        Assert.IsTrue(await psBodyStarted.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsFalse(psTask.IsCompleted);

        time.Advance(TimeSpan.FromSeconds(2));
        var psExit = await psTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.AreEqual(1, psExit);
        StringAssert.Contains(psOutput.ToString(), "Timed out");

        // Verify AttachedRun.ShowResidencyAsync also enforces the deadline on a stalled body.
        var attachedBodyStarted = new SemaphoreSlim(0);
        using var attachedHandler = new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StreamContent(new StallingBodyStream(attachedBodyStarted)),
        });
        using var attachedHttp = new HttpClient(attachedHandler);
        using var attachedOutput = new StringWriter();

        var attachedTask = AttachedRun.ShowResidencyAsync(
            new ConsoleReporter(attachedOutput, interactive: false),
            new Uri("http://127.0.0.1:11922/"),
            TestModel,
            apiKey: null,
            attachedHttp,
            time,
            TimeSpan.FromSeconds(2),
            CancellationToken.None);

        Assert.IsTrue(await attachedBodyStarted.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.IsFalse(attachedTask.IsCompleted);

        time.Advance(TimeSpan.FromSeconds(2));
        await attachedTask.WaitAsync(TimeSpan.FromSeconds(5));
        StringAssert.Contains(attachedOutput.ToString(), "did not report its residency");
    }

    [TestMethod]
    public async Task RunCommand_AttachedRun_CorruptLocalManifestDoesNotAbortAttachedRun()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "rin-attached-corrupt-" + Guid.NewGuid().ToString("N"));
        var modelsDir = Path.Combine(tempRoot, "models");
        Directory.CreateDirectory(modelsDir);

        try
        {
            var store = new ModelStore(modelsDir);
            var manifestPath = store.GetManifestPath(ModelReference.Parse(TestModel));
            Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
            await File.WriteAllTextAsync(manifestPath, "{not valid json");

            using var handler = CreateSimpleAttachedHandler("Attached ok despite corrupt manifest!");
            using var http = new HttpClient(handler);
            using var output = new StringWriter();

            var env = CreateAttachedEnvironment(http, output, createRuntimes: _ =>
                throw new InvalidOperationException("Corrupt manifest must skip runtime creation."));

            var exitCode = await RunCommand.ExecuteCoreAsync(
                TestModel,
                contextLength: null,
                gpuLayers: null,
                prompt: "Hi",
                local: false,
                ThinkingDisplay.Never,
                modelsDirectory: modelsDir,
                env,
                CancellationToken.None);

            Assert.AreEqual(0, exitCode, output.ToString());
            StringAssert.Contains(output.ToString(), "Attached ok despite corrupt manifest!");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [TestMethod]
    public async Task RunCommand_AttachedRun_InvalidUnicodeSurrogateInPsResponseDoesNotAbortRun()
    {
        using var handler = new StubHttpMessageHandler(request => request.RequestUri!.AbsolutePath switch
        {
            "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
            "/v1/models/hf%3Aorg/qwen-test%3AQ4_0" => JsonResponse(HttpStatusCode.OK, """{"id":"hf:org/qwen-test:Q4_0","object":"model","owned_by":"local"}"""),
            "/ps" => JsonResponse(HttpStatusCode.OK, """{"models":[{"model":"\uD800"}]}"""),
            "/v1/chat/completions" => SseResponse(
                """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{"role":"assistant","content":"Survived surrogate /ps!"},"finish_reason":null}]}"""
                + "\n\n"
                + """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"""
                + "\n\n"
                + "data: [DONE]\n\n"),
            _ => new HttpResponseMessage(HttpStatusCode.NotFound),
        });
        using var http = new HttpClient(handler);
        using var output = new StringWriter();

        var env = CreateAttachedEnvironment(http, output, createRuntimes: _ =>
            throw new InvalidOperationException("No local model exists."));

        var exitCode = await RunCommand.ExecuteCoreAsync(
            TestModel,
            contextLength: null,
            gpuLayers: null,
            prompt: "Hi",
            local: false,
            ThinkingDisplay.Never,
            modelsDirectory: null,
            env,
            CancellationToken.None);

        Assert.AreEqual(0, exitCode, output.ToString());
        StringAssert.Contains(output.ToString(), "did not report its residency");
        StringAssert.Contains(output.ToString(), "Survived surrogate /ps!");
    }

    [TestMethod]
    public async Task RunCommand_AttachedRun_UnmaterializedSplitAndUnsupportedLocalOnnxProviderDoNotWriteOrAbort()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "rin-attached-ro-" + Guid.NewGuid().ToString("N"));
        var splitModelsDir = Path.Combine(tempRoot, "split-models");
        var onnxModelsDir = Path.Combine(tempRoot, "onnx-models");
        Directory.CreateDirectory(splitModelsDir);
        Directory.CreateDirectory(onnxModelsDir);

        try
        {
            // 1. Unmaterialized split GGUF (manifest + blobs exist, split presentation directory does NOT exist):
            //    optional local fit hint MUST remain strictly read-only and NEVER materialize to disk.
            var splitStore = new ModelStore(splitModelsDir);
            var d1 = "sha256:" + new string('1', 64);
            var d2 = "sha256:" + new string('2', 64);
            Directory.CreateDirectory(splitStore.Layout.BlobsPath);
            await File.WriteAllBytesAsync(splitStore.Layout.GetBlobPath(d1), [1, 2, 3, 4]);
            await File.WriteAllBytesAsync(splitStore.Layout.GetBlobPath(d2), [5, 6, 7, 8]);
            await splitStore.WriteAsync(
                ModelReference.Parse(TestModel),
                new ModelManifest
                {
                    Source = ModelSourceId.HuggingFace,
                    Repository = "org/qwen-test",
                    Revision = "rev1",
                    Quantization = "Q4_0",
                    PulledAt = DateTimeOffset.UnixEpoch,
                    Layers =
                    [
                        new ModelLayer(ModelLayerRole.Model, "qwen-00001-of-00002.gguf", d1, 4),
                        new ModelLayer(ModelLayerRole.Model, "qwen-00002-of-00002.gguf", d2, 4),
                    ],
                });

            Assert.IsFalse(Directory.Exists(splitStore.Layout.SplitPath));

            using (var handler = CreateSimpleAttachedHandler("Read-only split ok!"))
            using (var http = new HttpClient(handler))
            using (var output = new StringWriter())
            {
                var env = CreateAttachedEnvironment(http, output, createRuntimes: _ =>
                    throw new InvalidOperationException("Unmaterialized split presentation must skip local inspection."));

                var exitCode = await RunCommand.ExecuteCoreAsync(
                    TestModel,
                    contextLength: null,
                    gpuLayers: null,
                    prompt: "Hi",
                    local: false,
                    ThinkingDisplay.Never,
                    modelsDirectory: splitModelsDir,
                    env,
                    CancellationToken.None);

                Assert.AreEqual(0, exitCode, output.ToString());
                Assert.IsFalse(
                    Directory.Exists(splitStore.Layout.SplitPath),
                    "Attached run local fit hint must NEVER create or rematerialize presentation directories on disk.");
                StringAssert.Contains(output.ToString(), "Read-only split ok!");
            }

            // 2. Local ONNX model whose local execution provider probe throws InvalidOperationException:
            //    must skip the optional local fit hint and never abort the attached session.
            var onnxStore = new ModelStore(onnxModelsDir);
            var onnxDigest = "sha256:" + new string('3', 64);
            Directory.CreateDirectory(onnxStore.Layout.BlobsPath);
            await File.WriteAllBytesAsync(onnxStore.Layout.GetBlobPath(onnxDigest), "{}"u8.ToArray());
            var onnxManifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/qwen-test",
                Revision = "rev1",
                Quantization = "int4",
                Format = ModelArtifactFormat.OnnxGenAiDirectory,
                PulledAt = DateTimeOffset.UnixEpoch,
                Layers = [new ModelLayer(ModelLayerRole.Model, "genai_config.json", onnxDigest, 2)],
            };
            _ = await onnxStore.CommitAsync(ModelReference.Parse(TestModel), onnxManifest);

            using (var handler = CreateSimpleAttachedHandler("Attached ok despite unsupported local ONNX provider!"))
            using (var http = new HttpClient(handler))
            using (var output = new StringWriter())
            {
                var env = CreateAttachedEnvironment(http, output, createRuntimes: _ =>
                    new Dictionary<ModelArtifactFormat, IInferenceRuntime>
                    {
                        [ModelArtifactFormat.OnnxGenAiDirectory] = new FailingOnnxProbeRuntime(),
                    });

                var exitCode = await RunCommand.ExecuteCoreAsync(
                    TestModel,
                    contextLength: null,
                    gpuLayers: null,
                    prompt: "Hi",
                    local: false,
                    ThinkingDisplay.Never,
                    modelsDirectory: onnxModelsDir,
                    env,
                    CancellationToken.None);

                Assert.AreEqual(0, exitCode, output.ToString());
                StringAssert.Contains(output.ToString(), "Attached ok despite unsupported local ONNX provider!");
            }
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    // ---- DoctorCommand IsRodelInference identity check -----------------------------------------

    [TestMethod]
    public async Task DoctorCommand_ObserveServiceHealthAsync_ChecksIsRodelInference()
    {
        var endpoint = new Uri("http://127.0.0.1:11922/");

        using var healthyHttp = new HttpClient(new StubHttpMessageHandler(_ =>
            JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference","accelerators":["CUDA0: RTX"],"protocols":["openai-chat"]}""")));
        var healthy = await DoctorCommand.ObserveServiceHealthAsync(healthyHttp, endpoint, null, CancellationToken.None);
        Assert.AreEqual(DaemonHealthStatus.Healthy, healthy.Status);
        var healthyLines = DoctorCommand.FormatServiceHealth(healthy);
        Assert.IsTrue(healthyLines.Any(line => line.Contains("CUDA0: RTX", StringComparison.Ordinal)));

        using var foreignHttp = new HttpClient(new StubHttpMessageHandler(_ =>
            JsonResponse(HttpStatusCode.OK, """{"service":"not-rodel","accelerators":["fake"]}""")));
        var foreign = await DoctorCommand.ObserveServiceHealthAsync(foreignHttp, endpoint, null, CancellationToken.None);
        Assert.AreEqual(DaemonHealthStatus.Unrecognized, foreign.Status);
        var foreignLines = DoctorCommand.FormatServiceHealth(foreign);
        Assert.IsTrue(foreignLines.Any(line => line.Contains("not Rodel.Inference", StringComparison.Ordinal)));

        using var authHttp = new HttpClient(new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.Unauthorized)));
        var auth = await DoctorCommand.ObserveServiceHealthAsync(authHttp, endpoint, null, CancellationToken.None);
        Assert.AreEqual(DaemonHealthStatus.AuthRequired, auth.Status);
        var authLines = DoctorCommand.FormatServiceHealth(auth);
        Assert.IsTrue(authLines.Any(line => line.Contains("authentication required", StringComparison.Ordinal)));

        using var unreachableHttp = new HttpClient(new StubHttpMessageHandler(_ => throw new HttpRequestException("refused")));
        var unreachable = await DoctorCommand.ObserveServiceHealthAsync(unreachableHttp, endpoint, null, CancellationToken.None);
        Assert.AreEqual(DaemonHealthStatus.Unreachable, unreachable.Status);
        var unreachableLines = DoctorCommand.FormatServiceHealth(unreachable);
        Assert.IsTrue(unreachableLines.Any(line => line.Contains("not answering", StringComparison.Ordinal)));
    }

    // ---- Test doubles --------------------------------------------------------------------------

    private static HttpResponseMessage JsonResponse(HttpStatusCode status, string json) =>
        new(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json"),
        };

    private static HttpResponseMessage SseResponse(string sse) =>
        new(HttpStatusCode.OK)
        {
            Content = new StringContent(sse, Encoding.UTF8, "text/event-stream"),
        };

    private sealed class StubHttpMessageHandler(Func<HttpRequestMessage, HttpResponseMessage> responder) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            Task.FromResult(responder(request));
    }

    private static StubHttpMessageHandler CreateSimpleAttachedHandler(string reply) => new(request =>
        request.RequestUri!.AbsolutePath switch
        {
            "/health" => JsonResponse(HttpStatusCode.OK, """{"service":"rodel-inference"}"""),
            "/v1/models/hf%3Aorg/qwen-test%3AQ4_0" => JsonResponse(HttpStatusCode.OK, """{"id":"hf:org/qwen-test:Q4_0","object":"model","owned_by":"local"}"""),
            "/ps" => JsonResponse(HttpStatusCode.OK, """{"models":[]}"""),
            "/v1/chat/completions" => SseResponse(
                $$"""data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{"role":"assistant","content":"{{reply}}"},"finish_reason":null}]}"""
                + "\n\n"
                + """data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"hf:org/qwen-test:Q4_0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"""
                + "\n\n"
                + "data: [DONE]\n\n"),
            _ => new HttpResponseMessage(HttpStatusCode.NotFound),
        });

    private static RunCommandEnvironment CreateAttachedEnvironment(
        HttpClient http,
        StringWriter output,
        Func<CommandContext, IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime>> createRuntimes) => new()
        {
            Output = output,
            Interactive = false,
            DiscoverServiceAsync = (servedAs, token) =>
                AttachedRun.DiscoverAsync(
                    servedAs,
                    new InferenceEngineOptions { Endpoint = new Uri("http://127.0.0.1:11922"), HttpClient = http },
                    token),
            ShowResidencyAsync = (reporter, endpoint, model, apiKey, token) =>
                AttachedRun.ShowResidencyAsync(reporter, endpoint, model, apiKey, http, token),
            CheckWritable = _ => "read-only",
            AcquireModelAsync = (_, _, _, _) => throw new InvalidOperationException("Attached run must not acquire locally."),
            CreateRuntimes = createRuntimes,
            GetApiKey = () => null,
        };

    private sealed class FailingOnnxProbeRuntime : IInferenceRuntime
    {
        public string Id => "fake-onnx-unsupported";

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("Execution provider 'dml' is not supported on this machine.");

        public ValueTask<HardwareProfile?> ProbeModelHardwareAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("Execution provider 'dml' is not supported on this machine.");

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(SampleModelInfo());

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
            SampleEstimate(model);

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("Attached run must not start a worker.");
    }

    private sealed class StallingBodyStream(SemaphoreSlim readStarted) : Stream
    {
        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override void Flush()
        {
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            readStarted.Release();
            var tcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration = cancellationToken.Register(() => tcs.TrySetCanceled(cancellationToken));
            return await tcs.Task.ConfigureAwait(false);
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class TrackingSession(
        Uri endpoint,
        Func<string, WorkerPurpose, CancellationToken, ValueTask> ensureAvailable) : IInferenceSession
    {
        public bool Disposed { get; private set; }

        public Uri? Endpoint => endpoint;

        public ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<IReadOnlyList<string>>([]);

        public ValueTask EnsureAvailableAsync(string model, WorkerPurpose purpose, CancellationToken cancellationToken = default) =>
            ensureAvailable(model, purpose, cancellationToken);

        public IAsyncEnumerable<InferenceEvent> InferAsync(string model, InferenceRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<EmbeddingResult> EmbedAsync(string model, EmbeddingRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<SpeechSynthesisResult> SynthesizeAsync(string model, SpeechSynthesisRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }

    private static ModelInfo SampleModelInfo() => new(
        Architecture: "qwen3",
        Quantization: "Q4_0",
        ParameterCount: 600_000_000,
        TrainedContextLength: 8192,
        Capabilities: ModelCapabilities.None,
        FileSizeBytes: 512UL * 1024 * 1024,
        BlockCount: 24,
        EmbeddingLength: 1024,
        KvElementsPerToken: 24UL * 8 * 128 * 2,
        SwaKvElementsPerToken: 0,
        SlidingWindow: 0,
        KeyLength: 128,
        ValueLength: 128,
        HeadCountKv: 8,
        AttentionLayerCount: 24,
        SlidingLayerCount: 0,
        RecurrentStateBytes: 0);

    private static HardwareProfile SampleHardware(string backendId) => new(
        [new DeviceInfo("GPU0", "Fake GPU", "cuda", 8UL * 1024 * 1024 * 1024, 6UL * 1024 * 1024 * 1024, IsIntegrated: false)],
        16UL * 1024 * 1024 * 1024,
        8UL * 1024 * 1024 * 1024,
        backendId);

    private static MemoryEstimate SampleEstimate(ModelInfo model) => new(
        WeightsBytes: 512UL * 1024 * 1024,
        KvCacheBytes: 64UL * 1024 * 1024,
        ComputeBufferBytes: 32UL * 1024 * 1024,
        DeviceBytes: 608UL * 1024 * 1024,
        HostBytes: 0,
        GpuLayers: model.BlockCount);

    private sealed class FakeInspectRuntime : IInferenceRuntime
    {
        public int InspectCalls { get; private set; }

        public int StartWorkerCalls { get; private set; }

        public string Id => "fake-gguf";

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<HardwareProfile?>(SampleHardware(Id));

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default)
        {
            InspectCalls++;
            return ValueTask.FromResult(SampleModelInfo());
        }

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
            SampleEstimate(model);

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default)
        {
            StartWorkerCalls++;
            throw new InvalidOperationException("Attached run must not start a private worker.");
        }
    }

    private sealed class FakePrivateRuntime : IInferenceRuntime
    {
        public string Id => "fake-private";

        public ValueTask<HardwareProfile?> ProbeHardwareAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<HardwareProfile?>(SampleHardware(Id));

        public ValueTask<ModelInfo> InspectModelAsync(ModelArtifacts artifacts, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(SampleModelInfo());

        public MemoryEstimate EstimateMemory(ModelInfo model, ModelLoadOptions options, HardwareProfile hardware) =>
            SampleEstimate(model);

        public ValueTask<IInferenceWorker> StartWorkerAsync(
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<IInferenceWorker>(new FakePrivateWorker(model, options));
    }

    private sealed class FakePrivateWorker(ModelId model, ModelLoadOptions options) : IInferenceWorker
    {
        public ModelId Model => model;

        public ModelLoadOptions LoadOptions => options;

        public bool IsHealthy => true;

        public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(new WorkerMetrics(
                0,
                new Dictionary<string, ulong> { ["GPU0"] = 608UL * 1024 * 1024 },
                0,
                null));

        public async IAsyncEnumerable<InferenceEvent> InferAsync(
            InferenceRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return new InferenceEvent.TextDelta("Private answer");
            yield return new InferenceEvent.Completed(InferenceFinishReason.Stop, null);
        }

        public ValueTask<EmbeddingResult> EmbedAsync(EmbeddingRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<RerankResult> RerankAsync(RerankRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<SpeechSynthesisResult> SynthesizeAsync(SpeechSynthesisRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
