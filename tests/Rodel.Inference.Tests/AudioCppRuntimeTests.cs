// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.AudioCpp;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class AudioCppRuntimeTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize()
    {
        _root = Path.Combine(Path.GetTempPath(), "rin-audiocpp-" + Guid.NewGuid().ToString("N"));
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
    public async Task InspectModelAsync_RecognizesQwenSpeechAndReportsAnIncompleteEstimate()
    {
        var artifacts = QwenDirectory("custom_voice");
        var runtime = Runtime(new RecordingLauncher());

        var info = await runtime.InspectModelAsync(artifacts);
        var estimate = runtime.EstimateMemory(
            info,
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
            new HardwareProfile([], 0, 0, "audio.cpp"));

        Assert.AreEqual("qwen3_tts/custom_voice", info.Architecture);
        Assert.AreEqual(ModelCapabilities.SpeechSynthesis, info.Capabilities);
        Assert.IsGreaterThan(0UL, info.FileSizeBytes);
        Assert.IsFalse(estimate.IsComplete);
        Assert.AreEqual(info.FileSizeBytes, estimate.HostBytes);
    }

    [TestMethod]
    public async Task InspectModelAsync_RecognizesAnIndexTts25GgufPackage()
    {
        var artifacts = IndexDirectory();
        var runtime = Runtime(new RecordingLauncher());

        var info = await runtime.InspectModelAsync(artifacts);

        Assert.AreEqual("index_tts2/2.5", info.Architecture);
        Assert.AreEqual(ModelCapabilities.SpeechSynthesis, info.Capabilities);
        Assert.IsGreaterThan(0UL, info.FileSizeBytes);
    }

    [TestMethod]
    public async Task StartWorkerAsync_FallsBackFromCudaToCpu()
    {
        var launcher = new RecordingLauncher { FailFirst = true };
        var store = Store();
        InstallMarker(store, AudioCppVariant.Cuda);
        InstallMarker(store, AudioCppVariant.Cpu);
        var runtime = new AudioCppRuntime(
            store,
            new AudioCppRuntimeOptions(),
            logger: null,
            launcher,
            () => [AudioCppVariant.Cuda, AudioCppVariant.Cpu]);

        await using var worker = await runtime.StartWorkerAsync(
            new ModelId { Name = "qwen" },
            QwenDirectory("custom_voice"),
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize });

        CollectionAssert.AreEqual(
            new[] { AudioCppVariant.Cuda, AudioCppVariant.Cpu },
            launcher.Variants.ToArray());
    }

    [TestMethod]
    public async Task PayloadStore_VerifiesAndPublishesThePinnedCpuAsset()
    {
        var archive = Zip(("audiocpp_server.exe", "server"));
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
        var assetUrl = "https://example.test/audiocpp-windows-cpu-balance-test.zip";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[{
                "name":"audiocpp-windows-cpu-balance-test.zip",
                "browser_download_url":"{{assetUrl}}",
                "size":{{archive.Length}},
                "digest":"{{digest}}"
              }]
            }
            """;
        using var http = new HttpClient(new PayloadHandler(release, assetUrl, archive));
        http.DefaultRequestHeaders.UserAgent.ParseAdd("test");
        var store = new AudioCppPayloadStore(http, _root);

        var payload = await store.InstallAsync(AudioCppVariant.Cpu);

        Assert.IsTrue(File.Exists(payload.ServerPath));
        var record = PayloadRecord.Read(payload.Directory);
        Assert.IsNotNull(record);
        Assert.AreEqual(digest, record.Assets.Single().Digest);
    }

    [TestMethod]
    public async Task PayloadStore_VerifiesBothCudaArchivesAsOneAtomicPayload()
    {
        var profile = Zip(("audiocpp_server.exe", "server"), ("README.md", "profile"));
        var runtime = Zip(
            ("cublas64_13.dll", "cublas"),
            ("cublasLt64_13.dll", "cublas-lt"),
            ("cufft64_12.dll", "cufft"),
            ("README.md", "runtime"));
        const string profileUrl = "https://example.test/audiocpp-windows-cuda-balance-test.zip";
        const string runtimeUrl = "https://example.test/audiocpp-windows-cuda-runtime.zip";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[
                {
                  "name":"audiocpp-windows-cuda-balance-test.zip",
                  "browser_download_url":"{{profileUrl}}",
                  "size":{{profile.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(profile))}}"
                },
                {
                  "name":"audiocpp-windows-cuda-runtime.zip",
                  "browser_download_url":"{{runtimeUrl}}",
                  "size":{{runtime.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(runtime))}}"
                }
              ]
            }
            """;
        using var http = new HttpClient(new BundlePayloadHandler(
            release,
            new Dictionary<string, byte[]>(StringComparer.Ordinal)
            {
                [profileUrl] = profile,
                [runtimeUrl] = runtime,
            }));
        http.DefaultRequestHeaders.UserAgent.ParseAdd("test");
        var store = new AudioCppPayloadStore(http, _root);

        var payload = await store.InstallAsync(AudioCppVariant.Cuda);

        Assert.IsTrue(File.Exists(payload.ServerPath));
        Assert.IsTrue(File.Exists(Path.Combine(payload.Directory, "cublas64_13.dll")));
        Assert.AreEqual("runtime", File.ReadAllText(Path.Combine(payload.Directory, "README.md")));
        Assert.HasCount(2, PayloadRecord.Read(payload.Directory)!.Assets);
    }

    [TestMethod]
    public void PayloadStore_DoesNotTreatAServerWithoutCudaRuntimeAsInstalled()
    {
        var store = Store();
        var directory = store.GetInstallDirectory(AudioCppVariant.Cuda);
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "audiocpp_server.exe"), "server");

        Assert.IsNull(store.Find(AudioCppVariant.Cuda));
    }

    [TestMethod]
    public async Task PayloadStore_RejectsAssetsThatOverwriteEachOther()
    {
        var profile = Zip(("audiocpp_server.exe", "profile"));
        var runtime = Zip(("audiocpp_server.exe", "replacement"));
        const string profileUrl = "https://example.test/profile.zip";
        const string runtimeUrl = "https://example.test/audiocpp-windows-cuda-runtime.zip";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[
                {
                  "name":"audiocpp-windows-cuda-balance-test.zip",
                  "browser_download_url":"{{profileUrl}}",
                  "size":{{profile.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(profile))}}"
                },
                {
                  "name":"audiocpp-windows-cuda-runtime.zip",
                  "browser_download_url":"{{runtimeUrl}}",
                  "size":{{runtime.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(runtime))}}"
                }
              ]
            }
            """;
        using var http = new HttpClient(new BundlePayloadHandler(
            release,
            new Dictionary<string, byte[]>(StringComparer.Ordinal)
            {
                [profileUrl] = profile,
                [runtimeUrl] = runtime,
            }));
        var store = new AudioCppPayloadStore(http, _root);

        await Assert.ThrowsAsync<IOException>(
            () => store.InstallAsync(AudioCppVariant.Cuda).AsTask());

        Assert.IsFalse(Directory.Exists(store.GetInstallDirectory(AudioCppVariant.Cuda)));
    }

    [TestMethod]
    public void DescribeUnsupportedLoadOptions_RejectsChatAndAcceptsSpeech()
    {
        Assert.IsNotNull(AudioCppRuntime.DescribeUnsupportedLoadOptions(new ModelLoadOptions()));
        Assert.IsNull(AudioCppRuntime.DescribeUnsupportedLoadOptions(
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize }));
    }

    [TestMethod]
    public async Task SpeechContent_IsLengthDelimitedForTheUpstreamJsonRoute()
    {
        using var content = AudioCppWorker.CreateSpeechContent(new AudioCppSpeechRequestDto
        {
            Model = "nonce",
            Input = "Hello.",
        });

        Assert.IsNotNull(content.Headers.ContentLength);
        StringAssert.Contains(await content.ReadAsStringAsync(), "\"model\":\"nonce\"");
    }

    [TestMethod]
    public void IndexTtsRequest_RequiresExplicitLanguageAndMapsInstructionsToEmotionText()
    {
        var artifacts = IndexDirectory();
        var descriptor = AudioCppModelInspector.Read(artifacts);
        var request = new SpeechSynthesisRequest("こんにちは")
        {
            Language = "ja",
            Instructions = "Speak with restrained fear.",
            VoiceReference = new SpeechVoiceReference("RIFF\0\0\0\0WAVE"u8.ToArray(), "audio/wav"),
            Options = new SpeechSynthesisOptions
            {
                TopP = 0.8F,
                TopK = 30,
                MaxTokens = 1500,
            },
        };

        Assert.IsNull(AudioCppSpeechRequestPolicy.ValidateForModel(request, artifacts));
        var dto = AudioCppWorker.ToDto(request, "voice.wav", descriptor);
        Assert.IsNull(dto.Instructions);
        Assert.IsNull(dto.ReferenceText);
        Assert.AreEqual("ja", dto.Options!["language"]);
        Assert.AreEqual("true", dto.Options!["use_emotion_text"]);
        Assert.AreEqual("Speak with restrained fear.", dto.Options["emotion_text"]);

        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(request with { Language = null }, artifacts),
            "--language");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    VoiceReference = request.VoiceReference! with { Transcript = "unused" },
                },
                artifacts),
            "does not consume");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    Options = request.Options! with { TopP = 0 },
                },
                artifacts),
            "greater than 0");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with { Text = "DS4 reaches 50%." },
                artifacts),
            "spell it out");
        Assert.IsNull(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with { Text = "Choose yes/no." },
                artifacts));
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with { Text = "Add ½ cup." },
                artifacts),
            "spell it out");
        Assert.IsNull(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    VoiceReference = request.VoiceReference! with { MediaType = "Audio/WAV" },
                },
                artifacts));
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    VoiceReference = request.VoiceReference! with { MediaType = "audio/mpeg" },
                },
                artifacts),
            "require audio/wav");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    VoiceReference = new SpeechVoiceReference("RIFF"u8.ToArray(), "audio/wav"),
                },
                artifacts),
            "not a valid WAV");
    }

    [TestMethod]
    public void IndexTtsInspectorClassifiesANonObjectSidecarAsInvalidData()
    {
        var artifacts = IndexDirectory();
        File.WriteAllText(Path.Combine(artifacts.ModelPath, "rin-audio-model.json"), "[]");

        Assert.ThrowsExactly<InvalidDataException>(() => AudioCppModelInspector.Read(artifacts));
    }

    [TestMethod]
    public async Task RequestGate_CancellingAQueuedRequestDoesNotReleaseTheExecutingOne()
    {
        using var gate = new AudioCppRequestGate();
        using var executing = await gate.EnterAsync(CancellationToken.None);
        using var cancelled = new CancellationTokenSource();

        var queued = gate.EnterAsync(cancelled.Token).AsTask();
        cancelled.Cancel();
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(() => queued);

        using var thirdCancellation = new CancellationTokenSource();
        var third = gate.EnterAsync(thirdCancellation.Token).AsTask();
        await Task.Yield();
        Assert.IsFalse(third.IsCompleted, "the cancelled waiter must not have released the active request");
        thirdCancellation.Cancel();
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(() => third);

        executing.Dispose();
        using var next = await gate.EnterAsync(CancellationToken.None);
    }

    private AudioCppRuntime Runtime(RecordingLauncher launcher)
    {
        var store = Store();
        InstallMarker(store, AudioCppVariant.Cpu);
        return new AudioCppRuntime(
            store,
            new AudioCppRuntimeOptions(),
            logger: null,
            launcher,
            () => [AudioCppVariant.Cpu]);
    }

    private AudioCppPayloadStore Store() =>
        new(new HttpClient(new PayloadHandler("{}", string.Empty, [])), _root);

    private static void InstallMarker(AudioCppPayloadStore store, AudioCppVariant variant)
    {
        var directory = store.GetInstallDirectory(variant);
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "audiocpp_server.exe"), "marker");
        if (variant is AudioCppVariant.Cuda)
        {
            foreach (var file in new[] { "cublas64_13.dll", "cublasLt64_13.dll", "cufft64_12.dll" })
            {
                File.WriteAllText(Path.Combine(directory, file), "marker");
            }
        }
    }

    private ModelArtifacts QwenDirectory(string variant)
    {
        var directory = Path.Combine(_root, "qwen-" + variant + "-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        File.WriteAllText(
            Path.Combine(directory, "config.json"),
            $$"""{"model_type":"qwen3_tts","tts_model_type":"{{variant}}"}""");
        File.WriteAllText(
            Path.Combine(directory, "generation_config.json"),
            """{"max_new_tokens":8192}""");
        File.WriteAllText(Path.Combine(directory, "model.safetensors"), "weights");
        return ModelArtifacts.AudioCppDirectory(directory, "qwen3_tts");
    }

    private ModelArtifacts IndexDirectory()
    {
        var directory = Path.Combine(_root, "index-" + Guid.NewGuid().ToString("N"));
        var relative = Path.Combine("IndexTTS2.5-GGUF", "index-tts2_5-orig.gguf");
        Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(directory, relative))!);
        File.WriteAllText(Path.Combine(directory, relative), "weights");
        File.WriteAllText(Path.Combine(directory, "LICENSE"), "license");
        File.WriteAllText(Path.Combine(directory, "NOTICE"), "notice");
        File.WriteAllText(
            Path.Combine(directory, "rin-audio-model.json"),
            $$"""
              {
                "schemaVersion": 1,
                "family": "index_tts2",
                "variant": "2.5",
                "precision": "orig",
                "modelFile": "{{relative.Replace('\\', '/')}}",
                "modelSizeBytes": 7,
                "maxTokens": 1815
              }
              """);
        return ModelArtifacts.AudioCppDirectory(directory, "index_tts2");
    }

    private static byte[] Zip(params (string Name, string Content)[] files)
    {
        using var output = new MemoryStream();
        using (var archive = new ZipArchive(output, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach (var (name, content) in files)
            {
                var entry = archive.CreateEntry(name);
                using var writer = new StreamWriter(entry.Open(), Encoding.UTF8);
                writer.Write(content);
            }
        }

        return output.ToArray();
    }

    private sealed class RecordingLauncher : IAudioCppWorkerLauncher
    {
        public bool FailFirst { get; init; }

        public List<AudioCppVariant> Variants { get; } = [];

        public ValueTask<IInferenceWorker> LaunchAsync(
            AudioCppPayload payload,
            AudioCppModelDescriptor descriptor,
            ModelId model,
            ModelArtifacts artifacts,
            ModelLoadOptions options,
            CancellationToken cancellationToken)
        {
            Variants.Add(payload.Variant);
            if (FailFirst && Variants.Count == 1)
            {
                throw new InvalidOperationException("CUDA provider did not load.");
            }

            return ValueTask.FromResult<IInferenceWorker>(new SpeechWorker(model, options));
        }
    }

    private sealed class SpeechWorker(ModelId model, ModelLoadOptions options) : IInferenceWorker
    {
        public ModelId Model { get; } = model;

        public ModelLoadOptions LoadOptions { get; } = options;

        public bool IsHealthy => true;

        public IAsyncEnumerable<InferenceEvent> InferAsync(
            InferenceRequest request,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<WorkerMetrics> CollectMetricsAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(new WorkerMetrics(0, new Dictionary<string, ulong>(), 0, DateTimeOffset.UtcNow));

        public ValueTask<EmbeddingResult> EmbedAsync(
            EmbeddingRequest request,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<RerankResult> RerankAsync(
            RerankRequest request,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<SpeechSynthesisResult> SynthesizeAsync(
            SpeechSynthesisRequest request,
            CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(new SpeechSynthesisResult(ReadOnlyMemory<byte>.Empty, "audio/wav"));

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class PayloadHandler(string release, string assetUrl, byte[] archive) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            if (request.RequestUri?.ToString() == assetUrl)
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(archive),
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(release, Encoding.UTF8, "application/json"),
            });
        }

    }

    private sealed class BundlePayloadHandler(
        string release,
        IReadOnlyDictionary<string, byte[]> assets) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            if (request.RequestUri is { } uri && assets.TryGetValue(uri.ToString(), out var archive))
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(archive),
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(release, Encoding.UTF8, "application/json"),
            });
        }
    }
}
