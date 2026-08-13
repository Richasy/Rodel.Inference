using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.AudioCpp;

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
    }

    private ModelArtifacts QwenDirectory(string variant)
    {
        var directory = Path.Combine(_root, "qwen-" + variant + "-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        File.WriteAllText(
            Path.Combine(directory, "config.json"),
            $$"""{"model_type":"qwen3_tts","tts_model_type":"{{variant}}"}""");
        File.WriteAllText(Path.Combine(directory, "model.safetensors"), "weights");
        return ModelArtifacts.AudioCppDirectory(directory, "qwen3_tts");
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
}
