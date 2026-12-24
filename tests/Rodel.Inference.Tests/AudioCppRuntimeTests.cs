// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.AudioCpp;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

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
    public async Task StartWorkerAsync_FallsBackFromCudaToVulkanToCpu()
    {
        var launcher = new RecordingLauncher { FailCount = 2 };
        var store = Store();
        InstallMarker(store, AudioCppVariant.Cuda);
        InstallMarker(store, AudioCppVariant.Vulkan);
        InstallMarker(store, AudioCppVariant.Cpu);
        var runtime = new AudioCppRuntime(
            store,
            new AudioCppRuntimeOptions(),
            logger: null,
            launcher,
            () => [AudioCppVariant.Cuda, AudioCppVariant.Vulkan, AudioCppVariant.Cpu]);

        await using var worker = await runtime.StartWorkerAsync(
            new ModelId { Name = "qwen" },
            QwenDirectory("custom_voice"),
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize });

        CollectionAssert.AreEqual(
            new[] { AudioCppVariant.Cuda, AudioCppVariant.Vulkan, AudioCppVariant.Cpu },
            launcher.Variants.ToArray());
    }

    [TestMethod]
    public async Task PayloadStore_VerifiesAndPublishesThePinnedCpuAsset()
    {
        var archive = Zip(("audiocpp_server.exe", "server"));
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
        var assetName = $"audio-{AudioCppPayloadStore.ReleaseTag}-bin-windows-x64-cpu.zip";
        var assetUrl = $"https://example.test/{assetName}";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[{
                "name":"{{assetName}}",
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
    public async Task PayloadStore_VerifiesAndPublishesThePinnedVulkanAsset()
    {
        var archive = Zip(("audiocpp_server.exe", "server"));
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
        var assetName = $"audio-{AudioCppPayloadStore.ReleaseTag}-bin-windows-x64-vulkan.zip";
        var assetUrl = $"https://example.test/{assetName}";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[{
                "name":"{{assetName}}",
                "browser_download_url":"{{assetUrl}}",
                "size":{{archive.Length}},
                "digest":"{{digest}}"
              }]
            }
            """;
        using var http = new HttpClient(new PayloadHandler(release, assetUrl, archive));
        http.DefaultRequestHeaders.UserAgent.ParseAdd("test");
        var store = new AudioCppPayloadStore(http, _root);

        var payload = await store.InstallAsync(AudioCppVariant.Vulkan);

        Assert.AreEqual(AudioCppVariant.Vulkan, payload.Variant);
        Assert.IsTrue(File.Exists(payload.ServerPath));
        var record = PayloadRecord.Read(payload.Directory);
        Assert.IsNotNull(record);
        Assert.AreEqual(digest, record.Assets.Single().Digest);
    }

    [TestMethod]
    public async Task PayloadStore_VerifiesBothCudaArchivesAsOneAtomicPayload()
    {
        var binArchive = Zip(("audiocpp_server.exe", "server"), ("ggml-cuda.dll", "ggml-cuda"));
        var cudartArchive = Zip(
            ("cudart64_13.dll", "cudart"),
            ("cublas64_13.dll", "cublas"),
            ("cublasLt64_13.dll", "cublas-lt"),
            ("cufft64_12.dll", "cufft"));
        var binName = $"audio-{AudioCppPayloadStore.ReleaseTag}-bin-windows-x64-cuda13.3.zip";
        var cudartName = $"audio-{AudioCppPayloadStore.ReleaseTag}-cudart-windows-x64-cuda13.3.zip";
        var binUrl = $"https://example.test/{binName}";
        var cudartUrl = $"https://example.test/{cudartName}";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[
                {
                  "name":"{{binName}}",
                  "browser_download_url":"{{binUrl}}",
                  "size":{{binArchive.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(binArchive))}}"
                },
                {
                  "name":"{{cudartName}}",
                  "browser_download_url":"{{cudartUrl}}",
                  "size":{{cudartArchive.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(cudartArchive))}}"
                }
              ]
            }
            """;
        using var http = new HttpClient(new BundlePayloadHandler(
            release,
            new Dictionary<string, byte[]>(StringComparer.Ordinal)
            {
                [binUrl] = binArchive,
                [cudartUrl] = cudartArchive,
            }));
        http.DefaultRequestHeaders.UserAgent.ParseAdd("test");
        var store = new AudioCppPayloadStore(http, _root);

        var payload = await store.InstallAsync(AudioCppVariant.Cuda);

        Assert.IsTrue(File.Exists(payload.ServerPath));
        Assert.IsTrue(File.Exists(Path.Combine(payload.Directory, "ggml-cuda.dll")));
        Assert.IsTrue(File.Exists(Path.Combine(payload.Directory, "cudart64_13.dll")));
        Assert.IsTrue(File.Exists(Path.Combine(payload.Directory, "cublas64_13.dll")));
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
        var binArchive = Zip(("audiocpp_server.exe", "profile"));
        var cudartArchive = Zip(("audiocpp_server.exe", "replacement"));
        var binName = $"audio-{AudioCppPayloadStore.ReleaseTag}-bin-windows-x64-cuda13.3.zip";
        var cudartName = $"audio-{AudioCppPayloadStore.ReleaseTag}-cudart-windows-x64-cuda13.3.zip";
        var binUrl = $"https://example.test/{binName}";
        var cudartUrl = $"https://example.test/{cudartName}";
        var release = $$"""
            {
              "tag_name":"{{AudioCppPayloadStore.ReleaseTag}}",
              "assets":[
                {
                  "name":"{{binName}}",
                  "browser_download_url":"{{binUrl}}",
                  "size":{{binArchive.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(binArchive))}}"
                },
                {
                  "name":"{{cudartName}}",
                  "browser_download_url":"{{cudartUrl}}",
                  "size":{{cudartArchive.Length}},
                  "digest":"sha256:{{Convert.ToHexStringLower(SHA256.HashData(cudartArchive))}}"
                }
              ]
            }
            """;
        using var http = new HttpClient(new BundlePayloadHandler(
            release,
            new Dictionary<string, byte[]>(StringComparer.Ordinal)
            {
                [binUrl] = binArchive,
                [cudartUrl] = cudartArchive,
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
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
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
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(
                request with
                {
                    VoiceReference = new SpeechVoiceReference("RIFF\0\0\0\0WAVE"u8.ToArray(), "audio/wav"),
                },
                artifacts),
            "not a valid WAV");
    }

    [TestMethod]
    public void StandaloneGgufFamilies_ValidatePoliciesAndMapToV099WorkerDtos()
    {
        // CosyVoice3: instruct / zero_shot / cross_lingual modes + strict sampler policy
        var cosyArtifacts = StandaloneGgufDirectory("cosyvoice3", "cosyvoice3-q8_0.gguf");
        var cosyDescriptor = AudioCppModelInspector.Read(cosyArtifacts);
        Assert.AreEqual("cosyvoice3/0.5b", cosyDescriptor.Info.Architecture);
        var cosyZeroShot = new SpeechSynthesisRequest("Hello.")
        {
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav", "Reference words."),
            Options = new SpeechSynthesisOptions { TopK = 25, MaxTokens = 1024 },
        };
        Assert.IsNull(AudioCppSpeechRequestPolicy.ValidateForModel(cosyZeroShot, cosyArtifacts));
        var cosyZeroShotDto = AudioCppWorker.ToDto(cosyZeroShot, "ref.wav", cosyDescriptor);
        Assert.AreEqual("zero_shot", cosyZeroShotDto.Options!["template_name"]);
        Assert.AreEqual("Reference words.", cosyZeroShotDto.ReferenceText);

        var cosyInstruct = new SpeechSynthesisRequest("Hello.")
        {
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
            Instructions = "Speak warmly.",
        };
        Assert.IsNull(AudioCppSpeechRequestPolicy.ValidateForModel(cosyInstruct, cosyArtifacts));
        var cosyInstructDto = AudioCppWorker.ToDto(cosyInstruct, "ref.wav", cosyDescriptor);
        Assert.AreEqual("instruct", cosyInstructDto.Options!["template_name"]);
        Assert.AreEqual("Speak warmly.", cosyInstructDto.Options["instruct"]);

        var cosyCross = new SpeechSynthesisRequest("Hello.")
        {
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
        };
        Assert.AreEqual("cross_lingual", AudioCppWorker.ToDto(cosyCross, "ref.wav", cosyDescriptor).Options!["template_name"]);
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(cosyInstruct with { VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav", "conflict") }, cosyArtifacts),
            "cannot combine");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(cosyZeroShot with { Options = new SpeechSynthesisOptions { Temperature = 0.7F } }, cosyArtifacts),
            "supports seed, top_k, and max_tokens");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(cosyZeroShot with { Language = "en" }, cosyArtifacts),
            "does not accept --language");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(cosyZeroShot with { Options = new SpeechSynthesisOptions { MaxTokens = 1 } }, cosyArtifacts),
            "at least 2");
        var cosyWhitespaceInstruct = cosyZeroShot with { Instructions = "   " };
        Assert.IsNull(AudioCppSpeechRequestPolicy.ValidateForModel(cosyWhitespaceInstruct, cosyArtifacts));
        var cosyWhitespaceDto = AudioCppWorker.ToDto(cosyWhitespaceInstruct, "ref.wav", cosyDescriptor);
        Assert.AreEqual("zero_shot", cosyWhitespaceDto.Options!["template_name"]);
        Assert.AreEqual("Reference words.", cosyWhitespaceDto.ReferenceText);

        // VoxCPM2: voice design prefix, ultimate_clone flag, rejects packaged voice, --language & AR knobs
        var voxArtifacts = StandaloneGgufDirectory("voxcpm2", "voxcpm2-q8_0.gguf");
        var voxDescriptor = AudioCppModelInspector.Read(voxArtifacts);
        Assert.AreEqual("voxcpm2/2b", voxDescriptor.Info.Architecture);
        Assert.AreEqual(8192, voxDescriptor.MaxTokens);
        var voxDesign = new SpeechSynthesisRequest("Hello from VoxCPM2.")
        {
            Instructions = "Calm narrator",
            Options = new SpeechSynthesisOptions { MaxTokens = 8192 },
        };
        Assert.IsNull(AudioCppSpeechRequestPolicy.ValidateForModel(voxDesign, voxArtifacts));
        Assert.AreEqual("(Calm narrator)Hello from VoxCPM2.", AudioCppWorker.ToDto(voxDesign, null, voxDescriptor).Input);
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(voxDesign with { Voice = "Vivian" }, voxArtifacts),
            "does not use a packaged voice id");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(voxDesign with { Language = "en" }, voxArtifacts),
            "does not accept --language");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(voxDesign with { Options = new SpeechSynthesisOptions { MaxTokens = 1 } }, voxArtifacts),
            "at least 2");
        StringAssert.Contains(
            AudioCppSpeechRequestPolicy.ValidateForModel(voxDesign with { Options = new SpeechSynthesisOptions { TopP = 0.9F } }, voxArtifacts),
            "supports seed and max_tokens");

        var voxUltimate = new SpeechSynthesisRequest("Hello.")
        {
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav", "Prompt text."),
        };
        var voxUltimateDto = AudioCppWorker.ToDto(voxUltimate, "ref.wav", voxDescriptor);
        Assert.AreEqual("true", voxUltimateDto.Options!["ultimate_clone"]);
        Assert.AreEqual("Prompt text.", voxUltimateDto.ReferenceText);

        // Qwen3-TTS Base without transcript sets x_vector_only_mode=true for v0.9.9
        var qwenBase = AudioCppModelInspector.Read(QwenDirectory("base"));
        var qwenNoTranscript = new SpeechSynthesisRequest("Hello.")
        {
            VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
        };
        Assert.AreEqual("true", AudioCppWorker.ToDto(qwenNoTranscript, "ref.wav", qwenBase).Options!["x_vector_only_mode"]);

        // Inspector rejects mismatched GGUF family header
        var mismatched = StandaloneGgufDirectory("voxcpm2", "bad.gguf", actualFamily: "cosyvoice3");
        Assert.ThrowsExactly<InvalidDataException>(() => AudioCppModelInspector.Read(mismatched));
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
        await using var gate = new WorkerRequestGate();
        using var executing = await gate.EnterAsync(CancellationToken.None);
        using var cancelled = new CancellationTokenSource();

        var queued = gate.EnterAsync(cancelled.Token).AsTask();
        cancelled.Cancel();
        await Assert.ThrowsAsync<OperationCanceledException>(() => queued);

        using var thirdCancellation = new CancellationTokenSource();
        var third = gate.EnterAsync(thirdCancellation.Token).AsTask();
        Assert.AreEqual(1, gate.WaitingCount);
        Assert.IsFalse(third.IsCompleted, "the cancelled waiter must not have released the active request");
        thirdCancellation.Cancel();
        await Assert.ThrowsAsync<OperationCanceledException>(() => third);

        executing.Dispose();
        using var next = await gate.EnterAsync(CancellationToken.None);
    }

    [TestMethod]
    public void WaveValidator_EnforcesDeclaredChunkLengthsFmtAndNonEmptyData()
    {
        // Valid minimal PCM WAV and WAV with extra metadata chunk (JUNK) before fmt/data.
        Assert.IsTrue(AudioCppWaveValidator.TryValidate(MinimalWave(), out _));
        Assert.IsTrue(AudioCppWaveValidator.TryValidate(MinimalWaveWithJunk(), out _));

        // 12-byte stub with zero declared size
        Assert.IsFalse(AudioCppWaveValidator.TryValidate("RIFF\0\0\0\0WAVE"u8, out _));

        // Truncated declared RIFF length
        var truncated = MinimalWave();
        BinaryPrimitives.WriteUInt32LittleEndian(truncated.AsSpan(4, 4), (uint)(truncated.Length + 100));
        Assert.IsFalse(AudioCppWaveValidator.TryValidate(truncated, out _));

        // Trailing garbage beyond declared RIFF size
        var trailing = new byte[MinimalWave().Length + 8];
        MinimalWave().CopyTo(trailing, 0);
        Assert.IsFalse(AudioCppWaveValidator.TryValidate(trailing, out _));

        // Missing data chunk (only fmt)
        var noData = new byte[36];
        "RIFF"u8.CopyTo(noData.AsSpan(0, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(noData.AsSpan(4, 4), 28);
        "WAVE"u8.CopyTo(noData.AsSpan(8, 4));
        MinimalWave().AsSpan(12, 24).CopyTo(noData.AsSpan(12, 24));
        Assert.IsFalse(AudioCppWaveValidator.TryValidate(noData, out _));

        // Empty data chunk (0 audio bytes)
        var emptyData = MinimalWave(sampleCount: 0);
        Assert.IsFalse(AudioCppWaveValidator.TryValidate(emptyData, out _));

        // Invalid fmt chunk (0 channels)
        var zeroChannels = MinimalWave();
        BinaryPrimitives.WriteUInt16LittleEndian(zeroChannels.AsSpan(22, 2), 0);
        Assert.IsFalse(AudioCppWaveValidator.TryValidate(zeroChannels, out _));

        // Output validator throws InvalidDataException on bad WAV
        Assert.ThrowsExactly<InvalidDataException>(() => AudioCppWorker.ValidateWave(emptyData));
    }

    [TestMethod]
    public async Task Worker_RejectsOversizedResponsesAndMalformedOutputWavAndValidatesDurationHeadersSafely()
    {
        var descriptor = AudioCppModelInspector.Read(QwenDirectory("custom_voice"));
        var workingDir = Path.Combine(_root, "worker-bounds-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDir);

        // 1. Valid response with safe and overflowing duration headers (never throws OverflowException).
        var validWave = MinimalWave(sampleCount: 8);
        var process1 = new FakeWorkerProcess();
        using var http1 = new HttpClient(new ScriptedSpeechHandler((_, _) =>
        {
            var resp = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(validWave),
            };
            resp.Content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
            resp.Headers.Add("X-AudioCPP-Audio-Duration-Ms", "123.5");
            resp.Headers.Add("X-AudioCPP-Wall-Ms", "1e308");
            return Task.FromResult(resp);
        }))
        {
            BaseAddress = new Uri("http://127.0.0.1:1/"),
        };

        await using (var worker = new AudioCppWorker(
            new ModelId { Name = "qwen" },
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
            descriptor,
            "model-id",
            process1,
            http1,
            workingDir,
            NullLogger.Instance,
            maxResponseBytes: 128,
            TimeProvider.System))
        {
            var result = await worker.SynthesizeAsync(new SpeechSynthesisRequest("Hello.") { Voice = "Vivian" });
            Assert.AreEqual(validWave.Length, result.Audio.Length);
            Assert.AreEqual(TimeSpan.FromMilliseconds(123.5), result.AudioDuration);
            Assert.IsNull(result.GenerationDuration, "overflowing duration header must yield null instead of throwing.");
        }

        // Verify duplicate and negative duration headers also return null safely.
        using (var probeResp = new HttpResponseMessage(HttpStatusCode.OK))
        {
            probeResp.Headers.Add("X-AudioCPP-Audio-Duration-Ms", ["10", "20"]);
            probeResp.Headers.Add("X-AudioCPP-Wall-Ms", "-5");
            Assert.IsNull(AudioCppWorker.ReadDuration(probeResp, "X-AudioCPP-Audio-Duration-Ms"));
            Assert.IsNull(AudioCppWorker.ReadDuration(probeResp, "X-AudioCPP-Wall-Ms"));
        }

        // 2. Oversized response rejected by Content-Length AND by streaming bound (unknown Content-Length).
        var workingDir2 = Path.Combine(_root, "worker-cap-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDir2);
        var tooBigWave = MinimalWave(sampleCount: 100);
        var call = 0;
        var process2 = new FakeWorkerProcess();
        using var http2 = new HttpClient(new ScriptedSpeechHandler((_, _) =>
        {
            call++;
            HttpContent content = call == 1
                ? new ByteArrayContent(tooBigWave)
                : new StreamContent(new NonSeekableMemoryStream(tooBigWave));
            content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = content });
        }))
        {
            BaseAddress = new Uri("http://127.0.0.1:1/"),
        };

        await using (var worker = new AudioCppWorker(
            new ModelId { Name = "qwen" },
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
            descriptor,
            "model-id",
            process2,
            http2,
            workingDir2,
            NullLogger.Instance,
            maxResponseBytes: 128,
            TimeProvider.System))
        {
            await Assert.ThrowsExactlyAsync<InvalidDataException>(
                () => worker.SynthesizeAsync(new SpeechSynthesisRequest("Hello.") { Voice = "Vivian" }).AsTask());
            await Assert.ThrowsExactlyAsync<InvalidDataException>(
                () => worker.SynthesizeAsync(new SpeechSynthesisRequest("Hello.") { Voice = "Vivian" }).AsTask());
        }
    }

    [TestMethod]
    public async Task Worker_CancellationAndConcurrentDisposalShareOneTerminationTaskAndCleanUpTempFiles()
    {
        var descriptor = AudioCppModelInspector.Read(IndexDirectory());
        var workingDir = Path.Combine(_root, "worker-cancel-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDir);

        var requestEntered = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var terminateEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseTerminate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var process = new FakeWorkerProcess
        {
            OnTerminateAsync = async () =>
            {
                terminateEntered.TrySetResult();
                await releaseTerminate.Task.ConfigureAwait(false);
            },
        };

        using var http = new HttpClient(new ScriptedSpeechHandler(async (req, ct) =>
        {
            var body = await req.Content!.ReadAsStringAsync(CancellationToken.None).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(body);
            var voiceRef = doc.RootElement.GetProperty("voice_ref").GetString()!;
            requestEntered.TrySetResult(voiceRef);
            await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
            return new HttpResponseMessage(HttpStatusCode.OK);
        }))
        {
            BaseAddress = new Uri("http://127.0.0.1:1/"),
        };

        var worker = new AudioCppWorker(
            new ModelId { Name = "index" },
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
            descriptor,
            "model-id",
            process,
            http,
            workingDir,
            NullLogger.Instance,
            AudioCppWorker.DefaultMaxResponseBytes,
            TimeProvider.System);

        using var reqCts = new CancellationTokenSource();
        var activeTask = worker.SynthesizeAsync(
            new SpeechSynthesisRequest("こんにちは")
            {
                Language = "ja",
                VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
            },
            reqCts.Token).AsTask();

        var referencePath = await requestEntered.Task.ConfigureAwait(false);
        Assert.IsTrue(File.Exists(referencePath), "reference WAV must be written for the active request.");

        // Queue a second request behind the active one.
        var queuedTask = worker.SynthesizeAsync(
            new SpeechSynthesisRequest("こんにちは")
            {
                Language = "ja",
                VoiceReference = new SpeechVoiceReference(MinimalWave(), "audio/wav"),
            },
            CancellationToken.None).AsTask();

        // Trigger both cancellation and concurrent DisposeAsync while termination is gated.
        reqCts.Cancel();
        await terminateEntered.Task.ConfigureAwait(false);
        var disposeTask = worker.DisposeAsync().AsTask();

        // Queued request must be cancelled immediately by WorkerRequestGate shutdown.
        await Assert.ThrowsAsync<OperationCanceledException>(() => queuedTask);
        Assert.IsFalse(activeTask.IsCompleted, "cancellation must await the shared termination task.");
        Assert.IsFalse(disposeTask.IsCompleted, "concurrent disposal must share and await the same termination task.");

        releaseTerminate.SetResult();

        await Assert.ThrowsAsync<OperationCanceledException>(() => activeTask);
        await disposeTask.ConfigureAwait(false);

        Assert.AreEqual(1, process.TerminateCalls, "concurrent cancel and dispose must share one termination task.");
        Assert.IsFalse(File.Exists(referencePath), "temporary reference file must be deleted on cancel.");
        Assert.IsFalse(Directory.Exists(workingDir), "worker working directory must be deleted on disposal.");
    }

    [TestMethod]
    public async Task Worker_LogsStructuredCleanupFailureWithoutPathOrAudioDataWhenReferenceCannotBeDeleted()
    {
        if (!OperatingSystem.IsWindows())
        {
            Assert.Inconclusive("Exclusive file locking to force delete failure is asserted on Windows.");
            return;
        }

        var descriptor = AudioCppModelInspector.Read(IndexDirectory());
        var workingDir = Path.Combine(_root, "worker-cleanup-log-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDir);

        var logger = new RecordingLogger();
        var process = new FakeWorkerProcess();
        FileStream? lockHandle = null;
        string? capturedRefPath = null;
        var referenceWave = MinimalWave(sampleCount: 4);

        try
        {
            using var http = new HttpClient(new ScriptedSpeechHandler(async (req, _) =>
            {
                var body = await req.Content!.ReadAsStringAsync(CancellationToken.None).ConfigureAwait(false);
                using var doc = JsonDocument.Parse(body);
                capturedRefPath = doc.RootElement.GetProperty("voice_ref").GetString()!;
                // Hold the reference file open so File.Delete throws IOException in finally.
                lockHandle = new FileStream(capturedRefPath, FileMode.Open, FileAccess.Read, FileShare.Read);

                var resp = new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(MinimalWave(sampleCount: 4)),
                };
                resp.Content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
                return resp;
            }))
            {
                BaseAddress = new Uri("http://127.0.0.1:1/"),
            };

            await using var worker = new AudioCppWorker(
                new ModelId { Name = "index" },
                new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
                descriptor,
                "model-id",
                process,
                http,
                workingDir,
                logger,
                AudioCppWorker.DefaultMaxResponseBytes,
                TimeProvider.System);

            _ = await worker.SynthesizeAsync(new SpeechSynthesisRequest("こんにちは")
            {
                Language = "ja",
                VoiceReference = new SpeechVoiceReference(referenceWave, "audio/wav"),
            });

            var cleanupEntry = logger.Entries.Single(entry => entry.EventId.Id == 3105);
            Assert.AreEqual(LogLevel.Warning, cleanupEntry.Level);
            StringAssert.Contains(cleanupEntry.Message, "IOException", StringComparison.Ordinal);
            Assert.IsFalse(
                cleanupEntry.Message.Contains(capturedRefPath!, StringComparison.OrdinalIgnoreCase),
                "cleanup warning must never log the filesystem path.");
            Assert.IsFalse(
                cleanupEntry.Message.Contains(Path.GetFileName(capturedRefPath!), StringComparison.OrdinalIgnoreCase),
                "cleanup warning must never log the temporary filename.");
            Assert.IsFalse(
                cleanupEntry.Message.Contains("RIFF", StringComparison.Ordinal),
                "cleanup warning must never log audio data.");
        }
        finally
        {
            lockHandle?.Dispose();
            if (Directory.Exists(workingDir))
            {
                Directory.Delete(workingDir, recursive: true);
            }
        }
    }

    [TestMethod]
    public async Task ProcessLauncher_ProbeReadyAsync_RequiresMatchingBackendAndWorkerModelId()
    {
        const string expectedId = "deadbeef01234567";
        var healthBackend = "cpu";
        var modelId = "wrong-id";

        using var http = new HttpClient(new ScriptedSpeechHandler((req, _) =>
        {
            var path = req.RequestUri!.AbsolutePath;
            var json = path.EndsWith("/health", StringComparison.Ordinal)
                ? $$"""{"status":"ok","backend":"{{healthBackend}}","models":1}"""
                : $$"""{"data":[{"id":"{{modelId}}"}]}""";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json"),
            });
        }))
        {
            BaseAddress = new Uri("http://127.0.0.1:1/"),
        };

        // Wrong model ID -> not ready.
        Assert.IsFalse(await AudioCppProcessLauncher.ProbeReadyAsync(http, "cpu", expectedId, CancellationToken.None));

        // Wrong backend -> not ready.
        modelId = expectedId;
        healthBackend = "cuda";
        Assert.IsFalse(await AudioCppProcessLauncher.ProbeReadyAsync(http, "cpu", expectedId, CancellationToken.None));

        // Matching backend AND random model ID -> ready.
        healthBackend = "cpu";
        Assert.IsTrue(await AudioCppProcessLauncher.ProbeReadyAsync(http, "cpu", expectedId, CancellationToken.None));
    }

    [TestMethod]
    public async Task ProcessLauncher_CleansUpWorkingDirectoryWhenCancelledBeforeSpawn()
    {
        var descriptor = AudioCppModelInspector.Read(QwenDirectory("custom_voice"));
        var launcher = new AudioCppProcessLauncher(TimeSpan.FromSeconds(5), NullLogger.Instance, TimeProvider.System);
        var before = Directory.GetDirectories(Path.GetTempPath(), "rin-audio-worker-*")
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
            await launcher.LaunchAsync(
                new AudioCppPayload(AudioCppVariant.Cpu, AudioCppPayloadStore.ReleaseTag, _root, Path.Combine(_root, "missing.exe")),
                descriptor,
                new ModelId { Name = "qwen" },
                QwenDirectory("custom_voice"),
                new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
                cts.Token).ConfigureAwait(false));

        var after = Directory.GetDirectories(Path.GetTempPath(), "rin-audio-worker-*")
            .Where(path => !before.Contains(path))
            .ToArray();
        Assert.AreEqual(0, after.Length, "cancelled launch must not leak a rin-audio-worker-* temp directory.");
    }

    [TestMethod]
    public async Task Worker_CleansUpPartialReferenceFileWhenWriteIsCancelled()
    {
        var descriptor = AudioCppModelInspector.Read(IndexDirectory());
        var workingDir = Path.Combine(_root, "worker-partial-ref-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(workingDir);

        using var http = new HttpClient(new ScriptedSpeechHandler((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK))))
        {
            BaseAddress = new Uri("http://127.0.0.1:1/"),
        };

        await using var worker = new AudioCppWorker(
            new ModelId { Name = "index" },
            new ModelLoadOptions { Purpose = WorkerPurpose.Synthesize },
            descriptor,
            "model-id",
            new FakeWorkerProcess(),
            http,
            workingDir,
            NullLogger.Instance,
            AudioCppWorker.DefaultMaxResponseBytes,
            TimeProvider.System);

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
            await worker.WriteReferenceAsync(
                new SpeechVoiceReference(MinimalWave(), "audio/wav"),
                cts.Token).ConfigureAwait(false));

        Assert.AreEqual(0, Directory.GetFiles(workingDir, "voice-*.wav").Length, "partial reference file must be deleted on write cancellation.");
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
            foreach (var file in new[] { "ggml-cuda.dll", "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "cufft64_12.dll" })
            {
                File.WriteAllText(Path.Combine(directory, file), "marker");
            }
        }
    }

    private ModelArtifacts StandaloneGgufDirectory(string declaredFamily, string fileName, string? actualFamily = null)
    {
        var directory = Path.Combine(_root, declaredFamily + "-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        File.WriteAllBytes(
            Path.Combine(directory, fileName),
            BuildAudioCppGgufHeader(actualFamily ?? declaredFamily));
        return ModelArtifacts.AudioCppDirectory(directory, declaredFamily);
    }

    internal static byte[] BuildAudioCppGgufHeader(string family, string architecture = "audiocpp")
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write("GGUF"u8);
        writer.Write(3u); // version
        writer.Write(0UL); // tensor count
        writer.Write(3UL); // kv count

        WriteKvString(writer, "general.architecture", architecture);
        WriteKvUInt32(writer, "audiocpp.model_spec.version", 1u);
        WriteKvString(writer, "audiocpp.model_spec.family", family);
        return stream.ToArray();

        static void WriteString(BinaryWriter w, string value)
        {
            var bytes = Encoding.UTF8.GetBytes(value);
            w.Write((ulong)bytes.Length);
            w.Write(bytes);
        }

        static void WriteKvString(BinaryWriter w, string key, string value)
        {
            WriteString(w, key);
            w.Write(8u);
            WriteString(w, value);
        }

        static void WriteKvUInt32(BinaryWriter w, string key, uint value)
        {
            WriteString(w, key);
            w.Write(4u);
            w.Write(value);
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
        public int FailCount { get; init; }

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
            if (Variants.Count <= FailCount)
            {
                throw new InvalidOperationException($"{payload.Variant} provider did not load.");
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

    private static byte[] MinimalWave(int sampleCount = 4)
    {
        const ushort channels = 1;
        const uint sampleRate = 16_000;
        const ushort bitsPerSample = 16;
        const ushort blockAlign = channels * (bitsPerSample / 8);
        const uint byteRate = sampleRate * blockAlign;
        var dataSize = (uint)(sampleCount * blockAlign);
        var total = 44 + (int)dataSize;
        var bytes = new byte[total];

        "RIFF"u8.CopyTo(bytes.AsSpan(0, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4, 4), (uint)(total - 8));
        "WAVE"u8.CopyTo(bytes.AsSpan(8, 4));

        "fmt "u8.CopyTo(bytes.AsSpan(12, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16, 4), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(20, 2), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(22, 2), channels);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(24, 4), sampleRate);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(28, 4), byteRate);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(32, 2), blockAlign);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(34, 2), bitsPerSample);

        "data"u8.CopyTo(bytes.AsSpan(36, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(40, 4), dataSize);
        return bytes;
    }

    private static byte[] MinimalWaveWithJunk()
    {
        var baseWave = MinimalWave(sampleCount: 4);
        var junkChunk = new byte[12]; // "JUNK" + uint32(4) + 4 zero bytes
        "JUNK"u8.CopyTo(junkChunk.AsSpan(0, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(junkChunk.AsSpan(4, 4), 4);

        var combined = new byte[baseWave.Length + junkChunk.Length];
        baseWave.AsSpan(0, 12).CopyTo(combined.AsSpan(0, 12));
        BinaryPrimitives.WriteUInt32LittleEndian(combined.AsSpan(4, 4), (uint)(combined.Length - 8));
        junkChunk.CopyTo(combined.AsSpan(12));
        baseWave.AsSpan(12).CopyTo(combined.AsSpan(12 + junkChunk.Length));
        return combined;
    }

    private sealed class FakeWorkerProcess : IAudioCppWorkerProcess
    {
        private Task? _terminateTask;
        private readonly Lock _sync = new();

        public int Id => 4242;

        public bool HasExited { get; private set; }

        public ulong ResidentBytes => 8192;

        public int TerminateCalls { get; private set; }

        public Func<Task>? OnTerminateAsync { get; init; }

        public string? DiagnosticSnapshot() => null;

        public Task TerminateAndWaitAsync()
        {
            lock (_sync)
            {
                if (_terminateTask is null)
                {
                    TerminateCalls++;
                    _terminateTask = TerminateCoreAsync();
                }

                return _terminateTask;
            }
        }

        private async Task TerminateCoreAsync()
        {
            if (OnTerminateAsync is not null)
            {
                await OnTerminateAsync().ConfigureAwait(false);
            }

            HasExited = true;
        }

        public ValueTask DisposeAsync()
        {
            HasExited = true;
            return ValueTask.CompletedTask;
        }
    }

    private sealed class ScriptedSpeechHandler(
        Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> handler) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) => handler(request, cancellationToken);
    }

    private sealed class NonSeekableMemoryStream(byte[] data) : Stream
    {
        private int _position;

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

        public override int Read(byte[] buffer, int offset, int count)
        {
            var remaining = data.Length - _position;
            if (remaining <= 0)
            {
                return 0;
            }

            var toCopy = Math.Min(count, remaining);
            Array.Copy(data, _position, buffer, offset, toCopy);
            _position += toCopy;
            return toCopy;
        }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class RecordingLogger : ILogger
    {
        public List<(LogLevel Level, EventId EventId, string Message)> Entries { get; } = [];

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            lock (Entries)
            {
                Entries.Add((logLevel, eventId, formatter(state, exception)));
            }
        }
    }
}
