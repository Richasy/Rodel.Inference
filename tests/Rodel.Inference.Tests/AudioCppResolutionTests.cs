// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class AudioCppResolutionTests
{
    private sealed class FakeSource(ModelArtifact artifact, string config, byte[]? filePrefix = null) : IModelSource
    {
        public int ConfigReads { get; private set; }

        public ModelSourceId Id => ModelSourceId.HuggingFace;

        public ValueTask<ModelArtifact?> GetArtifactAsync(
            string repository,
            CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<ModelArtifact?>(artifact);

        public ValueTask<string> ReadTextFileAsync(
            string repository,
            string revision,
            string filePath,
            CancellationToken cancellationToken = default)
        {
            ConfigReads++;
            return ValueTask.FromResult(config);
        }

        public ValueTask<byte[]?> ReadFilePrefixAsync(
            string repository,
            string revision,
            string filePath,
            int maxBytes = 65_536,
            CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(filePrefix);

        public Uri GetDownloadUri(string repository, string revision, string filePath) =>
            new($"https://example.test/{repository}/resolve/{revision}/{filePath}");

        public ValueTask<string?> GetBaseModelAsync(
            string repository,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<IReadOnlyList<ModelListing>> ListAsync(
            int limit,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(
            string query,
            int limit = 20,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();
    }

    private static ModelFile File(string path, long size = 10) =>
        new(path, size, null) { Sha1 = new string('a', 40) };

    private static ModelFile LfsFile(string path, long size, char digest = 'a') =>
        new(path, size, new string(digest, 64));

    private static IEnumerable<ModelFile> GovernanceFiles() =>
    [
        File("README.md"),
        File("LICENSE_ZH.txt"),
        File("LICENSE"),
        File("NOTICE"),
        File("THIRD_PARTY_NOTICES.md"),
        File("THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt"),
        File("THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt"),
        File("THIRD_PARTY_LICENSES/BigVGAN-MIT.txt"),
        File("THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt"),
        File("THIRD_PARTY_LICENSES/Amphion-MIT.txt"),
    ];

    private static ModelArtifact QwenArtifact(params ModelFile[] extras) => new(
        ModelSourceId.HuggingFace,
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "abc123",
        null,
        ModelRelation.None,
        "apache-2.0",
        1000,
        [
            File("config.json"),
            File("generation_config.json"),
            File("merges.txt"),
            File("model.safetensors", 1000),
            File("preprocessor_config.json"),
            File("speech_tokenizer/config.json"),
            File("speech_tokenizer/configuration.json"),
            File("speech_tokenizer/model.safetensors", 500),
            File("speech_tokenizer/preprocessor_config.json"),
            File("tokenizer_config.json"),
            File("vocab.json"),
            .. extras,
        ]);

    [TestMethod]
    public async Task ResolvesQwen3TtsFromItsStructuredConfig()
    {
        var source = new FakeSource(
            QwenArtifact(File("README.md")),
            """{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}""");
        var resolver = new ModelResolver([source]);

        var resolution = await resolver.ResolveAsync(
            ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.AudioCppDirectory, resolution.Format);
        Assert.AreEqual("qwen3_tts", resolution.Directory!.RuntimeFamily);
        Assert.AreEqual(string.Empty, resolution.Directory.Root);
        Assert.AreEqual("config.json", resolution.Directory.EntryFile.Path);
        Assert.HasCount(11, resolution.Directory.Files);
        CollectionAssert.DoesNotContain(resolution.Directory.Files.Select(file => file.Path).ToArray(), "README.md");
        Assert.AreEqual(1, source.ConfigReads);
    }

    [TestMethod]
    public async Task DoesNotClassifyTheSameFileShapeWhenConfigNamesAnotherModel()
    {
        var source = new FakeSource(
            QwenArtifact(),
            """{"model_type":"qwen3_asr"}""");
        var resolver = new ModelResolver([source]);

        var resolution = await resolver.ResolveAsync(
            ModelReference.Parse("hf:Qwen/Qwen3-ASR-1.7B"));

        Assert.IsNull(resolution);
        Assert.AreEqual(1, source.ConfigReads);
    }

    [TestMethod]
    public async Task DoesNotFetchConfigUntilTheCompletePackageShapeMatches()
    {
        var incomplete = QwenArtifact().Files
            .Where(file => file.Path != "speech_tokenizer/model.safetensors")
            .ToArray();
        var artifact = QwenArtifact();
        artifact = artifact with { Files = incomplete };
        var source = new FakeSource(
            artifact,
            """{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}""");

        var resolution = await new ModelResolver([source]).ResolveAsync(
            ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"));

        Assert.IsNull(resolution);
        Assert.AreEqual(0, source.ConfigReads);
    }

    [TestMethod]
    public async Task ResolvesACompleteIndexTtsPackageWithLicenseAndRuntimeMetadata()
    {
        const string metadata = """
            {
              "schemaVersion": 1,
              "family": "index_tts2",
              "variant": "2.5",
              "precision": "orig",
              "modelFile": "IndexTTS2.5-GGUF/index-tts2_5-orig.gguf",
              "modelSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
              "modelSizeBytes": 1000,
              "maxTokens": 1815,
              "readmeFile": "README.md",
              "requiresVoiceReference": true,
              "supportsReferenceText": false,
              "supportedLanguages": ["zh", "en", "ja", "es", "ar"],
              "instructionsOption": "emotion_text",
              "license": {
                "id": "bilibili-model-license",
                "terms": "https://github.com/index-tts/index-tts/blob/a371df7d0746a0ae7fdf075798b6b04e34a0132e/LICENSE_ZH.txt",
                "file": "LICENSE_ZH.txt",
                "englishFile": "LICENSE",
                "notice": "NOTICE",
                "acceptanceRequired": true
              },
              "thirdPartyFiles": [
                "THIRD_PARTY_NOTICES.md",
                "THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt",
                "THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/BigVGAN-MIT.txt",
                "THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/Amphion-MIT.txt"
              ],
              "source": {
                "repository": "IndexTeam/IndexTTS-2.5",
                "revision": "cccccccccccccccccccccccccccccccccccccccc"
              },
              "converter": {
                "repository": "0xShug0/audio.cpp",
                "revision": "dddddddddddddddddddddddddddddddddddddddd"
              }
            }
            """;
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "Richasy/IndexTTS-2.5-GGUF",
            "abc123",
            "IndexTeam/IndexTTS-2.5",
            ModelRelation.Quantized,
            "other",
            0,
            [
                File("rin-audio-model.json"),
                LfsFile("IndexTTS2.5-GGUF/index-tts2_5-orig.gguf", 1000),
                .. GovernanceFiles(),
            ]);
        var source = new FakeSource(artifact, metadata);

        var resolution = await new ModelResolver([source]).ResolveAsync(
            ModelReference.Parse("hf:Richasy/IndexTTS-2.5-GGUF"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.AudioCppDirectory, resolution.Format);
        Assert.AreEqual("index_tts2", resolution.Directory!.RuntimeFamily);
        Assert.AreEqual(
            "IndexTTS2.5-GGUF/index-tts2_5-orig.gguf",
            resolution.Directory.EntryFile.Path);
        Assert.AreEqual("orig", resolution.Directory.Precision);
        Assert.HasCount(12, resolution.Directory.Files);
        Assert.AreEqual("bilibili-model-license", resolution.LicenseRequirement!.Id);
        Assert.AreEqual(
            "cccccccccccccccccccccccccccccccccccccccc",
            resolution.Conversion!.SourceRevision);
        Assert.AreEqual(1, source.ConfigReads);
    }

    [TestMethod]
    public async Task RefusesAnIndexTtsPackageWhoseMetadataDoesNotMatchTheWeights()
    {
        const string metadata = """
            {
              "schemaVersion": 1,
              "family": "index_tts2",
              "variant": "2.5",
              "precision": "orig",
              "modelFile": "model.gguf",
              "modelSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
              "modelSizeBytes": 10,
              "maxTokens": 1815,
              "readmeFile": "README.md",
              "requiresVoiceReference": true,
              "supportsReferenceText": false,
              "supportedLanguages": ["zh", "en", "ja", "es", "ar"],
              "instructionsOption": "emotion_text",
              "license": {
                "id": "bilibili-model-license",
                "terms": "https://github.com/index-tts/index-tts/blob/a371df7d0746a0ae7fdf075798b6b04e34a0132e/LICENSE_ZH.txt",
                "file": "LICENSE_ZH.txt",
                "englishFile": "LICENSE",
                "notice": "NOTICE",
                "acceptanceRequired": true
              },
              "thirdPartyFiles": [
                "THIRD_PARTY_NOTICES.md",
                "THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt",
                "THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/BigVGAN-MIT.txt",
                "THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/Amphion-MIT.txt"
              ],
              "source": {
                "repository": "IndexTeam/IndexTTS-2.5",
                "revision": "cccccccccccccccccccccccccccccccccccccccc"
              },
              "converter": {
                "repository": "0xShug0/audio.cpp",
                "revision": "dddddddddddddddddddddddddddddddddddddddd"
              }
            }
            """;
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "Richasy/IndexTTS-2.5-GGUF",
            "abc123",
            "IndexTeam/IndexTTS-2.5",
            ModelRelation.Quantized,
            "other",
            0,
            [
                File("rin-audio-model.json"),
                LfsFile("model.gguf", 10, 'a'),
                .. GovernanceFiles(),
            ]);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, metadata)]).ResolveAsync(
                ModelReference.Parse("hf:Richasy/IndexTTS-2.5-GGUF")));

        StringAssert.Contains(failure.Message, "does not match");
    }

    [TestMethod]
    public async Task RefusesAnIndexTtsDerivativeWithoutTheGovernanceSidecar()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "someone/IndexTTS-2.5-GGUF",
            "abc123",
            "IndexTeam/IndexTTS-2.5",
            ModelRelation.Unknown,
            "other",
            0,
            [LfsFile("index-tts2_5-orig.gguf", 1000)]);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, "{}")]).ResolveAsync(
                ModelReference.Parse("hf:someone/IndexTTS-2.5-GGUF")));

        StringAssert.Contains(failure.Message, "no valid rin-audio-model.json");
    }

    [TestMethod]
    public async Task RefusesMutableOrUnofficialLicenseTerms()
    {
        const string metadata = """
            {
              "schemaVersion": 1,
              "family": "index_tts2",
              "variant": "2.5",
              "precision": "orig",
              "modelFile": "model.gguf",
              "modelSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
              "modelSizeBytes": 10,
              "maxTokens": 1815,
              "readmeFile": "README.md",
              "requiresVoiceReference": true,
              "supportsReferenceText": false,
              "supportedLanguages": ["zh", "en", "ja", "es", "ar"],
              "instructionsOption": "emotion_text",
              "license": {
                "id": "bilibili-model-license",
                "terms": "https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE",
                "file": "LICENSE_ZH.txt",
                "englishFile": "LICENSE",
                "notice": "NOTICE",
                "acceptanceRequired": true
              },
              "thirdPartyFiles": [
                "THIRD_PARTY_NOTICES.md",
                "THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt",
                "THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/BigVGAN-MIT.txt",
                "THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/Amphion-MIT.txt"
              ],
              "source": {
                "repository": "IndexTeam/IndexTTS-2.5",
                "revision": "cccccccccccccccccccccccccccccccccccccccc"
              },
              "converter": {
                "repository": "0xShug0/audio.cpp",
                "revision": "dddddddddddddddddddddddddddddddddddddddd"
              }
            }
            """;
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "Richasy/IndexTTS-2.5-GGUF",
            "abc123",
            "IndexTeam/IndexTTS-2.5",
            ModelRelation.Quantized,
            "other",
            0,
            [
                File("rin-audio-model.json"),
                LfsFile("model.gguf", 10),
                .. GovernanceFiles(),
            ]);

        var failure = await Assert.ThrowsExactlyAsync<InvalidDataException>(async () =>
            await new ModelResolver([new FakeSource(artifact, metadata)]).ResolveAsync(
                ModelReference.Parse("hf:Richasy/IndexTTS-2.5-GGUF")));

        StringAssert.Contains(failure.Message, "immutable official source revision");
    }

    [TestMethod]
    public async Task RefusesAFilenameThatContradictsThePackagePrecision()
    {
        const string metadata = """
            {
              "schemaVersion": 1,
              "family": "index_tts2",
              "variant": "2.5",
              "precision": "orig",
              "modelFile": "model-Q8_0.gguf",
              "modelSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
              "modelSizeBytes": 10,
              "maxTokens": 1815,
              "readmeFile": "README.md",
              "requiresVoiceReference": true,
              "supportsReferenceText": false,
              "supportedLanguages": ["zh", "en", "ja", "es", "ar"],
              "instructionsOption": "emotion_text",
              "license": {
                "id": "bilibili-model-license",
                "terms": "https://github.com/index-tts/index-tts/blob/a371df7d0746a0ae7fdf075798b6b04e34a0132e/LICENSE_ZH.txt",
                "file": "LICENSE_ZH.txt",
                "englishFile": "LICENSE",
                "notice": "NOTICE",
                "acceptanceRequired": true
              },
              "thirdPartyFiles": [
                "THIRD_PARTY_NOTICES.md",
                "THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt",
                "THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/BigVGAN-MIT.txt",
                "THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt",
                "THIRD_PARTY_LICENSES/Amphion-MIT.txt"
              ],
              "source": {
                "repository": "IndexTeam/IndexTTS-2.5",
                "revision": "cccccccccccccccccccccccccccccccccccccccc"
              },
              "converter": {
                "repository": "0xShug0/audio.cpp",
                "revision": "dddddddddddddddddddddddddddddddddddddddd"
              }
            }
            """;
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "Richasy/IndexTTS-2.5-GGUF",
            "abc123",
            "IndexTeam/IndexTTS-2.5",
            ModelRelation.Quantized,
            "other",
            0,
            [
                File("rin-audio-model.json"),
                LfsFile("model-Q8_0.gguf", 10),
                .. GovernanceFiles(),
            ]);

        var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, metadata)]).ResolveAsync(
                ModelReference.Parse("hf:Richasy/IndexTTS-2.5-GGUF")));

        StringAssert.Contains(failure.Message, "filename declares");
    }

    [TestMethod]
    public async Task ExplicitGgufTagIgnoresUnrelatedCaseCollidingPaths()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "owner/mixed",
            "abc123",
            "Qwen/base",
            ModelRelation.Quantized,
            "apache-2.0",
            0,
            [
                File("README.md"),
                File("readme.md"),
                LfsFile("model-Q4_K_M.gguf", 10),
            ]);

        var resolution = await new ModelResolver([new FakeSource(artifact, "{}")]).ResolveAsync(
            ModelReference.Parse("hf:owner/mixed:Q4_K_M"));

        Assert.AreEqual("model-Q4_K_M.gguf", resolution!.File.Path);
    }

    [TestMethod]
    public async Task ResolvesStandaloneAudioCppGgufByExactStemAndEmbeddedHeader()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "audio-cpp/audio.cpp-gguf",
            "abc123",
            null,
            ModelRelation.None,
            "apache-2.0",
            0,
            [
                LfsFile("CosyVoice3-GGUF/cosyvoice3-q8_0.gguf", 2_257_658_336),
                LfsFile("VoxCPM2-GGUF/voxcpm2-q8_0.gguf", 2_955_007_488),
            ]);
        var voxSource = new FakeSource(artifact, "{}", AudioCppRuntimeTests.BuildAudioCppGgufHeader("voxcpm2"));

        var resolution = await new ModelResolver([voxSource]).ResolveAsync(
            ModelReference.Parse("hf:audio-cpp/audio.cpp-gguf:voxcpm2-q8_0"));

        Assert.IsNotNull(resolution);
        Assert.AreEqual(ModelArtifactFormat.AudioCppDirectory, resolution.Format);
        Assert.AreEqual("voxcpm2", resolution.Directory!.RuntimeFamily);
        Assert.AreEqual("VoxCPM2-GGUF", resolution.Directory.Root);
        Assert.AreEqual("VoxCPM2-GGUF/voxcpm2-q8_0.gguf", resolution.Directory.EntryFile.Path);
    }

    [TestMethod]
    public async Task RefusesUnsupportedOrBareIndexTtsAudioCppGgufRatherThanRoutingToLlamaCpp()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "audio-cpp/audio.cpp-gguf",
            "abc123",
            null,
            ModelRelation.None,
            "other",
            0,
            [
                LfsFile("IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf", 3_502_960_096),
                LfsFile("Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf", 189_550_976),
            ]);

        var bareIndex = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, "{}", AudioCppRuntimeTests.BuildAudioCppGgufHeader("index_tts2"))])
                .ResolveAsync(ModelReference.Parse("hf:audio-cpp/audio.cpp-gguf:index-tts2_5-q8_0")));
        StringAssert.Contains(bareIndex.Message, "rin-audio-model.json");

        var unsupported = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, "{}", AudioCppRuntimeTests.BuildAudioCppGgufHeader("kokoro_tts"))])
                .ResolveAsync(ModelReference.Parse("hf:audio-cpp/audio.cpp-gguf:kokoro-82m-q8_0")));
        StringAssert.Contains(unsupported.Message, "kokoro_tts");
    }

    [TestMethod]
    public void AudioCppGgufHeader_ClassifiesNonAudioArrayBeforeFamilyAndTruncatedBuffers()
    {
        Assert.AreEqual(
            AudioCppGgufHeaderStatus.NotAudioCpp,
            AudioCppGgufHeader.Inspect(AudioCppRuntimeTests.BuildAudioCppGgufHeader("qwen3", architecture: "qwen3"), out _));
        Assert.AreEqual(
            AudioCppGgufHeaderStatus.Inconclusive,
            AudioCppGgufHeader.Inspect("GGUF"u8, out _));
        Assert.AreEqual(
            AudioCppGgufHeaderStatus.Inconclusive,
            AudioCppGgufHeader.Inspect(AudioCppRuntimeTests.BuildAudioCppGgufHeader("voxcpm2", architecture: "   "), out _));
        Assert.AreEqual(
            AudioCppGgufHeaderStatus.AudioCpp,
            AudioCppGgufHeader.Inspect(AudioCppRuntimeTests.BuildAudioCppGgufHeader("voxcpm2"), out var parsed));
        Assert.AreEqual("voxcpm2", parsed!.Family);
        Assert.AreEqual(1u, parsed.SpecVersion);

        // Array KV appearing before audiocpp.model_spec.family must be skipped cleanly.
        using var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            w.Write("GGUF"u8);
            w.Write(3u);
            w.Write(0UL);
            w.Write(3UL);
            WriteStr(w, "general.architecture");
            w.Write(8u);
            WriteStr(w, "audiocpp");
            WriteStr(w, "audiocpp.placeholder_array");
            w.Write(9u); // ARRAY
            w.Write(4u); // UINT32 elements
            w.Write(2UL); // count = 2
            w.Write(10u);
            w.Write(20u);
            WriteStr(w, "audiocpp.model_spec.family");
            w.Write(8u);
            WriteStr(w, "cosyvoice3");
        }

        Assert.AreEqual(
            AudioCppGgufHeaderStatus.AudioCpp,
            AudioCppGgufHeader.Inspect(stream.ToArray(), out var afterArray));
        Assert.AreEqual("cosyvoice3", afterArray!.Family);

        static void WriteStr(BinaryWriter writer, string value)
        {
            var bytes = System.Text.Encoding.UTF8.GetBytes(value);
            writer.Write((ulong)bytes.Length);
            writer.Write(bytes);
        }
    }

    [TestMethod]
    public async Task FailedOrInconclusivePrefixInspectionNeverFallsBackToLlamaCpp()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "audio-cpp/audio.cpp-gguf",
            "abc123",
            null,
            ModelRelation.None,
            "other",
            0,
            [LfsFile("IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf", 3_502_960_096)]);

        // Truncated/invalid prefix -> must refuse, never resolve as llama.cpp Gguf.
        var truncatedFailure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(artifact, "{}", "GGUF"u8.ToArray())])
                .ResolveAsync(ModelReference.Parse("hf:audio-cpp/audio.cpp-gguf:index-tts2_5-q8_0")));
        StringAssert.Contains(truncatedFailure.Message, "Could not classify GGUF header");

        // HTTP 503 & wrong-offset 206 through real HuggingFaceSource.ReadFilePrefixAsync -> throws, never returns null.
        using var http503 = new HttpClient(new StatusHandler(System.Net.HttpStatusCode.ServiceUnavailable));
        await Assert.ThrowsExactlyAsync<HttpRequestException>(async () =>
            await new HuggingFaceSource(http503)
                .ReadFilePrefixAsync("audio-cpp/audio.cpp-gguf", "abc123", "IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf"));

        using var httpWrongRange = new HttpClient(new WrongRangeHandler());
        await Assert.ThrowsExactlyAsync<InvalidDataException>(async () =>
            await new HuggingFaceSource(httpWrongRange)
                .ReadFilePrefixAsync("audio-cpp/audio.cpp-gguf", "abc123", "IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf"));
    }

    [TestMethod]
    public async Task PrefixReadTimesOutWhenBodyStreamStallsAfterHeaders()
    {
        using var http = new HttpClient(new StalledBodyHandler())
        {
            Timeout = TimeSpan.FromMilliseconds(150),
        };

        await Assert.ThrowsExactlyAsync<TimeoutException>(async () =>
            await new HuggingFaceSource(http)
                .ReadFilePrefixAsync("owner/repo", "abc123", "model.gguf", maxBytes: 64));
    }

    [TestMethod]
    public async Task ResolveDraftAndSplitModelsRejectAudioCppPackages()
    {
        var draftArtifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "audio-cpp/audio.cpp-gguf",
            "abc123",
            null,
            ModelRelation.None,
            "other",
            0,
            [LfsFile("IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf", 1000)]);

        var draftFailure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(draftArtifact, "{}", AudioCppRuntimeTests.BuildAudioCppGgufHeader("index_tts2"))])
                .ResolveDraftAsync(
                    ModelReference.Parse("hf:audio-cpp/audio.cpp-gguf:draft-q8_0"),
                    "IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf"));
        StringAssert.Contains(draftFailure.Message, "cannot be acquired as a generation draft");

        var splitArtifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "someone/split-audio",
            "abc123",
            null,
            ModelRelation.None,
            "other",
            0,
            [
                LfsFile("model-Q8_0-00001-of-00002.gguf", 500),
                LfsFile("model-Q8_0-00002-of-00002.gguf", 500),
            ]);

        var splitFailure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await new ModelResolver([new FakeSource(splitArtifact, "{}", AudioCppRuntimeTests.BuildAudioCppGgufHeader("voxcpm2"))])
                .ResolveAsync(ModelReference.Parse("hf:someone/split-audio:Q8_0")));
        StringAssert.Contains(splitFailure.Message, "split audio.cpp");
    }

    [TestMethod]
    public void SelectFile_RejectsAmbiguousDuplicateStemsConsistentlyWithResolve()
    {
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "owner/ambiguous",
            "abc123",
            null,
            ModelRelation.None,
            "apache-2.0",
            0,
            [
                LfsFile("a/Q8_0.gguf", 100),
                LfsFile("b/Q8_0.gguf", 100),
            ]);

        var failure = Assert.ThrowsExactly<InvalidOperationException>(() =>
            ModelResolver.SelectFile(artifact, "Q8_0"));
        StringAssert.Contains(failure.Message, "a/Q8_0.gguf");
        StringAssert.Contains(failure.Message, "b/Q8_0.gguf");
    }

    [TestMethod]
    public async Task ModelScopeSource_ListsNestedFilesRecursivelyAndPinsCommitRevision()
    {
        string? capturedFilesQuery = null;
        using var http = new HttpClient(new ModelScopeStubHandler(
            modelJson: """{"Data":{"Name":"audio.cpp-gguf","Revision":"master","Downloads":100,"License":"Apache-2.0"}}""",
            filesJson: """
                {
                  "Data": {
                    "LatestCommitter": { "Id": "", "ShortId": "c5046e53" },
                    "Files": [
                      { "Path": "VoxCPM2-GGUF", "Type": "tree", "Size": 0 },
                      { "Path": "VoxCPM2-GGUF/voxcpm2-q8_0.gguf", "Type": "blob", "Size": 2955007488, "Sha256": "8DF1FAF274E1BDEEDEF1FD9DDD6ABA6632536F66F2E080991D2352AF35CEEF72", "Revision": "" }
                    ]
                  }
                }
                """,
            onFilesRequest: uri => capturedFilesQuery = uri.Query));
        var source = new ModelScopeSource(http);

        var artifact = await source.GetArtifactAsync("HereIsMark/audio.cpp-gguf");

        Assert.IsNotNull(artifact);
        StringAssert.Contains(capturedFilesQuery, "Recursive=true");
        Assert.AreEqual("c5046e53", artifact.Revision);
        Assert.HasCount(1, artifact.Files);
        Assert.AreEqual("VoxCPM2-GGUF/voxcpm2-q8_0.gguf", artifact.Files[0].Path);
        Assert.AreEqual("8df1faf274e1bdeedef1fd9ddd6aba6632536f66f2e080991d2352af35ceef72", artifact.Files[0].Sha256);
    }

    [TestMethod]
    public async Task HuggingFaceSource_DoesNotAssignOneBaseModelWhenCardDataListsMultipleBases()
    {
        using var http = new HttpClient(new StubHandler(
            modelJson: """
                {
                  "id": "audio-cpp/audio.cpp-gguf",
                  "sha": "11e3c47b",
                  "tags": [
                    "base_model:ACE-Music/Ace-Step1.5",
                    "base_model:quantized:ACE-Music/Ace-Step1.5"
                  ],
                  "cardData": {
                    "base_model": [
                      "ACE-Music/Ace-Step1.5",
                      "openbmb/VoxCPM2",
                      "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
                    ]
                  }
                }
                """,
            treeJson: "[]"));
        var source = new HuggingFaceSource(http);

        var artifact = await source.GetArtifactAsync("audio-cpp/audio.cpp-gguf");

        Assert.IsNotNull(artifact);
        Assert.IsNull(artifact.BaseModel);
        Assert.AreEqual(ModelRelation.None, artifact.Relation);
    }

    [TestMethod]
    public async Task HuggingFaceSource_PreservesSingleBaseModelWhenPlainAndQualifiedTagsAgree()
    {
        using var http = new HttpClient(new StubHandler(
            modelJson: """
                {
                  "id": "unsloth/Qwen3.6-27B-GGUF",
                  "sha": "deadbeef",
                  "tags": [
                    "base_model:Qwen/Qwen3.6-27B",
                    "base_model:quantized:Qwen/Qwen3.6-27B"
                  ],
                  "cardData": {
                    "base_model": "Qwen/Qwen3.6-27B"
                  }
                }
                """,
            treeJson: "[]"));
        var source = new HuggingFaceSource(http);

        var artifact = await source.GetArtifactAsync("unsloth/Qwen3.6-27B-GGUF");

        Assert.IsNotNull(artifact);
        Assert.AreEqual("Qwen/Qwen3.6-27B", artifact.BaseModel);
        Assert.AreEqual(ModelRelation.Quantized, artifact.Relation);
    }

    private sealed class StubHandler(string modelJson, string treeJson) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var json = request.RequestUri!.AbsolutePath.Contains("/tree/", StringComparison.Ordinal)
                ? treeJson
                : modelJson;
            return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent(json, System.Text.Encoding.UTF8, "application/json"),
            });
        }
    }

    private sealed class ModelScopeStubHandler(
        string modelJson,
        string filesJson,
        Action<Uri> onFilesRequest) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var isFiles = request.RequestUri!.AbsolutePath.EndsWith("/repo/files", StringComparison.Ordinal);
            if (isFiles)
            {
                onFilesRequest(request.RequestUri);
            }

            return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent(isFiles ? filesJson : modelJson, System.Text.Encoding.UTF8, "application/json"),
            });
        }
    }

    private sealed class StatusHandler(System.Net.HttpStatusCode status) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(status));
    }

    private sealed class WrongRangeHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var response = new HttpResponseMessage(System.Net.HttpStatusCode.PartialContent)
            {
                Content = new ByteArrayContent(new byte[32]),
            };
            response.Content.Headers.ContentRange = new System.Net.Http.Headers.ContentRangeHeaderValue(10, 41, 100);
            return Task.FromResult(response);
        }
    }

    private sealed class StalledBodyHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StreamContent(new BlockingStream()),
            });

        private sealed class BlockingStream : Stream
        {
            public override bool CanRead => true;

            public override bool CanSeek => false;

            public override bool CanWrite => false;

            public override long Length => throw new NotSupportedException();

            public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

            public override void Flush()
            {
            }

            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

            public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
            {
                await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken).ConfigureAwait(false);
                return 0;
            }

            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        }
    }
}
