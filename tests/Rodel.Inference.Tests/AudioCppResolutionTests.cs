// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class AudioCppResolutionTests
{
    private sealed class FakeSource(ModelArtifact artifact, string config) : IModelSource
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
}
