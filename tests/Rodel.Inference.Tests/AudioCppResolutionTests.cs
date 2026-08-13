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
}
