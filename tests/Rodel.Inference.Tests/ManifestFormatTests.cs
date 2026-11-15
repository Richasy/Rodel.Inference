// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// The manifest's backend is recorded, not inferred. A manifest written before the format field
/// existed must read as GGUF with unchanged behaviour, and an ONNX manifest must round-trip its
/// format and variant root.
/// </summary>
[TestClass]
public sealed class ManifestFormatTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize()
    {
        _root = Path.Combine(Path.GetTempPath(), "rin-manifest-format-" + Guid.NewGuid().ToString("N"));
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
    public async Task ReadsALegacyManifestWithNoFormatAsGguf()
    {
        var store = new ModelStore(_root);
        var reference = ModelReference.Parse("hf:unsloth/Qwen3-GGUF:Q4_K_M");
        var path = store.GetManifestPath(reference);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);

        // A manifest as it was written before the format, directoryRoot and sourceDigest fields existed:
        // no format key at all. It must deserialize as GGUF, with unchanged behaviour.
        await File.WriteAllTextAsync(path, """
            {
              "schemaVersion": 1,
              "source": "HuggingFace",
              "repository": "unsloth/Qwen3-GGUF",
              "revision": "abc123",
              "quantization": "Q4_K_M",
              "pulledAt": "2026-01-01T00:00:00+00:00",
              "layers": [
                { "role": "Model", "path": "Qwen3-Q4_K_M.gguf", "digest": "sha256:aaaa", "sizeBytes": 100 }
              ]
            }
            """);

        var manifest = await store.ReadAsync(reference);

        Assert.IsNotNull(manifest);
        Assert.AreEqual(ModelArtifactFormat.Gguf, manifest.Format);
        Assert.IsFalse(manifest.IsOnnxDirectory);
        Assert.IsNull(manifest.OnnxRoot);
        Assert.IsNull(manifest.DirectoryRoot);
        Assert.IsNull(manifest.Layers[0].SourceDigest);
    }

    [TestMethod]
    public async Task RoundTripsAnOnnxManifest()
    {
        var store = new ModelStore(_root);
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "microsoft/Phi-3-mini-4k-instruct-onnx",
            Revision = "abc123",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.OnnxGenAiDirectory,
            OnnxRoot = "cuda/cuda-int4-rtn-block-32",
            Layers =
            [
                new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/genai_config.json", "sha256:aaaa", 10)
                {
                    SourceDigest = "sha1:bbbb",
                },
                new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/model.onnx", "sha256:cccc", 20),
            ],
        };

        await store.WriteAsync(reference, manifest);
        var read = await store.ReadAsync(reference);

        Assert.IsNotNull(read);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, read.Format);
        Assert.IsTrue(read.IsOnnxDirectory);
        Assert.IsFalse(read.IsSplit, "an ONNX directory is not a split GGUF merely because it has several files.");
        Assert.AreEqual(
            "sha256:" + ModelDirectory.ComputeIdentity(read),
            read.ModelDigest,
            "the complete directory, not its first config file, identifies an ONNX model.");
        Assert.AreEqual("cuda/cuda-int4-rtn-block-32", read.OnnxRoot);
        Assert.IsNull(read.DirectoryRoot);
        Assert.AreEqual("sha1:bbbb", read.Layers[0].SourceDigest);
        Assert.IsNull(read.Layers[1].SourceDigest);
    }

    [TestMethod]
    public async Task RoundTripsAnAudioPackageAndItsLicenseAcceptance()
    {
        var store = new ModelStore(_root);
        var reference = ModelReference.Parse("hf:Richasy/IndexTTS-2.5-GGUF");
        var acceptedAt = DateTimeOffset.Parse(
            "2026-08-14T00:00:00Z",
            System.Globalization.CultureInfo.InvariantCulture);
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "Richasy/IndexTTS-2.5-GGUF",
            Revision = "abc123",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = "index_tts2",
            Quantization = "orig",
            License = "bilibili-model-license",
            LicenseAcceptance = new ModelLicenseAcceptance(
                "bilibili-model-license",
                "https://example.test/LICENSE",
                acceptedAt),
            Conversion = new ModelConversionProvenance(
                "IndexTeam/IndexTTS-2.5",
                new string('c', 40),
                "0xShug0/audio.cpp",
                new string('d', 40)),
            Layers =
            [
                new ModelLayer(
                    ModelLayerRole.Model,
                    "IndexTTS2.5-GGUF/index-tts2_5-orig.gguf",
                    "sha256:aaaa",
                    100),
            ],
        };

        await store.WriteAsync(reference, manifest);
        var read = await store.ReadAsync(reference);

        Assert.IsNotNull(read);
        Assert.AreEqual("index_tts2", read.RuntimeFamily);
        Assert.AreEqual("orig", read.Quantization);
        Assert.AreEqual("bilibili-model-license", read.LicenseAcceptance!.License);
        Assert.AreEqual(acceptedAt, read.LicenseAcceptance.AcceptedAt);
        Assert.AreEqual(new string('c', 40), read.Conversion!.SourceRevision);
    }
}
