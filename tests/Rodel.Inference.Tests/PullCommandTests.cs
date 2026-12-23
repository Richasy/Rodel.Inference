// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class PullCommandTests
{
    [TestMethod]
    public void DescribeNextStep_DoesNotRecommendChatForASpeechModel()
    {
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            Revision = "abc",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = "qwen3_tts",
            Layers = [],
        };

        Assert.IsNull(PullCommand.DescribeNextStep(
            manifest,
            ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base")));
    }

    [TestMethod]
    public async Task ModelAcquisition_ResolvesVerifiedLegacySplitOnnxAndAudioCppPresentationsIdenticallyToLocator()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-acq-legacy-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using var context = await CommandContext.CreateAsync(
                Path.Combine(root, "models"),
                Path.Combine(root, "runtimes"));
            var store = context.Store;

            var shard1Digest = "sha256:" + new string('1', 64);
            var shard2Digest = "sha256:" + new string('2', 64);
            var onnxCfgDigest = "sha256:" + new string('3', 64);
            var onnxWeightsDigest = "sha256:" + new string('4', 64);
            var audioCfgDigest = "sha256:" + new string('5', 64);
            var audioWeightsDigest = "sha256:" + new string('6', 64);

            Directory.CreateDirectory(store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(shard1Digest), [1, 2, 3, 4]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(shard2Digest), [5, 6, 7, 8]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(onnxCfgDigest), [9, 10]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(onnxWeightsDigest), [11, 12, 13]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(audioCfgDigest), [14, 15]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(audioWeightsDigest), [16, 17, 18]);

            // 1. Legacy split GGUF presentation (directory named after shard 1 digest).
            var splitRef = ModelReference.Parse("hf:org/split-model:Q4_K_M");
            var splitManifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/split-model",
                Revision = "rev-split",
                Quantization = "Q4_K_M",
                PulledAt = DateTimeOffset.UnixEpoch,
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "Q4_K_M/m-00001-of-00002.gguf", shard1Digest, 4),
                    new ModelLayer(ModelLayerRole.Model, "Q4_K_M/m-00002-of-00002.gguf", shard2Digest, 4),
                ],
            };
            await store.WriteAsync(splitRef, splitManifest);
            var legacySplitDir = ArtifactIdentity.GetLegacySplitDirectory(store.Layout, splitManifest)!;
            Directory.CreateDirectory(legacySplitDir);
            File.Copy(store.Blobs.GetPath(shard1Digest), Path.Combine(legacySplitDir, "m-00001-of-00002.gguf"));
            File.Copy(store.Blobs.GetPath(shard2Digest), Path.Combine(legacySplitDir, "m-00002-of-00002.gguf"));

            // 2. Legacy ONNX presentation.
            var onnxRef = ModelReference.Parse("hf:org/onnx-model:cuda-int4");
            var onnxManifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/onnx-model",
                Revision = "rev-onnx",
                PulledAt = DateTimeOffset.UnixEpoch,
                Format = ModelArtifactFormat.OnnxGenAiDirectory,
                OnnxRoot = "cuda/cuda-int4",
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4/genai_config.json", onnxCfgDigest, 2),
                    new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4/model.onnx", onnxWeightsDigest, 3),
                ],
            };
            await store.WriteAsync(onnxRef, onnxManifest);
            var legacyOnnxDir = ModelDirectory.GetLegacyDirectory(store.Layout, onnxManifest);
            Directory.CreateDirectory(legacyOnnxDir);
            File.Copy(store.Blobs.GetPath(onnxCfgDigest), Path.Combine(legacyOnnxDir, "genai_config.json"));
            File.Copy(store.Blobs.GetPath(onnxWeightsDigest), Path.Combine(legacyOnnxDir, "model.onnx"));

            // 3. Legacy AudioCpp presentation.
            var audioRef = ModelReference.Parse("hf:org/audio-model:latest");
            var audioManifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/audio-model",
                Revision = "rev-audio",
                PulledAt = DateTimeOffset.UnixEpoch,
                Format = ModelArtifactFormat.AudioCppDirectory,
                DirectoryRoot = "v1",
                RuntimeFamily = "qwen3_tts",
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "v1/config.json", audioCfgDigest, 2),
                    new ModelLayer(ModelLayerRole.Model, "v1/weights.gguf", audioWeightsDigest, 3),
                ],
            };
            await store.WriteAsync(audioRef, audioManifest);
            var legacyAudioDir = ModelDirectory.GetLegacyDirectory(store.Layout, audioManifest);
            Directory.CreateDirectory(legacyAudioDir);
            File.Copy(store.Blobs.GetPath(audioCfgDigest), Path.Combine(legacyAudioDir, "config.json"));
            File.Copy(store.Blobs.GetPath(audioWeightsDigest), Path.Combine(legacyAudioDir, "weights.gguf"));

            foreach (var (reference, manifest, expectedPath, canonicalDir) in new[]
            {
                (splitRef, splitManifest, Path.Combine(legacySplitDir, "m-00001-of-00002.gguf"), SplitModel.GetDirectory(store.Layout, splitManifest)),
                (onnxRef, onnxManifest, legacyOnnxDir, ModelDirectory.GetDirectory(store.Layout, onnxManifest)),
                (audioRef, audioManifest, legacyAudioDir, ModelDirectory.GetDirectory(store.Layout, audioManifest)),
            })
            {
                using var output = new StringWriter();
                var reporter = new ConsoleReporter(output, interactive: false);

                var acquired = await ModelAcquisition.AcquireAsync(
                    context,
                    reporter,
                    reference,
                    "run",
                    acceptLicense: false,
                    CancellationToken.None);
                var located = await ModelLocator.LocateAsync(store, reference.ToString());
                var artifacts = ModelAcquisition.Artifacts(context, manifest);

                Assert.IsNotNull(acquired);
                Assert.IsNotNull(located);
                Assert.IsTrue(acquired.WasAlreadyStored);
                Assert.AreEqual(expectedPath, acquired.ModelPath);
                Assert.AreEqual(located.Value.Artifacts.ModelPath, acquired.ModelPath);
                Assert.AreEqual(located.Value.Artifacts.ModelPath, artifacts.ModelPath);
                Assert.IsFalse(Directory.Exists(canonicalDir), "verified legacy presentation must not trigger rematerialization");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
