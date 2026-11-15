// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// An ONNX Runtime GenAI model is presented as a directory laid out under each file's exact relative
/// path, from content-addressed blobs. The counterpart to <see cref="SplitModelTests"/> for a tree
/// of files rather than a flat set of shards.
/// </summary>
[TestClass]
public sealed class ModelDirectoryTests
{
    private static string Digest(char fill) => "sha256:" + new string(fill, 64);

    private static ModelManifest Manifest(string root, params ModelLayer[] layers) => new()
    {
        Source = ModelSourceId.HuggingFace,
        Repository = "microsoft/Phi-3-mini-4k-instruct-onnx",
        Revision = "abc123",
        PulledAt = DateTimeOffset.UnixEpoch,
        Format = ModelArtifactFormat.OnnxGenAiDirectory,
        OnnxRoot = root,
        Layers = layers,
    };

    private static ModelManifest StandardManifest() => Manifest(
        "cuda/cuda-int4-rtn-block-32",
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/genai_config.json", Digest('a'), 10),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/model.onnx", Digest('b'), 20),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/model.onnx.data", Digest('c'), 30),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/tokenizer.json", Digest('d'), 40));

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-directory-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void WriteBlob(ModelStore store, string digest, long size)
    {
        Directory.CreateDirectory(store.Layout.BlobsPath);
        ModelStoreLayout.TryNormalizeDigest(digest, out var normalized);
        File.WriteAllBytes(Path.Combine(store.Layout.BlobsPath, normalized), new byte[size]);
    }

    private static void WriteEveryBlob(ModelStore store, ModelManifest manifest)
    {
        foreach (var layer in manifest.Layers)
        {
            WriteBlob(store, layer.Digest, layer.SizeBytes);
        }
    }

    [TestMethod]
    public void Materialize_LaysEachFileOutUnderItsRelativePath()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);
        StringAssert.StartsWith(directory, store.Layout.OnnxPath, StringComparison.OrdinalIgnoreCase);

        // genai_config.json lands at the presented root, not under the repository prefix.
        Assert.IsTrue(File.Exists(Path.Combine(directory, "genai_config.json")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "model.onnx")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "model.onnx.data")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "tokenizer.json")));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_PreservesNestedSubdirectories()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = Manifest(
            "onnx",
            new ModelLayer(ModelLayerRole.Model, "onnx/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "onnx/weights/model.onnx.data", Digest('b'), 20));
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);

        Assert.IsTrue(File.Exists(Path.Combine(directory, "weights", "model.onnx.data")));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_UsesLinksNotCopiesOnNtfs()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        var results = ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

        CollectionAssert.DoesNotContain(results.ToArray(), ModelDirectory.Presentation.Copied);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_IsIdempotent()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        var second = ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

        Assert.IsTrue(second.All(r => r == ModelDirectory.Presentation.AlreadyPresent));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Identity_IsDerivedFromTheWholeFileSetNotTheConfig()
    {
        // Two variants with an identical genai_config.json but different weights must not collide.
        var a = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/model.onnx", Digest('b'), 20));
        var b = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/model.onnx", Digest('c'), 20));

        Assert.AreNotEqual(ModelDirectory.ComputeIdentity(a), ModelDirectory.ComputeIdentity(b));
    }

    [TestMethod]
    public void Identity_IsStableRegardlessOfLayerOrder()
    {
        var forward = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/a", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/b", Digest('b'), 20));
        var reversed = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/b", Digest('b'), 20),
            new ModelLayer(ModelLayerRole.Model, "v/a", Digest('a'), 10));

        Assert.AreEqual(ModelDirectory.ComputeIdentity(forward), ModelDirectory.ComputeIdentity(reversed));
    }

    [TestMethod]
    public void Materialize_RejectsTraversalDriveAndRootedPaths()
    {
        // A relative path comes from a remote registry, so it is validated before anything touches
        // disk. Each unsafe shape is refused where Materialize resolves it.
        foreach (var (root, path) in new[]
        {
            ("v", "v/../escape/x.onnx"),
            ("v", "v/sub/../../escape/x.onnx"),
            (string.Empty, "C:/windows/system32/x.onnx"),
            (string.Empty, "/etc/passwd"),
            ("v", "v/a//b.onnx"),
        })
        {
            var root2 = TempRoot();
            var store = new ModelStore(root2);
            var manifest = Manifest(root, new ModelLayer(ModelLayerRole.Model, path, Digest('a'), 10));

            Assert.ThrowsExactly<ArgumentException>(
                () => ModelDirectory.Materialize(store.Layout, store.Blobs, manifest),
                $"path '{path}' under root '{root}' should be refused");

            Directory.Delete(root2, recursive: true);
        }
    }

    [TestMethod]
    public void Materialize_AcceptsANestedRelativePath()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/weights/model.onnx.data", Digest('b'), 20));
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);

        Assert.IsTrue(File.Exists(Path.Combine(directory, "weights", "model.onnx.data")));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task RemoveAsync_TakesThePresentedDirectoryWithIt()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);
        Assert.IsTrue(Directory.Exists(directory));

        await store.RemoveAsync(reference);

        Assert.IsFalse(Directory.Exists(directory));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task RemoveAsync_KeepsADirectoryAnotherManifestStillPresents()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32"), manifest);
        await store.WriteAsync(ModelReference.Parse("hf:someone/mirror:cuda-int4-rtn-block-32"), manifest);

        await store.RemoveAsync(ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32"));

        Assert.IsTrue(Directory.Exists(ModelDirectory.GetDirectory(store.Layout, manifest)),
            "the second name presents the same file set");

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_HandsBackTheOnnxDirectoryAsTheModelPath()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var located = await ModelLocator.LocateAsync(store, reference.ToString());

        Assert.IsNotNull(located);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, located.Value.Artifacts.Format);
        Assert.IsTrue(located.Value.Artifacts.IsDirectory);
        Assert.AreEqual(ModelDirectory.GetDirectory(store.Layout, manifest), located.Value.Artifacts.ModelPath);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_RefusesAnOnnxModelMissingAFile()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");

        // Write all but the last blob.
        foreach (var layer in manifest.Layers.Take(manifest.Layers.Count - 1))
        {
            WriteBlob(store, layer.Digest, layer.SizeBytes);
        }

        await store.WriteAsync(reference, manifest);

        Assert.IsNull(await ModelLocator.LocateAsync(store, reference.ToString()));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_HandsBackAnAudioCppDirectoryAndFamily()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            Revision = "abc123",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = "qwen3_tts",
            Layers =
            [
                new ModelLayer(ModelLayerRole.Model, "config.json", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "model.safetensors", Digest('b'), 20),
            ],
        };
        var reference = ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var located = await ModelLocator.LocateAsync(store, reference.ToString());

        Assert.IsNotNull(located);
        Assert.AreEqual(ModelArtifactFormat.AudioCppDirectory, located.Value.Artifacts.Format);
        Assert.AreEqual("qwen3_tts", located.Value.Artifacts.RuntimeFamily);
        Assert.AreEqual(ModelDirectory.GetDirectory(store.Layout, manifest), located.Value.Artifacts.ModelPath);
        StringAssert.StartsWith(
            located.Value.Artifacts.ModelPath,
            store.Layout.DirectoryModelsPath,
            StringComparison.OrdinalIgnoreCase);

        Directory.Delete(root, recursive: true);
    }
}
