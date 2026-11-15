// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// A split model is only loadable when every shard is present under the name the loader derives.
/// `llama_split_prefix` (src/llama.cpp:552) strips exactly `-%05d-of-%05d.gguf` from the path it is
/// given and fails outright on anything else, so a content-addressed name cannot be handed to it.
/// </summary>
[TestClass]
public sealed class SplitModelTests
{
    private static string Digest(char fill) => "sha256:" + new string(fill, 64);

    private static ModelManifest Manifest(params ModelLayer[] layers) => new()
    {
        Source = ModelSourceId.HuggingFace,
        Repository = "unsloth/Kimi-K2-GGUF",
        Revision = "abc123",
        Quantization = "IQ1_S",
        PulledAt = DateTimeOffset.UnixEpoch,
        Layers = layers,
    };

    private static ModelManifest SplitManifest() => Manifest(
        new ModelLayer(ModelLayerRole.Model, "IQ1_S/Kimi-K2-IQ1_S-00001-of-00003.gguf", Digest('a'), 10),
        new ModelLayer(ModelLayerRole.Model, "IQ1_S/Kimi-K2-IQ1_S-00002-of-00003.gguf", Digest('b'), 20),
        new ModelLayer(ModelLayerRole.Model, "IQ1_S/Kimi-K2-IQ1_S-00003-of-00003.gguf", Digest('c'), 30));

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-split-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void WriteBlob(ModelStore store, string digest, long size)
    {
        Directory.CreateDirectory(store.Layout.BlobsPath);
        ModelStoreLayout.TryNormalizeDigest(digest, out var normalized);
        File.WriteAllBytes(Path.Combine(store.Layout.BlobsPath, normalized), new byte[size]);
    }

    [TestMethod]
    public void IsSplit_CountsOnlyWeightsLayers()
    {
        var multimodal = Manifest(
            new ModelLayer(ModelLayerRole.Model, "model-Q4_K_M.gguf", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Projector, "mmproj-F16.gguf", Digest('b'), 5));

        Assert.IsFalse(multimodal.IsSplit, "a projector is not a shard");
        Assert.IsTrue(SplitManifest().IsSplit);
    }

    [TestMethod]
    public void GetLoadPath_HandsBackTheBlobForASingleFileModel()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = Manifest(new ModelLayer(ModelLayerRole.Model, "model-Q4_K_M.gguf", Digest('a'), 10));

        WriteBlob(store, Digest('a'), 10);

        var path = SplitModel.GetLoadPath(store.Layout, store.Blobs, manifest);

        Assert.AreEqual(store.Blobs.GetPath(Digest('a')), path);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void GetLoadPath_EndsInTheSuffixTheLoaderParses()
    {
        var root = TempRoot();
        var store = new ModelStore(root);

        var path = SplitModel.GetLoadPath(store.Layout, store.Blobs, SplitManifest());

        // llama_split_prefix returns 0 — "invalid split file name" — for anything else.
        StringAssert.EndsWith(path, "-00001-of-00003.gguf");
        Assert.AreEqual("Kimi-K2-IQ1_S-00001-of-00003.gguf", Path.GetFileName(path));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_PresentsEveryShardBesideTheFirst()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        var results = SplitModel.Materialize(store.Layout, store.Blobs, manifest);

        Assert.AreEqual(3, results.Count);

        var directory = SplitModel.GetDirectory(store.Layout, manifest);
        foreach (var index in new[] { 1, 2, 3 })
        {
            var expected = Path.Combine(directory, $"Kimi-K2-IQ1_S-{index:D5}-of-00003.gguf");
            Assert.IsTrue(File.Exists(expected), expected);
        }

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_CostsNoExtraSpaceWhenTheFilesystemHasLinks()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        var results = SplitModel.Materialize(store.Layout, store.Blobs, manifest);

        // A split model is split because it is large; copying would double tens of gigabytes to
        // solve a naming problem. The temp directory is NTFS on any machine running these tests.
        CollectionAssert.DoesNotContain(results.ToArray(), SplitModel.Presentation.Copied);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_IsIdempotent()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        SplitModel.Materialize(store.Layout, store.Blobs, manifest);
        var second = SplitModel.Materialize(store.Layout, store.Blobs, manifest);

        CollectionAssert.AreEqual(
            new[]
            {
                SplitModel.Presentation.AlreadyPresent,
                SplitModel.Presentation.AlreadyPresent,
                SplitModel.Presentation.AlreadyPresent,
            },
            second.ToArray());

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_DoesNothingForASingleFileModel()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = Manifest(new ModelLayer(ModelLayerRole.Model, "model-Q4_K_M.gguf", Digest('a'), 10));

        Assert.AreEqual(0, SplitModel.Materialize(store.Layout, store.Blobs, manifest).Count);
        Assert.IsFalse(Directory.Exists(store.Layout.SplitPath));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_ReplacesAnEntryOfTheWrongLength()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        var directory = SplitModel.GetDirectory(store.Layout, manifest);
        Directory.CreateDirectory(directory);
        File.WriteAllBytes(Path.Combine(directory, "Kimi-K2-IQ1_S-00001-of-00003.gguf"), new byte[1]);

        var results = SplitModel.Materialize(store.Layout, store.Blobs, manifest);

        Assert.AreNotEqual(SplitModel.Presentation.AlreadyPresent, results[0]);
        Assert.AreEqual(10, new FileInfo(Path.Combine(directory, "Kimi-K2-IQ1_S-00001-of-00003.gguf")).Length);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task RemoveAsync_TakesThePresentedDirectoryWithIt()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();
        var reference = ModelReference.Parse("hf:unsloth/Kimi-K2-GGUF:IQ1_S");

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        SplitModel.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var directory = SplitModel.GetDirectory(store.Layout, manifest);
        Assert.IsTrue(Directory.Exists(directory));

        await store.RemoveAsync(reference);

        Assert.IsFalse(Directory.Exists(directory), "a removed model must not leave its shards behind");

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task RemoveAsync_KeepsThePresentedDirectoryAnotherNameStillUses()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        SplitModel.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(ModelReference.Parse("hf:unsloth/Kimi-K2-GGUF:IQ1_S"), manifest);
        await store.WriteAsync(ModelReference.Parse("hf:someone/Kimi-K2-GGUF:IQ1_S"), manifest);

        await store.RemoveAsync(ModelReference.Parse("hf:unsloth/Kimi-K2-GGUF:IQ1_S"));

        Assert.IsTrue(
            Directory.Exists(SplitModel.GetDirectory(store.Layout, manifest)),
            "the second name still needs these shards");

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_RefusesAModelMissingALaterShard()
    {
        // The failure this prevents is the worst shape available: the model reports as present,
        // loads, and fails deep inside llama.cpp with a message about a file nobody asked for.
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);

        await store.WriteAsync(ModelReference.Parse("hf:unsloth/Kimi-K2-GGUF:IQ1_S"), manifest);

        Assert.IsNull(await ModelLocator.LocateAsync(store, "hf:unsloth/Kimi-K2-GGUF:IQ1_S"));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_HandsBackThePresentedPathForACompleteSplitModel()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = SplitManifest();

        WriteBlob(store, Digest('a'), 10);
        WriteBlob(store, Digest('b'), 20);
        WriteBlob(store, Digest('c'), 30);

        SplitModel.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(ModelReference.Parse("hf:unsloth/Kimi-K2-GGUF:IQ1_S"), manifest);

        var located = await ModelLocator.LocateAsync(store, "hf:unsloth/Kimi-K2-GGUF:IQ1_S");

        Assert.IsNotNull(located);
        StringAssert.EndsWith(located.Value.Artifacts.ModelPath, "-00001-of-00003.gguf");
        Assert.IsTrue(File.Exists(located.Value.Artifacts.ModelPath));

        Directory.Delete(root, recursive: true);
    }
}
