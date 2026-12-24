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
        try
        {
            var store = new ModelStore(root);
            var manifest = SplitManifest();

            WriteBlob(store, Digest('a'), 10);
            WriteBlob(store, Digest('b'), 20);
            WriteBlob(store, Digest('c'), 30);

            var results = SplitModel.Materialize(store.Layout, store.Blobs, manifest);

            var supportsHardLinks = OperatingSystem.IsWindows()
                && Path.GetPathRoot(Path.GetFullPath(root)) is { Length: > 0 } rootPath
                && new DriveInfo(rootPath).DriveFormat is "NTFS" or "ReFS";

            if (supportsHardLinks)
            {
                Assert.IsTrue(results.All(r => r == SplitModel.Presentation.Linked));
            }
            else
            {
                Assert.IsTrue(results.All(r => r == SplitModel.Presentation.Copied));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void CompositeIdentity_CoversOrderedShardsAndProjectorConsistently()
    {
        var root = TempRoot();
        try
        {
            var layout = new ModelStoreLayout(root);

            var splitA = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", Digest('b'), 20));
            var splitDifferentSecond = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", Digest('c'), 20));
            var splitReordered = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", Digest('b'), 20),
                new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", Digest('a'), 10));
            var splitWithProjector1 = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", Digest('b'), 20),
                new ModelLayer(ModelLayerRole.Projector, "mmproj-F16.gguf", Digest('d'), 5));
            var splitWithProjector2 = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", Digest('b'), 20),
                new ModelLayer(ModelLayerRole.Projector, "mmproj-F16.gguf", Digest('e'), 5));
            var singleWithProjector = Manifest(
                new ModelLayer(ModelLayerRole.Model, "m.gguf", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Projector, "mmproj-F16.gguf", Digest('d'), 5));

            Assert.AreNotEqual(splitA.ModelDigest, splitDifferentSecond.ModelDigest);
            Assert.AreNotEqual(SplitModel.GetDirectory(layout, splitA), SplitModel.GetDirectory(layout, splitDifferentSecond));
            Assert.AreNotEqual(splitA.ModelDigest, splitReordered.ModelDigest);
            Assert.AreNotEqual(splitA.ModelDigest, splitWithProjector1.ModelDigest);
            Assert.AreNotEqual(splitWithProjector1.ModelDigest, splitWithProjector2.ModelDigest);
            Assert.AreNotEqual(Digest('a'), singleWithProjector.ModelDigest);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task LocateAsync_AcceptsVerifiedLegacySplitDirectoryAndRejectsCollidingOne()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifestA = Manifest(
                new ModelLayer(ModelLayerRole.Model, "Kimi-00001-of-00002.gguf", Digest('a'), 4),
                new ModelLayer(ModelLayerRole.Model, "Kimi-00002-of-00002.gguf", Digest('b'), 4));
            var manifestB = Manifest(
                new ModelLayer(ModelLayerRole.Model, "Kimi-00001-of-00002.gguf", Digest('a'), 4),
                new ModelLayer(ModelLayerRole.Model, "Kimi-00002-of-00002.gguf", Digest('c'), 4));

            Directory.CreateDirectory(store.Layout.BlobsPath);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(Digest('a')), [1, 1, 1, 1]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(Digest('b')), [2, 2, 2, 2]);
            await File.WriteAllBytesAsync(store.Layout.GetBlobPath(Digest('c')), [3, 3, 3, 3]);

            await store.WriteAsync(ModelReference.Parse("hf:org/repo:a"), manifestA);
            await store.WriteAsync(ModelReference.Parse("hf:org/repo:b"), manifestB);

            // Populate legacy split directory (named only after shard 1) with manifestA's shards.
            var legacyDir = ArtifactIdentity.GetLegacySplitDirectory(store.Layout, manifestA)!;
            Directory.CreateDirectory(legacyDir);
            File.Copy(store.Blobs.GetPath(Digest('a')), Path.Combine(legacyDir, "Kimi-00001-of-00002.gguf"));
            File.Copy(store.Blobs.GetPath(Digest('b')), Path.Combine(legacyDir, "Kimi-00002-of-00002.gguf"));

            // Manifest A matches legacy directory bytes -> verified and reused without rematerializing.
            var locatedA = await ModelLocator.LocateAsync(store, "hf:org/repo:a");
            Assert.IsNotNull(locatedA);
            Assert.AreEqual(legacyDir, Path.GetDirectoryName(locatedA.Value.Artifacts.ModelPath));

            // Manifest B collides with legacy directory (wrong shard 2 bytes) -> must NOT reuse legacyDir!
            var locatedB = await ModelLocator.LocateAsync(store, "hf:org/repo:b");
            Assert.IsNotNull(locatedB);
            Assert.AreEqual(SplitModel.GetDirectory(store.Layout, manifestB), Path.GetDirectoryName(locatedB.Value.Artifacts.ModelPath));
            CollectionAssert.AreEqual(
                new byte[] { 3, 3, 3, 3 },
                await File.ReadAllBytesAsync(Path.Combine(SplitModel.GetDirectory(store.Layout, manifestB), "Kimi-00002-of-00002.gguf")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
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
