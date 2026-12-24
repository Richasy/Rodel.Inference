// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelStoreTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize() =>
        _root = Path.Combine(Path.GetTempPath(), "rodel-inference-store-tests", Guid.NewGuid().ToString("N"));

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private static string DigestOf(string content) =>
        "sha256:" + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(content)));

    private static readonly string[] ExpectedStoredNames =
    [
        "hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL",
        "ms:unsloth/Qwen3.6-27B-GGUF:Q4_K_M",
    ];

    private static ModelManifest Manifest(string repository, params ModelLayer[] layers) => new()
    {
        Source = ModelSourceId.HuggingFace,
        Repository = repository,
        Revision = "35d986509c6f1379e57ac27e9edaf2b10343d080",
        Quantization = "IQ4_NL",
        BaseModel = "Qwen/Qwen3.6-27B",
        License = "apache-2.0",
        PulledAt = DateTimeOffset.UtcNow,
        Layers = layers,
    };

    [TestMethod]
    public async Task ImportAsync_PublishesContentUnderItsDigest()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("weights");

        var path = await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest, TestContext.CancellationToken);

        Assert.IsTrue(store.Blobs.Contains(digest));
        Assert.AreEqual(digest.Replace(':', '-'), Path.GetFileName(path));
    }

    [TestMethod]
    public async Task ImportAsync_RejectsContentThatDoesNotMatchItsDigest()
    {
        var store = new ModelStore(_root);
        var wrong = DigestOf("something else");

        await Assert.ThrowsAsync<InvalidDataException>(async () =>
            await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), wrong, TestContext.CancellationToken));

        // The bad bytes must not survive: a later resume would otherwise build on corrupt content.
        Assert.IsFalse(store.Blobs.Contains(wrong));
        Assert.IsFalse(File.Exists(store.Blobs.GetStagingPath(wrong)));
    }

    [TestMethod]
    public async Task PublishAsync_IsIdempotentWhenTheBlobAlreadyExists()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("weights");
        await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest, TestContext.CancellationToken);

        // Simulates a second download of the same content finishing after the first.
        var staging = store.Blobs.GetStagingPath(digest);
        await File.WriteAllBytesAsync(staging, "weights"u8.ToArray(), TestContext.CancellationToken);

        var path = await store.Blobs.PublishAsync(staging, digest, TestContext.CancellationToken);

        Assert.IsTrue(File.Exists(path));
        Assert.IsFalse(File.Exists(staging));
    }

    [TestMethod]
    public async Task WriteAndReadRoundTripAManifest()
    {
        var store = new ModelStore(_root);
        var reference = ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL");
        var manifest = Manifest(
            "unsloth/Qwen3.6-27B-GGUF",
            new ModelLayer(ModelLayerRole.Model, "Qwen3.6-27B-IQ4_NL.gguf", DigestOf("w"), 16071772384));

        await store.WriteAsync(reference, manifest, TestContext.CancellationToken);
        var read = await store.ReadAsync(reference, TestContext.CancellationToken);

        Assert.IsNotNull(read);
        Assert.AreEqual("unsloth/Qwen3.6-27B-GGUF", read.Repository);
        Assert.AreEqual("35d986509c6f1379e57ac27e9edaf2b10343d080", read.Revision);
        Assert.AreEqual("apache-2.0", read.License);
        Assert.AreEqual("Qwen/Qwen3.6-27B", read.BaseModel);
        Assert.AreEqual(16071772384, read.TotalSizeBytes);
    }

    [TestMethod]
    public async Task ReadAsync_ReturnsNullForAnUnknownName()
    {
        var store = new ModelStore(_root);

        Assert.IsNull(await store.ReadAsync(ModelReference.Parse("hf:nobody/nothing:Q4_K_M"), TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task List_ReturnsStoredNamesAcrossSources()
    {
        var store = new ModelStore(_root);
        var layer = new ModelLayer(ModelLayerRole.Model, "m.gguf", DigestOf("w"), 1);

        await store.WriteAsync(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"), Manifest("a", layer), TestContext.CancellationToken);
        await store.WriteAsync(ModelReference.Parse("ms:unsloth/Qwen3.6-27B-GGUF:Q4_K_M"), Manifest("b", layer), TestContext.CancellationToken);

        var names = store.List().Select(r => r.ToString()).OrderBy(s => s, StringComparer.Ordinal).ToArray();

        Assert.AreSequenceEqual(ExpectedStoredNames, names);
    }

    [TestMethod]
    public async Task RemoveAsync_KeepsBlobsAnotherNameStillReferences()
    {
        // The property that makes name/content separation worth having: two tags sharing a weights
        // file store it once, and deleting one must not delete bytes the other needs.
        var store = new ModelStore(_root);
        var shared = DigestOf("shared weights");
        await store.Blobs.ImportAsync(new MemoryStream(Encoding.UTF8.GetBytes("shared weights")), shared, TestContext.CancellationToken);

        var layer = new ModelLayer(ModelLayerRole.Model, "m.gguf", shared, 14);
        var first = ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL");
        var second = ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:latest");

        await store.WriteAsync(first, Manifest("unsloth/Qwen3.6-27B-GGUF", layer), TestContext.CancellationToken);
        await store.WriteAsync(second, Manifest("unsloth/Qwen3.6-27B-GGUF", layer), TestContext.CancellationToken);

        var removed = await store.RemoveAsync(first, TestContext.CancellationToken);

        Assert.IsEmpty(removed);
        Assert.IsTrue(store.Blobs.Contains(shared));

        var removedSecond = await store.RemoveAsync(second, TestContext.CancellationToken);

        Assert.AreSequenceEqual(new[] { shared }, removedSecond.ToArray());
        Assert.IsFalse(store.Blobs.Contains(shared));
    }

    /// <summary>A collector and a verified publisher must both wait for the same cross-process filesystem lease.</summary>
    [TestMethod]
    public async Task CommitAndRemove_SerializeSharedBlobReachability()
    {
        var store = new ModelStore(_root);
        var other = new ModelStore(_root);
        var digest = DigestOf("shared");
        await store.Blobs.ImportAsync(new MemoryStream("shared"u8.ToArray()), digest, TestContext.CancellationToken);
        var manifest = Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "model.gguf", digest, 6));
        var oldName = ModelReference.Parse("hf:owner/model:old");
        var newName = ModelReference.Parse("hf:owner/model:new");
        await store.WriteAsync(oldName, manifest, TestContext.CancellationToken);
        Task<bool> commit;
        Task<IReadOnlyList<string>> remove;
        using (var externalLease = new FileStream(Path.Combine(_root, ".mutation.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None))
        {
            commit = other.CommitAsync(newName, manifest, TestContext.CancellationToken).AsTask();
            remove = store.RemoveAsync(oldName, TestContext.CancellationToken).AsTask();
            Assert.IsFalse(commit.IsCompleted, "Publication bypassed another process's lease.");
            Assert.IsFalse(remove.IsCompleted, "Collection bypassed another process's lease.");
        }

        var published = false;
        try { await commit; published = true; }
        catch (FileNotFoundException) { /* Collection won; publication must refuse the missing content. */ }
        await remove;
        var stored = await other.ReadAsync(newName, TestContext.CancellationToken);
        Assert.AreEqual(published, stored is not null);
        if (published) Assert.IsTrue(store.Blobs.Contains(digest), "A successful publication lost its shared weights.");
    }

    /// <summary>Final publication rechecks draft tag identity under the lease, even if two acquisitions passed the earlier cache check.</summary>
    [TestMethod]
    public async Task CommitAsync_RejectsDraftKindAndExactFileCollisions()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("head");
        await store.Blobs.ImportAsync(new MemoryStream("head"u8.ToArray()), digest, TestContext.CancellationToken);
        var reference = ModelReference.Parse("hf:owner/model:head");
        var manifest = Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "head.gguf", digest, 4)) with { IsDraft = true };
        await store.CommitAsync(reference, manifest, TestContext.CancellationToken);
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () => await store.CommitAsync(reference, manifest with { IsDraft = false }, TestContext.CancellationToken));
        var different = manifest with { Layers = [manifest.Layers[0] with { Path = "different.gguf" }] };
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () => await store.CommitAsync(reference, different, TestContext.CancellationToken));
        Assert.AreEqual("head.gguf", (await store.ReadAsync(reference, TestContext.CancellationToken))!.GetModelLayer().Path);
    }

    /// <summary>Cancelled contention leaves the existing model intact and releases no other process's ownership.</summary>
    [TestMethod]
    public async Task RemoveAsync_CanCancelWaitingForMutationLease()
    {
        var store = new ModelStore(_root);
        var reference = ModelReference.Parse("hf:owner/model:current");
        await store.WriteAsync(reference, Manifest("owner/model"), TestContext.CancellationToken);
        using var externalLease = new FileStream(Path.Combine(_root, ".mutation.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(TestContext.CancellationToken);
        var removal = store.RemoveAsync(reference, cancellation.Token).AsTask();
        cancellation.Cancel();
        await Assert.ThrowsAsync<OperationCanceledException>(() => removal);
        Assert.IsNotNull(await store.ReadAsync(reference, TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task RemoveAsync_IgnoresAnUnknownName()
    {
        var store = new ModelStore(_root);

        Assert.IsEmpty(await store.RemoveAsync(ModelReference.Parse("hf:nobody/nothing:x"), TestContext.CancellationToken));
    }

    [TestMethod]
    public void GetManifestPath_SeparatesSourcesButNotContent()
    {
        var store = new ModelStore(_root);

        var hf = store.GetManifestPath(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"));
        var ms = store.GetManifestPath(ModelReference.Parse("ms:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"));

        Assert.AreNotEqual(hf, ms);
        Assert.Contains(Path.Combine("hf", "unsloth", "Qwen3.6-27B-GGUF", "IQ4_NL"), hf);
        Assert.Contains(Path.Combine("ms", "unsloth", "Qwen3.6-27B-GGUF", "IQ4_NL"), ms);
    }

    [TestMethod]
    public void GetManifestPath_DefaultsAMissingTagToLatest()
    {
        var store = new ModelStore(_root);

        Assert.Contains(
            "latest",
            store.GetManifestPath(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF")));
    }

    [TestMethod]
    public async Task ComputeDigestAsync_MatchesTheKnownDigestOfItsContent()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("weights");
        var path = await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest, TestContext.CancellationToken);

        Assert.AreEqual(digest, await BlobStore.ComputeDigestAsync(path, TestContext.CancellationToken));
    }

    [TestMethod]
    public void GetPath_ThrowsForAnAbsentBlob()
    {
        var store = new ModelStore(_root);

        Assert.Throws<FileNotFoundException>(() => store.Blobs.GetPath(DigestOf("absent")));
    }

    [TestMethod]
    public void GetStagingPath_RejectsAMalformedDigest()
    {
        var store = new ModelStore(_root);

        Assert.Throws<ArgumentException>(() => store.Blobs.GetStagingPath("sha256:../escape"));
    }

    [TestMethod]
    public async Task TmpTag_IsListedReadAndProtectedFromGcAndCollision()
    {
        var store = new ModelStore(_root);
        var tmpDigest = DigestOf("tmp-tag-weights");
        var plainDigest = DigestOf("plain-tag-weights");
        await store.Blobs.ImportAsync(new MemoryStream("tmp-tag-weights"u8.ToArray()), tmpDigest, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("plain-tag-weights"u8.ToArray()), plainDigest, TestContext.CancellationToken);

        var tmpRef = ModelReference.Parse("hf:owner/model:v1.tmp");
        var plainRef = ModelReference.Parse("hf:owner/model:v1");

        await store.CommitAsync(
            tmpRef,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "v1-tmp.gguf", tmpDigest, 15)),
            TestContext.CancellationToken);
        await store.CommitAsync(
            plainRef,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "v1.gguf", plainDigest, 17)),
            TestContext.CancellationToken);

        var listed = store.List().Select(r => r.ToString()).ToArray();
        CollectionAssert.Contains(listed, "hf:owner/model:v1.tmp");
        CollectionAssert.Contains(listed, "hf:owner/model:v1");

        // Removing the sibling tag must keep the '.tmp' tag's blob intact.
        var removed = await store.RemoveAsync(plainRef, TestContext.CancellationToken);
        Assert.AreSequenceEqual(new[] { plainDigest }, removed.ToArray());
        Assert.IsTrue(store.Blobs.Contains(tmpDigest));
        Assert.IsNotNull(await store.ReadAsync(tmpRef, TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task AcquisitionPin_ProtectsInFlightBlobFromConcurrentGcUntilReleased()
    {
        var store = new ModelStore(_root);
        var sharedDigest = DigestOf("in-flight-shared");
        var oldRef = ModelReference.Parse("hf:owner/model:old");

        await store.Blobs.ImportAsync(new MemoryStream("in-flight-shared"u8.ToArray()), sharedDigest, TestContext.CancellationToken);
        await store.CommitAsync(
            oldRef,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "m.gguf", sharedDigest, 16)),
            TestContext.CancellationToken);

        // Simulate an active acquisition pinning the blob before its own CommitAsync runs.
        using (var acquisition = store.BeginAcquisition())
        {
            acquisition.Pin(sharedDigest);

            var removed = await store.RemoveAsync(oldRef, TestContext.CancellationToken);
            Assert.IsEmpty(removed);
            Assert.IsTrue(store.Blobs.Contains(sharedDigest), "active acquisition pin must protect blob during RemoveAsync");

            var gcWhilePinned = await store.CollectGarbageAsync(TestContext.CancellationToken);
            Assert.IsTrue(gcWhilePinned.ScanComplete);
            Assert.IsEmpty(gcWhilePinned.RemovedBlobs);
            Assert.IsTrue(store.Blobs.Contains(sharedDigest), "active acquisition pin must protect blob during mark-and-sweep GC");
        }

        // Also simulate a stale unlocked pin left behind by a crashed process.
        Directory.CreateDirectory(store.Layout.PinsPath);
        ModelStoreLayout.TryNormalizeDigest(sharedDigest, out var normalized);
        var stalePin = Path.Combine(store.Layout.PinsPath, $"{normalized}.{Guid.NewGuid():N}.pin");
        await File.WriteAllBytesAsync(stalePin, [], TestContext.CancellationToken);

        var gcAfterRelease = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsTrue(gcAfterRelease.ScanComplete);
        Assert.AreSequenceEqual(new[] { sharedDigest }, gcAfterRelease.RemovedBlobs.ToArray());
        Assert.IsFalse(store.Blobs.Contains(sharedDigest));
        Assert.IsFalse(File.Exists(stalePin), "stale pin from crashed owner must be cleaned up");
    }

    [TestMethod]
    public async Task CommitAsync_ReclaimsSupersededBlobsAndPresentationsOnReplacement()
    {
        var store = new ModelStore(_root);
        var shard1V1 = DigestOf("v1-shard-1");
        var shard2V1 = DigestOf("v1-shard-2");
        var shard2V2 = DigestOf("v2-shard-2");

        await store.Blobs.ImportAsync(new MemoryStream("v1-shard-1"u8.ToArray()), shard1V1, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("v1-shard-2"u8.ToArray()), shard2V1, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("v2-shard-2"u8.ToArray()), shard2V2, TestContext.CancellationToken);

        var reference = ModelReference.Parse("hf:owner/model:Q4_K_M");
        var manifestV1 = Manifest(
            "owner/model",
            new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", shard1V1, 10),
            new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", shard2V1, 10));
        var manifestV2 = Manifest(
            "owner/model",
            new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", shard1V1, 10),
            new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", shard2V2, 10));

        await store.CommitAsync(reference, manifestV1, TestContext.CancellationToken);
        var dirV1 = SplitModel.GetDirectory(store.Layout, manifestV1);
        Assert.IsTrue(Directory.Exists(dirV1));

        await store.CommitAsync(reference, manifestV2, TestContext.CancellationToken);
        var dirV2 = SplitModel.GetDirectory(store.Layout, manifestV2);

        Assert.IsTrue(store.Blobs.Contains(shard1V1), "shared shard 1 must survive replacement");
        Assert.IsTrue(store.Blobs.Contains(shard2V2), "new shard 2 must survive replacement");
        Assert.IsFalse(store.Blobs.Contains(shard2V1), "superseded shard 2 must be reclaimed");
        Assert.IsFalse(Directory.Exists(dirV1), "superseded presentation directory must be reclaimed");
        Assert.IsTrue(Directory.Exists(dirV2), "new presentation directory must exist");
    }

    [TestMethod]
    public async Task GarbageCollection_AbortsSweepWhenManifestScanIsIncomplete()
    {
        var store = new ModelStore(_root);
        var digestA = DigestOf("model-a");
        var digestB = DigestOf("model-b");
        await store.Blobs.ImportAsync(new MemoryStream("model-a"u8.ToArray()), digestA, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("model-b"u8.ToArray()), digestB, TestContext.CancellationToken);

        var refA = ModelReference.Parse("hf:owner/model:a");
        var refB = ModelReference.Parse("hf:owner/model:b");
        await store.CommitAsync(refA, Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "a.gguf", digestA, 7)), TestContext.CancellationToken);
        await store.CommitAsync(refB, Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "b.gguf", digestB, 7)), TestContext.CancellationToken);

        // Corrupt manifest B so the manifest scan cannot prove reachability.
        await File.WriteAllTextAsync(store.GetManifestPath(refB), "{ corrupt json", TestContext.CancellationToken);

        var removed = await store.RemoveAsync(refA, TestContext.CancellationToken);
        Assert.IsEmpty(removed, "RemoveAsync must not sweep blobs on an incomplete manifest scan");
        Assert.IsTrue(store.Blobs.Contains(digestA));
        Assert.IsTrue(store.Blobs.Contains(digestB));

        var gc = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsFalse(gc.ScanComplete);
        Assert.IsEmpty(gc.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(digestA));
        Assert.IsTrue(store.Blobs.Contains(digestB));
    }

    [TestMethod]
    public async Task CommitAsync_PreservesBlobsAcrossAlternateDigestSpellings()
    {
        var store = new ModelStore(_root);
        var lowerColon = DigestOf("shared-spelling-weights");
        var hex = lowerColon["sha256:".Length..];
        var upperHyphen = "sha256-" + hex.ToUpperInvariant();
        var upperColon = "sha256:" + hex.ToUpperInvariant();

        await store.Blobs.ImportAsync(
            new MemoryStream("shared-spelling-weights"u8.ToArray()),
            lowerColon,
            TestContext.CancellationToken);

        var reference = ModelReference.Parse("hf:owner/model:Q4_K_M");
        await store.CommitAsync(
            reference,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "m.gguf", lowerColon, 23)),
            TestContext.CancellationToken);

        // Replacing the manifest with an alternate legal spelling (sha256- / uppercase) for the
        // exact same blob must NEVER reclaim that still-referenced blob.
        await store.CommitAsync(
            reference,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "m.gguf", upperHyphen, 23)),
            TestContext.CancellationToken);
        Assert.IsTrue(store.Blobs.Contains(lowerColon), "blob must survive sha256: -> sha256- replacement");

        var gcAfterHyphen = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsTrue(gcAfterHyphen.ScanComplete);
        Assert.IsEmpty(gcAfterHyphen.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(lowerColon));

        await store.CommitAsync(
            reference,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "m.gguf", upperColon, 23)),
            TestContext.CancellationToken);
        Assert.IsTrue(store.Blobs.Contains(lowerColon), "blob must survive sha256- -> sha256: replacement");

        // Removing a sibling tag that uses a different spelling must still preserve the shared blob.
        var sibling = ModelReference.Parse("hf:owner/model:alt");
        await store.CommitAsync(
            sibling,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "m.gguf", lowerColon, 23)),
            TestContext.CancellationToken);

        var removed = await store.RemoveAsync(sibling, TestContext.CancellationToken);
        Assert.IsEmpty(removed);
        Assert.IsTrue(store.Blobs.Contains(lowerColon));
    }

    [TestMethod]
    public async Task GarbageCollection_AbortsSafelyOnManifestWithNullLayersOrNullLayerElement()
    {
        var store = new ModelStore(_root);
        var digestA = DigestOf("healthy-a");
        var digestB = DigestOf("healthy-b");
        await store.Blobs.ImportAsync(new MemoryStream("healthy-a"u8.ToArray()), digestA, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("healthy-b"u8.ToArray()), digestB, TestContext.CancellationToken);

        var refA = ModelReference.Parse("hf:owner/model:a");
        var refB = ModelReference.Parse("hf:owner/model:b");
        var refCorrupt = ModelReference.Parse("hf:owner/model:corrupt");

        await store.CommitAsync(refA, Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "a.gguf", digestA, 9)), TestContext.CancellationToken);
        await store.CommitAsync(refB, Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "b.gguf", digestB, 9)), TestContext.CancellationToken);

        var corruptPath = store.GetManifestPath(refCorrupt);
        Directory.CreateDirectory(Path.GetDirectoryName(corruptPath)!);

        // Case 1: valid JSON that deserializes with Layers == null.
        await File.WriteAllTextAsync(
            corruptPath,
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":null}""",
            TestContext.CancellationToken);

        var gcNullLayers = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsFalse(gcNullLayers.ScanComplete);
        Assert.IsEmpty(gcNullLayers.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(digestA));
        Assert.IsTrue(store.Blobs.Contains(digestB));

        // Sibling publish/remove must not throw NullReferenceException and must abort reclamation safely.
        var removedA = await store.RemoveAsync(refA, TestContext.CancellationToken);
        Assert.IsEmpty(removedA);
        Assert.IsTrue(store.Blobs.Contains(digestA));
        Assert.IsTrue(store.Blobs.Contains(digestB));

        // Case 2: valid JSON that deserializes with a null element inside Layers.
        await File.WriteAllTextAsync(
            corruptPath,
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            TestContext.CancellationToken);

        var gcNullElement = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsFalse(gcNullElement.ScanComplete);
        Assert.IsEmpty(gcNullElement.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(digestB));

        // Re-publishing refA while the corrupt sibling exists must still succeed without throwing.
        await store.CommitAsync(refA, Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "a.gguf", digestA, 9)), TestContext.CancellationToken);
        Assert.IsNotNull(await store.ReadAsync(refA, TestContext.CancellationToken));
    }

    [TestMethod]
    public async Task RemoveAsync_RemovesCorruptManifestWithNullLayersOrNullLayerElementWithoutThrowing()
    {
        var store = new ModelStore(_root);
        var digestHealthy = DigestOf("healthy-sibling");
        await store.Blobs.ImportAsync(new MemoryStream("healthy-sibling"u8.ToArray()), digestHealthy, TestContext.CancellationToken);

        var refHealthy = ModelReference.Parse("hf:owner/model:healthy");
        var refCorrupt = ModelReference.Parse("hf:owner/model:corrupt");
        await store.CommitAsync(
            refHealthy,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "healthy.gguf", digestHealthy, 15)),
            TestContext.CancellationToken);

        string[] corruptPayloads =
        [
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            $$"""{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[{"Role":"Model","Path":"healthy.gguf","Digest":"{{digestHealthy}}","SizeBytes":15},null]}""",
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":null}""",
            """{"schemaVersion":1,"format":"OnnxGenAiDirectory","source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[{"Role":"Model","Path":"a.gguf","Digest":"not-a-digest","SizeBytes":1},{"Role":"Model","Path":"b.gguf","Digest":"not-a-digest","SizeBytes":1}]}""",
        ];

        var corruptPath = store.GetManifestPath(refCorrupt);
        foreach (var payload in corruptPayloads)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(corruptPath)!);
            await File.WriteAllTextAsync(corruptPath, payload, TestContext.CancellationToken);

            var removed = await store.RemoveAsync(refCorrupt, TestContext.CancellationToken);

            Assert.IsEmpty(removed);
            Assert.IsFalse(File.Exists(corruptPath));
            Assert.IsNull(await store.ReadAsync(refCorrupt, TestContext.CancellationToken));
            Assert.IsTrue(store.Blobs.Contains(digestHealthy));
        }

        var gc = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsTrue(gc.ScanComplete);
        Assert.IsEmpty(gc.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(digestHealthy));
    }

    [TestMethod]
    public async Task CommitAsync_ReplacesCorruptManifestWithNullLayersOrNullLayerElementWithoutThrowing()
    {
        var store = new ModelStore(_root);
        var digestHealthy = DigestOf("healthy-sibling-replace");
        var digestReplacement = DigestOf("replacement-model");
        await store.Blobs.ImportAsync(new MemoryStream("healthy-sibling-replace"u8.ToArray()), digestHealthy, TestContext.CancellationToken);
        await store.Blobs.ImportAsync(new MemoryStream("replacement-model"u8.ToArray()), digestReplacement, TestContext.CancellationToken);

        var refHealthy = ModelReference.Parse("hf:owner/model:healthy");
        var refTarget = ModelReference.Parse("hf:owner/model:target");
        await store.CommitAsync(
            refHealthy,
            Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "healthy.gguf", digestHealthy, 23)),
            TestContext.CancellationToken);

        var replacement = Manifest("owner/model", new ModelLayer(ModelLayerRole.Model, "replacement.gguf", digestReplacement, 17));
        string[] corruptPayloads =
        [
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            $$"""{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[{"Role":"Model","Path":"healthy.gguf","Digest":"{{digestHealthy}}","SizeBytes":23},null]}""",
            """{"schemaVersion":1,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":null}""",
            """{"schemaVersion":1,"format":"OnnxGenAiDirectory","source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            """{"schemaVersion":1,"draftOnly":true,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":[null]}""",
            """{"schemaVersion":1,"draftOnly":true,"source":"HuggingFace","repository":"owner/model","revision":"r","pulledAt":"2026-01-01T00:00:00+00:00","layers":null}""",
        ];

        var targetPath = store.GetManifestPath(refTarget);
        foreach (var payload in corruptPayloads)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(targetPath)!);
            await File.WriteAllTextAsync(targetPath, payload, TestContext.CancellationToken);

            _ = await store.CommitAsync(refTarget, replacement, TestContext.CancellationToken);

            var stored = await store.ReadAsync(refTarget, TestContext.CancellationToken);
            Assert.IsNotNull(stored);
            Assert.AreEqual(digestReplacement, stored.GetModelLayer().Digest);
            Assert.IsTrue(store.Blobs.Contains(digestReplacement));
            Assert.IsTrue(store.Blobs.Contains(digestHealthy));
        }

        var gc = await store.CollectGarbageAsync(TestContext.CancellationToken);
        Assert.IsTrue(gc.ScanComplete);
        Assert.IsEmpty(gc.RemovedBlobs);
        Assert.IsTrue(store.Blobs.Contains(digestReplacement));
        Assert.IsTrue(store.Blobs.Contains(digestHealthy));
    }

    public TestContext TestContext { get; set; } = null!;
}
