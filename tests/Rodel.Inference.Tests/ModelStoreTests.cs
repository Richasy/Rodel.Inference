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

    public TestContext TestContext { get; set; } = null!;
}
