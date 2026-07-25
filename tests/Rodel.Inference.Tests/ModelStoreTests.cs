using System.Security.Cryptography;
using System.Text;

using Rodel.Inference.Core;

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

        var path = await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest);

        Assert.IsTrue(store.Blobs.Contains(digest));
        Assert.AreEqual(digest.Replace(':', '-'), Path.GetFileName(path));
    }

    [TestMethod]
    public async Task ImportAsync_RejectsContentThatDoesNotMatchItsDigest()
    {
        var store = new ModelStore(_root);
        var wrong = DigestOf("something else");

        await Assert.ThrowsAsync<InvalidDataException>(async () =>
            await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), wrong));

        // The bad bytes must not survive: a later resume would otherwise build on corrupt content.
        Assert.IsFalse(store.Blobs.Contains(wrong));
        Assert.IsFalse(File.Exists(store.Blobs.GetStagingPath(wrong)));
    }

    [TestMethod]
    public async Task PublishAsync_IsIdempotentWhenTheBlobAlreadyExists()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("weights");
        await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest);

        // Simulates a second download of the same content finishing after the first.
        var staging = store.Blobs.GetStagingPath(digest);
        await File.WriteAllBytesAsync(staging, "weights"u8.ToArray());

        var path = await store.Blobs.PublishAsync(staging, digest);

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

        await store.WriteAsync(reference, manifest);
        var read = await store.ReadAsync(reference);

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

        Assert.IsNull(await store.ReadAsync(ModelReference.Parse("hf:nobody/nothing:Q4_K_M")));
    }

    [TestMethod]
    public async Task List_ReturnsStoredNamesAcrossSources()
    {
        var store = new ModelStore(_root);
        var layer = new ModelLayer(ModelLayerRole.Model, "m.gguf", DigestOf("w"), 1);

        await store.WriteAsync(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"), Manifest("a", layer));
        await store.WriteAsync(ModelReference.Parse("ms:unsloth/Qwen3.6-27B-GGUF:Q4_K_M"), Manifest("b", layer));

        var names = store.List().Select(r => r.ToString()).OrderBy(s => s, StringComparer.Ordinal).ToArray();

        CollectionAssert.AreEqual(ExpectedStoredNames, names);
    }

    [TestMethod]
    public async Task RemoveAsync_KeepsBlobsAnotherNameStillReferences()
    {
        // The property that makes name/content separation worth having: two tags sharing a weights
        // file store it once, and deleting one must not delete bytes the other needs.
        var store = new ModelStore(_root);
        var shared = DigestOf("shared weights");
        await store.Blobs.ImportAsync(new MemoryStream(Encoding.UTF8.GetBytes("shared weights")), shared);

        var layer = new ModelLayer(ModelLayerRole.Model, "m.gguf", shared, 14);
        var first = ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL");
        var second = ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:latest");

        await store.WriteAsync(first, Manifest("unsloth/Qwen3.6-27B-GGUF", layer));
        await store.WriteAsync(second, Manifest("unsloth/Qwen3.6-27B-GGUF", layer));

        var removed = await store.RemoveAsync(first);

        Assert.AreEqual(0, removed.Count);
        Assert.IsTrue(store.Blobs.Contains(shared));

        var removedSecond = await store.RemoveAsync(second);

        CollectionAssert.AreEqual(new[] { shared }, removedSecond.ToArray());
        Assert.IsFalse(store.Blobs.Contains(shared));
    }

    [TestMethod]
    public async Task RemoveAsync_IgnoresAnUnknownName()
    {
        var store = new ModelStore(_root);

        Assert.AreEqual(0, (await store.RemoveAsync(ModelReference.Parse("hf:nobody/nothing:x"))).Count);
    }

    [TestMethod]
    public void GetManifestPath_SeparatesSourcesButNotContent()
    {
        var store = new ModelStore(_root);

        var hf = store.GetManifestPath(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"));
        var ms = store.GetManifestPath(ModelReference.Parse("ms:unsloth/Qwen3.6-27B-GGUF:IQ4_NL"));

        Assert.AreNotEqual(hf, ms);
        StringAssert.Contains(hf, Path.Combine("hf", "unsloth", "Qwen3.6-27B-GGUF", "IQ4_NL"));
        StringAssert.Contains(ms, Path.Combine("ms", "unsloth", "Qwen3.6-27B-GGUF", "IQ4_NL"));
    }

    [TestMethod]
    public void GetManifestPath_DefaultsAMissingTagToLatest()
    {
        var store = new ModelStore(_root);

        StringAssert.Contains(
            store.GetManifestPath(ModelReference.Parse("hf:unsloth/Qwen3.6-27B-GGUF")),
            "latest");
    }

    [TestMethod]
    public async Task ComputeDigestAsync_MatchesTheKnownDigestOfItsContent()
    {
        var store = new ModelStore(_root);
        var digest = DigestOf("weights");
        var path = await store.Blobs.ImportAsync(new MemoryStream("weights"u8.ToArray()), digest);

        Assert.AreEqual(digest, await BlobStore.ComputeDigestAsync(path));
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
}
