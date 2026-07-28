using Rodel.Inference.Payloads;

namespace Rodel.Inference.Tests;

/// <summary>
/// The note a payload leaves about what it was checked against.
/// </summary>
/// <remarks>
/// A verification that leaves no trace cannot be observed, and one that cannot be observed can stop
/// happening without anyone noticing — Foundry Local
/// <see href="https://github.com/microsoft/Foundry-Local/issues/906">#906</see> is a cache holding
/// wrong bytes that reported healthy at every step. That makes the record's readability part of the
/// check rather than a convenience, which is why the shape it had before payloads could be composed
/// from several archives is still read.
/// </remarks>
[TestClass]
public sealed class PayloadRecordTests
{
    private const string Digest = "sha256:52133a0a5a8f6035b1bdd2f89c3425ea8b742413d9bdb9a2dee30e3a1681b18c";

    [TestMethod]
    public void Read_ReturnsNull_WhenNoRecordExists()
    {
        var root = TempRoot();
        try
        {
            Assert.IsNull(PayloadRecord.Read(root));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task WriteThenRead_RoundTripsEveryArchiveAPayloadWasComposedFrom()
    {
        var root = TempRoot();
        try
        {
            // Two archives, because an ONNX Runtime payload is the generator library plus the
            // runtime it calls. A record naming only the first would describe half of what is
            // about to be executed.
            await PayloadRecord.WriteAsync(
                root,
                [
                    new PayloadAssetRecord { Asset = "one.zip", Digest = Digest, SizeBytes = 11 },
                    new PayloadAssetRecord { Asset = "two.zip", Digest = Digest, SizeBytes = 22 },
                ]);

            var record = PayloadRecord.Read(root);

            Assert.IsNotNull(record);
            Assert.AreEqual(2, record.Assets.Count);
            Assert.AreEqual("one.zip", record.Assets[0].Asset);
            Assert.AreEqual("two.zip", record.Assets[1].Asset);
            Assert.AreEqual(22, record.Assets[1].SizeBytes);
            Assert.AreEqual(Digest, record.Assets[0].Digest);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public void Read_FoldsALegacySingleAssetRecordIntoTheAssetList()
    {
        var root = TempRoot();
        try
        {
            // The shape written before a payload could be composed from several archives. Without
            // this, changing the shape would silently turn every already-verified payload on disk
            // into one reporting "cannot say", which is the security check going quiet.
            File.WriteAllText(
                Path.Combine(root, "rin-payload.json"),
                $$"""
                {
                  "asset": "llama-b10107-bin-win-cpu-x64.zip",
                  "digest": "{{Digest}}",
                  "size_bytes": 18350080,
                  "installed_at": "2026-07-01T00:00:00+00:00"
                }
                """);

            var record = PayloadRecord.Read(root);

            Assert.IsNotNull(record);
            Assert.AreEqual(1, record.Assets.Count);
            Assert.AreEqual("llama-b10107-bin-win-cpu-x64.zip", record.Assets[0].Asset);
            Assert.AreEqual(Digest, record.Assets[0].Digest);
            Assert.AreEqual(18350080, record.Assets[0].SizeBytes);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task Write_DoesNotEmitTheLegacySpelling()
    {
        var root = TempRoot();
        try
        {
            await PayloadRecord.WriteAsync(
                root,
                [new PayloadAssetRecord { Asset = "one.zip", Digest = Digest, SizeBytes = 11 }]);

            var json = File.ReadAllText(Path.Combine(root, "rin-payload.json"));

            // Asserted on the root object, because the per-archive entries nested inside it carry
            // an "asset" of their own. Read for compatibility, never written: two spellings of the
            // same fact in one file is how they come to disagree.
            using var document = System.Text.Json.JsonDocument.Parse(json);
            var properties = document.RootElement
                .EnumerateObject()
                .Select(property => property.Name)
                .ToList();

            CollectionAssert.AreEquivalent(new[] { "assets", "installed_at" }, properties, json);
        }
        finally
        {
            Cleanup(root);
        }
    }

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-payload-record-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void Cleanup(string root)
    {
        try
        {
            Directory.Delete(root, recursive: true);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }
}
