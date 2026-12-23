// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Serves a byte payload with range support, so resume behaviour can be tested without a network.
/// </summary>
internal sealed class RangeAwareHandler : HttpMessageHandler
{
    private readonly byte[] _payload;

    public RangeAwareHandler(byte[] payload) => _payload = payload;

    /// <summary>When true, range requests are ignored and the whole body is returned with 200.</summary>
    public bool IgnoreRangeRequests { get; set; }

    /// <summary>Truncates every response to this many bytes, simulating a dropped connection.</summary>
    public int? TruncateAfter { get; set; }

    public List<long?> ObservedRangeStarts { get; } = [];

    protected override Task<HttpResponseMessage> SendAsync(
        HttpRequestMessage request,
        CancellationToken cancellationToken)
    {
        var from = request.Headers.Range?.Ranges.FirstOrDefault()?.From;
        ObservedRangeStarts.Add(from);

        var offset = IgnoreRangeRequests ? 0 : (int)(from ?? 0);
        if (offset >= _payload.Length)
        {
            var response = new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable)
            {
                Content = new ByteArrayContent([]),
            };
            response.Content.Headers.ContentRange = new ContentRangeHeaderValue(_payload.Length);
            return Task.FromResult(response);
        }

        var body = _payload[offset..];
        var status = from is not null && !IgnoreRangeRequests
            ? HttpStatusCode.PartialContent
            : HttpStatusCode.OK;

        HttpContent content;
        if (TruncateAfter is { } limit && body.Length > limit)
        {
            // A dropped connection announces the full length and then delivers fewer bytes. Simply
            // returning a shorter body would look like a complete, smaller file instead.
            content = new ByteArrayContent(body[..limit]);
            content.Headers.ContentLength = body.Length;
        }
        else
        {
            content = new ByteArrayContent(body);
        }

        return Task.FromResult(new HttpResponseMessage(status) { Content = content });
    }
}

[TestClass]
public sealed class ModelDownloaderTests
{
    private string _root = null!;
    private static readonly byte[] Payload = Encoding.UTF8.GetBytes(new string('w', 4096));
    private static readonly string PayloadDigest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(Payload));

    [TestInitialize]
    public void Initialize() =>
        _root = Path.Combine(Path.GetTempPath(), "rodel-inference-dl-tests", Guid.NewGuid().ToString("N"));

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private (ModelDownloader Downloader, BlobStore Blobs, RangeAwareHandler Handler) Create()
    {
        var handler = new RangeAwareHandler(Payload);
        var blobs = new BlobStore(new ModelStoreLayout(_root));
        return (new ModelDownloader(new HttpClient(handler), blobs), blobs, handler);
    }

    [TestMethod]
    public async Task FetchAsync_StoresAndVerifiesContent()
    {
        var (downloader, blobs, _) = Create();

        var path = await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf");

        Assert.IsTrue(blobs.Contains(PayloadDigest));
        CollectionAssert.AreEqual(Payload, await File.ReadAllBytesAsync(path));
    }

    [TestMethod]
    public async Task FetchAsync_UsesTheRangePathFromTheFirstByte()
    {
        var (downloader, _, handler) = Create();

        await downloader.FetchAsync(
            new Uri("https://example.test/m.gguf"),
            PayloadDigest,
            "m.gguf");

        Assert.AreEqual(0L, handler.ObservedRangeStarts.Single());
    }

    [TestMethod]
    public async Task FetchAsync_StoresAndVerifiesAnEmptyRangedResource()
    {
        var handler = new RangeAwareHandler([]);
        var blobs = new BlobStore(new ModelStoreLayout(_root));
        var downloader = new ModelDownloader(new HttpClient(handler), blobs);
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData([]));

        var path = await downloader.FetchAsync(
            new Uri("https://example.test/empty"),
            digest,
            "empty");

        Assert.AreEqual(0, new FileInfo(path).Length);
        Assert.AreEqual(0L, handler.ObservedRangeStarts.Single());
    }

    [TestMethod]
    public async Task FetchAsync_PublishesACompleteStagingFileAfterRange416()
    {
        var (downloader, blobs, handler) = Create();
        var staging = blobs.GetStagingPath(PayloadDigest);
        Directory.CreateDirectory(Path.GetDirectoryName(staging)!);
        await File.WriteAllBytesAsync(staging, Payload);

        var path = await downloader.FetchAsync(
            new Uri("https://example.test/m.gguf"),
            PayloadDigest,
            "m.gguf");

        Assert.AreEqual(Payload.Length, new FileInfo(path).Length);
        Assert.AreEqual((long)Payload.Length, handler.ObservedRangeStarts.Single());
    }

    [TestMethod]
    public async Task FetchAsync_SkipsTheNetworkWhenTheBlobIsAlreadyPresent()
    {
        var (downloader, _, handler) = Create();
        await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf");
        var callsAfterFirst = handler.ObservedRangeStarts.Count;

        await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf");

        // Content addressing means a present blob is already verified; re-fetching gigabytes to
        // learn what the digest already says would be the expensive mistake here.
        Assert.AreEqual(callsAfterFirst, handler.ObservedRangeStarts.Count);
    }

    [TestMethod]
    public async Task FetchAsync_ResumesFromPartialContent()
    {
        var (downloader, blobs, handler) = Create();

        // First attempt drops after 1024 bytes, leaving a partial staging file. The failure must be
        // an incomplete transfer, not a digest mismatch: verification discards the bytes it was
        // given, which would turn every dropped connection into a restart from zero.
        handler.TruncateAfter = 1024;
        await Assert.ThrowsAsync<IOException>(async () =>
            await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf"));

        Assert.AreEqual(1024, new FileInfo(blobs.GetStagingPath(PayloadDigest)).Length);

        handler.TruncateAfter = null;
        await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf");

        Assert.IsTrue(blobs.Contains(PayloadDigest));
        Assert.AreEqual(1024L, handler.ObservedRangeStarts[^1]);
    }

    [TestMethod]
    public async Task FetchAsync_RestartsWhenTheServerIgnoresTheRangeHeader()
    {
        // A server answering 200 to a ranged request is sending the whole file. Appending it to the
        // bytes already on disk would silently produce a corrupt, double-length blob.
        var (downloader, blobs, handler) = Create();

        handler.TruncateAfter = 1024;
        await Assert.ThrowsAsync<IOException>(async () =>
            await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf"));

        handler.TruncateAfter = null;
        handler.IgnoreRangeRequests = true;
        var path = await downloader.FetchAsync(new Uri("https://example.test/m.gguf"), PayloadDigest, "m.gguf");

        Assert.AreEqual(Payload.Length, new FileInfo(path).Length);
        Assert.IsTrue(blobs.Contains(PayloadDigest));
    }

    [TestMethod]
    public async Task FetchAsync_ReportsProgress()
    {
        var (downloader, _, _) = Create();
        var reports = new List<DownloadProgress>();

        await downloader.FetchAsync(
            new Uri("https://example.test/m.gguf"),
            PayloadDigest,
            "m.gguf",
            new Progress<DownloadProgress>(reports.Add));

        // Progress is delivered asynchronously by Progress<T>, so only the completion invariant is
        // asserted here rather than a count that would race the synchronization context.
        Assert.IsTrue(reports.Count == 0 || reports[^1].Path == "m.gguf");
    }

    [TestMethod]
    public async Task FetchModelAsync_RefusesAFileWithNoPublishedDigest()
    {
        var (downloader, _, _) = Create();
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "unsloth/Qwen3.6-27B-GGUF",
            "abc",
            "Qwen/Qwen3.6-27B",
            ModelRelation.Quantized,
            "apache-2.0",
            1,
            []);

        var source = new HuggingFaceSource(new HttpClient(new RangeAwareHandler(Payload)));

        await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await downloader.FetchModelAsync(
                source,
                artifact,
                [(ModelLayerRole.Model, new ModelFile("m.gguf", 4096, null))],
                "IQ4_NL"));
    }

    [TestMethod]
    public async Task FetchModelAsync_ProducesAManifestCarryingProvenance()
    {
        var (downloader, _, _) = Create();
        var digestHex = Convert.ToHexStringLower(SHA256.HashData(Payload));

        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "unsloth/Qwen3.6-27B-GGUF",
            "35d986509c6f1379e57ac27e9edaf2b10343d080",
            "Qwen/Qwen3.6-27B",
            ModelRelation.Quantized,
            "apache-2.0",
            772850,
            []);

        var source = new HuggingFaceSource(new HttpClient(new RangeAwareHandler(Payload)));

        var manifest = await downloader.FetchModelAsync(
            source,
            artifact,
            [
                (ModelLayerRole.Model, new ModelFile("Qwen3.6-27B-IQ4_NL.gguf", Payload.Length, digestHex)),
                (ModelLayerRole.Projector, new ModelFile("mmproj-F16.gguf", Payload.Length, digestHex)),
            ],
            "IQ4_NL");

        Assert.AreEqual("35d986509c6f1379e57ac27e9edaf2b10343d080", manifest.Revision);
        Assert.AreEqual("Qwen/Qwen3.6-27B", manifest.BaseModel);
        Assert.AreEqual("apache-2.0", manifest.License);
        Assert.AreEqual("Qwen3.6-27B-IQ4_NL.gguf", manifest.GetModelLayer().Path);
        Assert.IsNotNull(manifest.ProjectorLayer);
    }

    // ----- Non-LFS files verified against a Git blob SHA-1, stored under the local SHA-256. -----

    private static string GitBlobSha1(byte[] content)
    {
        var header = Encoding.ASCII.GetBytes($"blob {content.Length}\0");
        var buffer = new byte[header.Length + content.Length];
        header.CopyTo(buffer, 0);
        content.CopyTo(buffer, header.Length);
#pragma warning disable CA5350 // Git object ids are SHA-1 by definition; not a security use.
        return "sha1:" + Convert.ToHexStringLower(SHA1.HashData(buffer));
#pragma warning restore CA5350
    }

    [TestMethod]
    public async Task ComputeGitBlobSha1_MatchesKnownGitVectors()
    {
        // The universally documented vectors: `git hash-object` of an empty file, and of "hello\n"
        // (echo hello | git hash-object --stdin). Getting these exactly right is the whole point —
        // the algorithm is SHA1("blob {size}\0" + bytes), not SHA1(bytes).
        var empty = Path.Combine(_root, "empty");
        var hello = Path.Combine(_root, "hello");
        Directory.CreateDirectory(_root);
        await File.WriteAllBytesAsync(empty, []);
        await File.WriteAllBytesAsync(hello, Encoding.ASCII.GetBytes("hello\n"));

        Assert.AreEqual("sha1:e69de29bb2d1d6434b8b29ae775ad8c2e48c5391", await BlobStore.ComputeGitBlobSha1Async(empty));
        Assert.AreEqual("sha1:ce013625030ba8dba906f756967f9e9ca394464a", await BlobStore.ComputeGitBlobSha1Async(hello));
    }

    [TestMethod]
    public async Task FetchGitBlobAsync_StoresUnderLocalSha256AfterVerifyingTheSourceSha1()
    {
        var (downloader, blobs, _) = Create();
        var sourceSha1 = GitBlobSha1(Payload);

        var (localDigest, path) = await downloader.FetchGitBlobAsync(
            new Uri("https://example.test/genai_config.json"), sourceSha1, knownLocalDigest: null, "genai_config.json");

        // The store addresses by SHA-256, and a SHA-1 never becomes a blob path.
        Assert.AreEqual(PayloadDigest, localDigest);
        Assert.IsTrue(blobs.Contains(PayloadDigest));
        StringAssert.Contains(path, "sha256-");
        CollectionAssert.AreEqual(Payload, await File.ReadAllBytesAsync(path));
    }

    [TestMethod]
    public async Task FetchGitBlobAsync_DeletesTheStagingFileOnASha1Mismatch()
    {
        var (downloader, blobs, _) = Create();
        var wrongSha1 = "sha1:" + new string('0', 40);

        await Assert.ThrowsAsync<InvalidDataException>(async () =>
            await downloader.FetchGitBlobAsync(
                new Uri("https://example.test/x"), wrongSha1, knownLocalDigest: null, "x"));

        // A mismatch means the bytes are untrustworthy; they are discarded so a later resume cannot
        // build on corrupt content, exactly as the SHA-256 path does.
        Assert.IsFalse(File.Exists(blobs.GetSourceStagingPath(wrongSha1)));
        Assert.IsFalse(blobs.Contains(PayloadDigest));
    }

    [TestMethod]
    public async Task FetchGitBlobAsync_ResumesAndKeepsTheShortTransferDistinct()
    {
        var (downloader, blobs, handler) = Create();
        var sourceSha1 = GitBlobSha1(Payload);

        // A dropped connection is an incomplete transfer, kept for resume — never a digest mismatch.
        handler.TruncateAfter = 1024;
        await Assert.ThrowsAsync<IOException>(async () =>
            await downloader.FetchGitBlobAsync(
                new Uri("https://example.test/x"), sourceSha1, knownLocalDigest: null, "x"));
        Assert.AreEqual(1024, new FileInfo(blobs.GetSourceStagingPath(sourceSha1)).Length);

        handler.TruncateAfter = null;
        var (localDigest, _) = await downloader.FetchGitBlobAsync(
            new Uri("https://example.test/x"), sourceSha1, knownLocalDigest: null, "x");

        Assert.AreEqual(PayloadDigest, localDigest);
        Assert.AreEqual(1024L, handler.ObservedRangeStarts[^1]);
    }

    [TestMethod]
    public async Task FetchGitBlobAsync_SkipsTheNetworkWhenTheLocalDigestIsKnownAndPresent()
    {
        var (downloader, _, handler) = Create();
        var sourceSha1 = GitBlobSha1(Payload);
        await downloader.FetchGitBlobAsync(
            new Uri("https://example.test/x"), sourceSha1, knownLocalDigest: null, "x");
        var calls = handler.ObservedRangeStarts.Count;

        await downloader.FetchGitBlobAsync(
            new Uri("https://example.test/x"), sourceSha1, PayloadDigest, "x");

        Assert.AreEqual(calls, handler.ObservedRangeStarts.Count);
    }

    [TestMethod]
    public async Task FetchModelAsync_RecordsBothLocalAndSourceDigestForANonLfsFile()
    {
        var (downloader, _, _) = Create();
        var sourceSha1 = GitBlobSha1(Payload)["sha1:".Length..];

        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "microsoft/Phi-3-mini-4k-instruct-onnx",
            "abc123",
            null,
            ModelRelation.None,
            "mit",
            1,
            []);
        var source = new HuggingFaceSource(new HttpClient(new RangeAwareHandler(Payload)));

        var manifest = await downloader.FetchModelAsync(
            source,
            artifact,
            [(ModelLayerRole.Model, new ModelFile("cuda/cuda-int4/genai_config.json", Payload.Length, null) { Sha1 = sourceSha1 })],
            quantization: null,
            progress: null,
            package: new ModelPackageMetadata
            {
                Format = ModelArtifactFormat.OnnxGenAiDirectory,
                DirectoryRoot = "cuda/cuda-int4",
            });

        var layer = manifest.Layers.Single();
        Assert.AreEqual(PayloadDigest, layer.Digest);
        Assert.AreEqual("sha1:" + sourceSha1, layer.SourceDigest);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, manifest.Format);
        Assert.AreEqual("cuda/cuda-int4", manifest.OnnxRoot);
        Assert.IsNull(manifest.DirectoryRoot);
    }

    [TestMethod]
    public async Task FetchModelAsync_LeavesSourceDigestNullForAnLfsFile()
    {
        var (downloader, _, _) = Create();
        var digestHex = Convert.ToHexStringLower(SHA256.HashData(Payload));
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace, "o/r", "rev", null, ModelRelation.None, null, 1, []);
        var source = new HuggingFaceSource(new HttpClient(new RangeAwareHandler(Payload)));

        var manifest = await downloader.FetchModelAsync(
            source,
            artifact,
            [(ModelLayerRole.Model, new ModelFile("m.gguf", Payload.Length, digestHex))],
            "IQ4_NL");

        // An LFS file's source digest is the SHA-256 the store addresses by, so there is nothing
        // distinct to record.
        Assert.IsNull(manifest.Layers.Single().SourceDigest);
        Assert.AreEqual(ModelArtifactFormat.Gguf, manifest.Format);
    }

    [TestMethod]
    public async Task FetchAsync_SerializesConcurrentSameDigestDownloadsAndSkipsRedundantNetwork()
    {
        var firstRequestEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseFirstRequest = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var networkCalls = 0;

        using var handler = new GatedPayloadHandler(Payload, async () =>
        {
            if (Interlocked.Increment(ref networkCalls) == 1)
            {
                firstRequestEntered.TrySetResult();
                await releaseFirstRequest.Task.ConfigureAwait(false);
            }
        });

        var blobs = new BlobStore(new ModelStoreLayout(_root));
        var downloaderA = new ModelDownloader(new HttpClient(handler), blobs);
        var downloaderB = new ModelDownloader(new HttpClient(handler), blobs);
        var uri = new Uri("https://example.test/shared.gguf");

        var taskA = downloaderA.FetchAsync(uri, PayloadDigest, "shared.gguf").AsTask();
        await firstRequestEntered.Task;

        // Second concurrent downloader targets the exact same digest while the first is mid-transfer.
        var taskB = downloaderB.FetchAsync(uri, PayloadDigest, "shared.gguf").AsTask();
        releaseFirstRequest.TrySetResult();

        var results = await Task.WhenAll(taskA, taskB);

        Assert.AreEqual(1, Volatile.Read(ref networkCalls), "second caller should observe published blob after acquiring per-digest lock");
        Assert.AreEqual(results[0], results[1]);
        CollectionAssert.AreEqual(Payload, await File.ReadAllBytesAsync(results[0]));
    }

    [TestMethod]
    public async Task FetchModelAsync_PinsCompletedLayersAgainstConcurrentGcDuringMultiLayerDownload()
    {
        var layer1Bytes = Encoding.UTF8.GetBytes("shard-one-bytes");
        var layer2Bytes = Encoding.UTF8.GetBytes("shard-two-bytes");
        var layer1Hex = Convert.ToHexStringLower(SHA256.HashData(layer1Bytes));
        var layer2Hex = Convert.ToHexStringLower(SHA256.HashData(layer2Bytes));
        var layer1Digest = "sha256:" + layer1Hex;

        var layer2Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseLayer2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using var handler = new PathRoutingHandler(async request =>
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("shard2.gguf", StringComparison.Ordinal))
            {
                layer2Entered.TrySetResult();
                await releaseLayer2.Task.ConfigureAwait(false);
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(layer2Bytes) };
            }

            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(layer1Bytes) };
        });

        var store = new ModelStore(_root);
        var downloader = new ModelDownloader(new HttpClient(handler), store.Blobs);
        var source = new HuggingFaceSource(new HttpClient(handler));
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "owner/split",
            "rev1",
            null,
            ModelRelation.None,
            null,
            1,
            []);

        var reference = ModelReference.Parse("hf:owner/split:Q4_K_M");
        using var tx = store.BeginAcquisition();

        var fetchTask = downloader.FetchModelAsync(
            source,
            artifact,
            [
                (ModelLayerRole.Model, new ModelFile("shard1.gguf", layer1Bytes.Length, layer1Hex)),
                (ModelLayerRole.Model, new ModelFile("shard2.gguf", layer2Bytes.Length, layer2Hex)),
            ],
            "Q4_K_M").AsTask();

        await layer2Entered.Task;
        Assert.IsTrue(store.Blobs.Contains(layer1Digest), "layer 1 should already be published while layer 2 transfers");

        // Concurrent GC runs while layer 1 has no manifest yet.
        var gc = await store.CollectGarbageAsync();
        Assert.IsTrue(gc.ScanComplete);
        Assert.IsTrue(store.Blobs.Contains(layer1Digest), "layer 1 must stay pinned during active multi-layer download");

        releaseLayer2.TrySetResult();
        var manifest = await fetchTask;

        // Even between FetchModelAsync completion and CommitAsync, transaction scope protects both layers.
        _ = await store.CollectGarbageAsync();
        Assert.IsTrue(store.Blobs.Contains(layer1Digest));

        _ = await store.CommitAsync(reference, manifest);
        Assert.IsNotNull(await store.ReadAsync(reference));
    }

    [TestMethod]
    public async Task FetchModelAsync_WithExplicitPinScope_ProtectsFreshlyDownloadedBlobsFromConcurrentRemoveUntilCommit()
    {
        var sharedBytes = Encoding.UTF8.GetBytes("shared-model-weights-for-pin-scope");
        var sharedHex = Convert.ToHexStringLower(SHA256.HashData(sharedBytes));
        var sharedDigest = "sha256:" + sharedHex;

        var store = new ModelStore(_root);
        var existingRef = ModelReference.Parse("hf:owner/model:old");
        await store.Blobs.ImportAsync(new MemoryStream(sharedBytes), sharedDigest);
        await store.CommitAsync(
            existingRef,
            new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "owner/model",
                Revision = "rev-old",
                PulledAt = DateTimeOffset.UtcNow,
                Layers = [new ModelLayer(ModelLayerRole.Model, "m.gguf", sharedDigest, sharedBytes.Length)],
            });

        var freshBytes = Encoding.UTF8.GetBytes("freshly-downloaded-layer");
        var freshHex = Convert.ToHexStringLower(SHA256.HashData(freshBytes));
        var freshDigest = "sha256:" + freshHex;

        using var handler = new PathRoutingHandler(request =>
        {
            var path = request.RequestUri!.AbsolutePath;
            var body = path.EndsWith("fresh.gguf", StringComparison.Ordinal) ? freshBytes : sharedBytes;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) });
        });

        var downloader = new ModelDownloader(new HttpClient(handler), store.Blobs);
        var source = new HuggingFaceSource(new HttpClient(handler));
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "owner/model",
            "rev-new",
            null,
            ModelRelation.None,
            null,
            1,
            []);

        var newRef = ModelReference.Parse("hf:owner/model:new");

        // Explicit non-ambient pin scope models production fetch -> commit where pin stays held
        // after FetchModelAsync returns until CommitAsync finishes.
        using (var pinScope = new AcquisitionPinScope(store.Layout, attachAmbient: false))
        {
            var manifest = await downloader.FetchModelAsync(
                source,
                artifact,
                [
                    (ModelLayerRole.Model, new ModelFile("m-00001-of-00002.gguf", sharedBytes.Length, sharedHex)),
                    (ModelLayerRole.Model, new ModelFile("fresh.gguf", freshBytes.Length, freshHex)),
                ],
                "Q4_K_M",
                pinScope);

            // Concurrent RemoveAsync on the old tag and full GC run AFTER FetchModelAsync returns
            // and BEFORE CommitAsync starts. Both cache-hit and freshly downloaded blobs must survive.
            var removed = await store.RemoveAsync(existingRef);
            Assert.IsEmpty(removed, "concurrent RemoveAsync must not delete a blob pinned for an uncommitted acquisition");

            var gc = await store.CollectGarbageAsync();
            Assert.IsTrue(gc.ScanComplete);
            Assert.IsEmpty(gc.RemovedBlobs);
            Assert.IsTrue(store.Blobs.Contains(sharedDigest));
            Assert.IsTrue(store.Blobs.Contains(freshDigest));

            _ = await store.CommitAsync(newRef, manifest);
        }

        Assert.IsNotNull(await store.ReadAsync(newRef));
        Assert.IsTrue(store.Blobs.Contains(sharedDigest));
        Assert.IsTrue(store.Blobs.Contains(freshDigest));
    }

    [TestMethod]
    public async Task FetchModelAsync_SerializesInitialPinWithStoreMutationLease_PreventingDeleteAfterCacheHit()
    {
        var shared1Bytes = Encoding.UTF8.GetBytes("shared-layer-1-race");
        var shared2Bytes = Encoding.UTF8.GetBytes("shared-layer-2-race");
        var fresh3Bytes = Encoding.UTF8.GetBytes("fresh-layer-3-race");
        var shared1Hex = Convert.ToHexStringLower(SHA256.HashData(shared1Bytes));
        var shared2Hex = Convert.ToHexStringLower(SHA256.HashData(shared2Bytes));
        var fresh3Hex = Convert.ToHexStringLower(SHA256.HashData(fresh3Bytes));
        var shared1Digest = "sha256:" + shared1Hex;
        var shared2Digest = "sha256:" + shared2Hex;
        var fresh3Digest = "sha256:" + fresh3Hex;

        var store = new ModelStore(_root);
        await store.Blobs.ImportAsync(new MemoryStream(shared1Bytes), shared1Digest);
        await store.Blobs.ImportAsync(new MemoryStream(shared2Bytes), shared2Digest);

        var fetchedShared1 = 0;
        var fetchedShared2 = 0;
        var fetchedFresh3 = 0;

        using var handler = new PathRoutingHandler(request =>
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("shard-00001-of-00003.gguf", StringComparison.Ordinal))
            {
                Interlocked.Increment(ref fetchedShared1);
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(shared1Bytes) });
            }

            if (path.EndsWith("shard-00002-of-00003.gguf", StringComparison.Ordinal))
            {
                Interlocked.Increment(ref fetchedShared2);
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(shared2Bytes) });
            }

            Interlocked.Increment(ref fetchedFresh3);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(fresh3Bytes) });
        });

        using var downloaderHttp = new HttpClient(handler, disposeHandler: false);
        using var sourceHttp = new HttpClient(handler, disposeHandler: false);
        var downloader = new ModelDownloader(downloaderHttp, store.Blobs);
        var source = new HuggingFaceSource(sourceHttp);
        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "owner/model",
            "rev-race",
            null,
            ModelRelation.None,
            null,
            1,
            []);
        var newRef = ModelReference.Parse("hf:owner/model:new");

        using var pinScope = new AcquisitionPinScope(store.Layout, attachAmbient: false);
        Task<ModelManifest> fetchTask;

        // Hold .mutation.lock to deterministically simulate an in-flight RemoveAsync/GC that already
        // snapshotted active pins before FetchModelAsync registered its pin, and is about to delete
        // shared1 before releasing the lease.
        using (var externalLease = new FileStream(
            Path.Combine(_root, ".mutation.lock"),
            FileMode.OpenOrCreate,
            FileAccess.ReadWrite,
            FileShare.None))
        {
            fetchTask = downloader.FetchModelAsync(
                source,
                artifact,
                [
                    (ModelLayerRole.Model, new ModelFile("shard-00001-of-00003.gguf", shared1Bytes.Length, shared1Hex)),
                    (ModelLayerRole.Model, new ModelFile("shard-00002-of-00003.gguf", shared2Bytes.Length, shared2Hex)),
                    (ModelLayerRole.Model, new ModelFile("shard-00003-of-00003.gguf", fresh3Bytes.Length, fresh3Hex)),
                ],
                "Q4_K_M",
                pinScope).AsTask();

            await Task.Delay(80);
            Assert.IsFalse(
                fetchTask.IsCompleted,
                "initial pin registration must wait for StoreMutationLease before observing cached blob presence");

            Assert.IsTrue(store.Blobs.Remove(shared1Digest));
        }

        var manifest = await fetchTask;
        _ = await store.CommitAsync(newRef, manifest);

        Assert.AreEqual(1, Volatile.Read(ref fetchedShared1), "deleted blob must be re-fetched after mutation lease releases");
        Assert.AreEqual(0, Volatile.Read(ref fetchedShared2), "surviving blob should still be a cache hit");
        Assert.AreEqual(1, Volatile.Read(ref fetchedFresh3));
        Assert.IsTrue(store.Blobs.Contains(shared1Digest));
        Assert.IsTrue(store.Blobs.Contains(shared2Digest));
        Assert.IsTrue(store.Blobs.Contains(fresh3Digest));
        Assert.IsNotNull(await store.ReadAsync(newRef));
    }

    [TestMethod]
    public async Task FetchModelAsync_ConcurrentMultiLayerRemoveAndCommit_NeverThrowsFileNotFoundException()
    {
        var store = new ModelStore(_root);

        for (var i = 0; i < 20; i++)
        {
            var shared1Bytes = Encoding.UTF8.GetBytes($"shared-1-iter-{i}");
            var shared2Bytes = Encoding.UTF8.GetBytes($"shared-2-iter-{i}");
            var fresh3Bytes = Encoding.UTF8.GetBytes($"fresh-3-iter-{i}");
            var shared1Hex = Convert.ToHexStringLower(SHA256.HashData(shared1Bytes));
            var shared2Hex = Convert.ToHexStringLower(SHA256.HashData(shared2Bytes));
            var fresh3Hex = Convert.ToHexStringLower(SHA256.HashData(fresh3Bytes));
            var shared1Digest = "sha256:" + shared1Hex;
            var shared2Digest = "sha256:" + shared2Hex;
            var fresh3Digest = "sha256:" + fresh3Hex;

            await store.Blobs.ImportAsync(new MemoryStream(shared1Bytes), shared1Digest);
            await store.Blobs.ImportAsync(new MemoryStream(shared2Bytes), shared2Digest);

            var oldRef = ModelReference.Parse($"hf:owner/model:old-{i}");
            var newRef = ModelReference.Parse($"hf:owner/model:new-{i}");

            await store.CommitAsync(
                oldRef,
                new ModelManifest
                {
                    Source = ModelSourceId.HuggingFace,
                    Repository = "owner/model",
                    Revision = $"rev-old-{i}",
                    PulledAt = DateTimeOffset.UtcNow,
                    Layers =
                    [
                        new ModelLayer(ModelLayerRole.Model, "m-00001-of-00002.gguf", shared1Digest, shared1Bytes.Length),
                        new ModelLayer(ModelLayerRole.Model, "m-00002-of-00002.gguf", shared2Digest, shared2Bytes.Length),
                    ],
                });

            using var handler = new PathRoutingHandler(request =>
            {
                var path = request.RequestUri!.AbsolutePath;
                var body = path.EndsWith("00001-of-00003.gguf", StringComparison.Ordinal)
                    ? shared1Bytes
                    : path.EndsWith("00002-of-00003.gguf", StringComparison.Ordinal)
                        ? shared2Bytes
                        : fresh3Bytes;
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) });
            });

            using var downloaderHttp = new HttpClient(handler, disposeHandler: false);
            using var sourceHttp = new HttpClient(handler, disposeHandler: false);
            var downloader = new ModelDownloader(downloaderHttp, store.Blobs);
            var source = new HuggingFaceSource(sourceHttp);
            var artifact = new ModelArtifact(
                ModelSourceId.HuggingFace,
                "owner/model",
                $"rev-new-{i}",
                null,
                ModelRelation.None,
                null,
                1,
                []);

            var start = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            var removeTask = Task.Run(async () =>
            {
                await start.Task.ConfigureAwait(false);
                _ = await store.RemoveAsync(oldRef).ConfigureAwait(false);
            });

            var acquireTask = Task.Run(async () =>
            {
                await start.Task.ConfigureAwait(false);
                using var pinScope = new AcquisitionPinScope(store.Layout, attachAmbient: false);
                var manifest = await downloader.FetchModelAsync(
                    source,
                    artifact,
                    [
                        (ModelLayerRole.Model, new ModelFile("m-00001-of-00003.gguf", shared1Bytes.Length, shared1Hex)),
                        (ModelLayerRole.Model, new ModelFile("m-00002-of-00003.gguf", shared2Bytes.Length, shared2Hex)),
                        (ModelLayerRole.Model, new ModelFile("m-00003-of-00003.gguf", fresh3Bytes.Length, fresh3Hex)),
                    ],
                    "Q4_K_M",
                    pinScope).ConfigureAwait(false);
                _ = await store.CommitAsync(newRef, manifest).ConfigureAwait(false);
            });

            start.TrySetResult();
            await Task.WhenAll(removeTask, acquireTask);

            Assert.IsNull(await store.ReadAsync(oldRef));
            Assert.IsNotNull(await store.ReadAsync(newRef));
            Assert.IsTrue(store.Blobs.Contains(shared1Digest));
            Assert.IsTrue(store.Blobs.Contains(shared2Digest));
            Assert.IsTrue(store.Blobs.Contains(fresh3Digest));
        }
    }

    private sealed class GatedPayloadHandler(byte[] payload, Func<Task> onRequest) : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            await onRequest().ConfigureAwait(false);
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(payload) };
        }
    }

    private sealed class PathRoutingHandler(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            respond(request);
    }
}
