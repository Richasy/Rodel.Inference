// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// The index degrades; it never fails. ollama #8873 (78 reactions) is a registry incident during
/// which users could not run models already on their disks, because discovery and execution were
/// the same code path.
/// </summary>
[TestClass]
public sealed class ModelIndexCacheTests
{
    private static readonly Uri Endpoint = new("https://example.invalid/model-index.json");

    private static ModelIndex Index(DateTimeOffset generatedAt, params string[] aliases) =>
        new(
            ModelIndex.CurrentSchemaVersion,
            generatedAt,
            [.. aliases.Select(alias => new IndexedModel(
                alias,
                "hf",
                $"unsloth/{alias}-GGUF",
                $"Qwen/{alias}",
                "apache-2.0",
                [new IndexedQuantization("Q4_K_M", $"{alias}-Q4_K_M.gguf", 1024)]))]);

    private static string Serialize(ModelIndex index) => JsonSerializer.Serialize(index, ModelIndexJson.Write);

    private sealed class StubHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        public List<HttpRequestMessage> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            Requests.Add(request);
            return Task.FromResult(respond(request));
        }
    }

    private static HttpResponseMessage Json(string body, string? etag = null)
    {
        var response = new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(body, Encoding.UTF8, "application/json"),
        };

        if (etag is not null)
        {
            response.Headers.ETag = new System.Net.Http.Headers.EntityTagHeaderValue(etag);
        }

        return response;
    }

    private static string TempDirectory()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-index-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    [TestMethod]
    public async Task GetAsync_FetchesAndCachesWhenNothingIsStored()
    {
        var directory = TempDirectory();
        var handler = new StubHandler(_ => Json(Serialize(Index(DateTimeOffset.UtcNow, "qwen3.6-27b")), "\"v1\""));
        using var http = new HttpClient(handler);

        var cache = new ModelIndexCache(http, Endpoint, directory);
        var state = await cache.GetAsync();

        Assert.AreEqual(IndexOrigin.Network, state.Origin);
        Assert.IsNotNull(state.Index.Find("qwen3.6-27b"));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "model-index.json")));

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public async Task GetAsync_SendsTheStoredEntityTagOnTheNextRefresh()
    {
        var directory = TempDirectory();
        var handler = new StubHandler(request =>
            request.Headers.IfNoneMatch.Count > 0
                ? new HttpResponseMessage(HttpStatusCode.NotModified)
                : Json(Serialize(Index(DateTimeOffset.UtcNow, "qwen3.6-27b")), "\"v1\""));

        using var http = new HttpClient(handler);
        var cache = new ModelIndexCache(http, Endpoint, directory);

        await cache.GetAsync(force: true);
        var second = await cache.GetAsync(force: true);

        Assert.AreEqual(2, handler.Requests.Count);
        Assert.AreEqual("\"v1\"", handler.Requests[1].Headers.IfNoneMatch.Single().Tag);
        Assert.AreEqual(IndexOrigin.Cache, second.Origin);
        Assert.IsNotNull(second.Index.Find("qwen3.6-27b"));

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public async Task GetAsync_DoesNotRefreshWhileTheCachedCopyIsFresh()
    {
        var directory = TempDirectory();
        var handler = new StubHandler(_ => Json(Serialize(Index(DateTimeOffset.UtcNow, "qwen3.6-27b"))));
        using var http = new HttpClient(handler);

        var cache = new ModelIndexCache(http, Endpoint, directory);
        await cache.GetAsync();
        await cache.GetAsync();

        Assert.AreEqual(1, handler.Requests.Count);

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public async Task GetAsync_FallsBackToTheCachedCopyWhenTheNetworkFails()
    {
        var directory = TempDirectory();
        var stored = Index(DateTimeOffset.UtcNow.AddDays(-30), "qwen3.6-27b");
        await File.WriteAllTextAsync(Path.Combine(directory, "model-index.json"), Serialize(stored));

        var handler = new StubHandler(_ => throw new HttpRequestException("no route to host"));
        using var http = new HttpClient(handler);

        var cache = new ModelIndexCache(http, Endpoint, directory);
        var state = await cache.GetAsync();

        Assert.AreEqual(IndexOrigin.Cache, state.Origin);
        Assert.IsNotNull(state.Index.Find("qwen3.6-27b"), "a failed refresh must not lose the answer");
        StringAssert.Contains(state.Failure, "no route to host");
        Assert.IsTrue(state.IsStale);

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public async Task GetAsync_RefusesAnIndexWrittenByANewerBuild()
    {
        var directory = TempDirectory();
        var future = $$"""{"schemaVersion": 99, "generatedAt": "2026-01-01T00:00:00+00:00", "models": []}""";
        var handler = new StubHandler(_ => Json(future));
        using var http = new HttpClient(handler);

        var cache = new ModelIndexCache(http, Endpoint, directory);
        var state = await cache.GetAsync();

        StringAssert.Contains(state.Failure, "schema version 99");
        Assert.IsFalse(File.Exists(Path.Combine(directory, "model-index.json")), "it must not be cached");

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public void GetOffline_ReadsTheCachedCopyWithoutTouchingTheNetwork()
    {
        var directory = TempDirectory();
        var stored = Index(DateTimeOffset.UtcNow.AddHours(-2), "gemma-4-12b-it");
        File.WriteAllText(Path.Combine(directory, "model-index.json"), Serialize(stored));

        var handler = new StubHandler(_ => throw new InvalidOperationException("the network must not be used"));
        using var http = new HttpClient(handler);

        var state = new ModelIndexCache(http, Endpoint, directory).GetOffline();

        Assert.AreEqual(IndexOrigin.Cache, state.Origin);
        Assert.IsNotNull(state.Index.Find("gemma-4-12b-it"));
        Assert.IsFalse(state.IsStale);

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public void GetOffline_TreatsADamagedCacheAsAbsent()
    {
        var directory = TempDirectory();
        File.WriteAllText(Path.Combine(directory, "model-index.json"), "{ not json");

        using var http = new HttpClient(new StubHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)));
        var state = new ModelIndexCache(http, Endpoint, directory).GetOffline();

        Assert.AreNotEqual(IndexOrigin.Cache, state.Origin);

        Directory.Delete(directory, recursive: true);
    }

    [TestMethod]
    public void Find_IsCaseInsensitive()
    {
        // ollama #10121 is a model listed by one spelling and reported missing under another.
        var index = Index(DateTimeOffset.UtcNow, "qwen3.6-27b");

        Assert.IsNotNull(index.Find("Qwen3.6-27B"));
        Assert.IsNotNull(index.Find("QWEN3.6-27B"));
    }

    [TestMethod]
    public void Search_MatchesTheAliasAndTheBaseModel()
    {
        var index = Index(DateTimeOffset.UtcNow, "qwen3.6-27b", "gemma-4-12b-it");

        Assert.AreEqual(1, index.Search("gemma").Count);
        Assert.AreEqual(1, index.Search("Qwen/qwen3.6-27b").Count);
        Assert.AreEqual(0, index.Search("llama").Count);
    }

    [TestMethod]
    public void Age_IsDescribedRatherThanHidden()
    {
        var fresh = new IndexState(Index(DateTimeOffset.UtcNow, "a"), IndexOrigin.Network, TimeSpan.Zero, null);
        var old = new IndexState(
            Index(DateTimeOffset.UtcNow, "a"),
            IndexOrigin.Snapshot,
            TimeSpan.FromDays(40),
            null);

        StringAssert.Contains(fresh.ToString(), "refreshed just now");
        StringAssert.Contains(old.ToString(), "40 day(s)");
        Assert.IsTrue(old.IsStale);
    }

    [TestMethod]
    public async Task GetAsync_Records304ValidationFreshnessAcrossCalls()
    {
        var directory = TempDirectory();
        try
        {
            var clock = new AdjustableTimeProvider(new DateTimeOffset(2026, 6, 1, 12, 0, 0, TimeSpan.Zero));
            var staleCrawl = Index(clock.GetUtcNow().AddDays(-2), "qwen3.6-27b");
            await File.WriteAllTextAsync(Path.Combine(directory, "model-index.json"), Serialize(staleCrawl));
            await File.WriteAllTextAsync(Path.Combine(directory, "model-index.etag"), "\"v1\"");

            var handler = new StubHandler(_ => new HttpResponseMessage(HttpStatusCode.NotModified));
            using var http = new HttpClient(handler);
            var cache = new ModelIndexCache(http, Endpoint, directory, clock);

            // First call revalidates because GeneratedAt is 2 days old -> 304 records validation at t0.
            var first = await cache.GetAsync();
            Assert.AreEqual(IndexOrigin.Cache, first.Origin);
            Assert.AreEqual(1, handler.Requests.Count);

            // Within RefreshInterval of validation (t0 + 1h), even a new cache instance skips network.
            clock.Advance(TimeSpan.FromHours(1));
            var secondCache = new ModelIndexCache(http, Endpoint, directory, clock);
            var second = await secondCache.GetAsync();
            Assert.AreEqual(IndexOrigin.Cache, second.Origin);
            Assert.AreEqual(1, handler.Requests.Count, "304 validation timestamp must keep cache fresh within RefreshInterval");

            // After RefreshInterval elapses (t0 + 13h), it revalidates again.
            clock.Advance(TimeSpan.FromHours(12));
            _ = await secondCache.GetAsync();
            Assert.AreEqual(2, handler.Requests.Count);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [TestMethod]
    public async Task GetAsync_PropagatesCallerCancellationInsteadOfDegrading()
    {
        var directory = TempDirectory();
        try
        {
            var stored = Index(DateTimeOffset.UtcNow.AddDays(-2), "qwen3.6-27b");
            await File.WriteAllTextAsync(Path.Combine(directory, "model-index.json"), Serialize(stored));

            using var cts = new CancellationTokenSource();
            var handler = new CancelingHandler(cts);
            using var http = new HttpClient(handler);
            var cache = new ModelIndexCache(http, Endpoint, directory);

            await Assert.ThrowsAsync<OperationCanceledException>(async () =>
                await cache.GetAsync(force: true, cancellationToken: cts.Token));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [TestMethod]
    public async Task ReadBoundedPrefixAsync_EnforcesHardCapWhenServerIgnoresRangeWithHttp200()
    {
        const int Cap = 4096;
        const long LyingBodyLength = 100L * 1024 * 1024;
        var stream = new VirtualHugeStream(LyingBodyLength, "GGUF-HEADER"u8.ToArray());

        using var handler = new StubHandler(_ =>
        {
            var content = new StreamContent(stream);
            content.Headers.ContentLength = LyingBodyLength;
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
        });
        using var http = new HttpClient(handler);

        var prefix = await ModelIndexCrawler.ReadBoundedPrefixAsync(
            http,
            new Uri("https://example.invalid/huge.gguf"),
            Cap,
            CancellationToken.None);

        Assert.IsNotNull(prefix);
        Assert.AreEqual(Cap, prefix.Length);
        Assert.IsLessThanOrEqualTo(Cap, stream.BytesRead, "crawler must stop copying at maxBytes when HTTP 200 ignores Range");
        Assert.AreEqual("GGUF-HEADER", Encoding.ASCII.GetString(prefix, 0, "GGUF-HEADER".Length));
    }

    [TestMethod]
    public async Task ModelIndexCrawler_BuildAsync_CapsBytesReadWhenServerIgnoresRangeWithHttp200()
    {
        const long LyingBodyLength = 100L * 1024 * 1024;
        var stream = new VirtualHugeStream(LyingBodyLength, "GGUF-HEADER"u8.ToArray());

        using var handler = new StubHandler(_ =>
        {
            var content = new StreamContent(stream);
            content.Headers.ContentLength = LyingBodyLength;
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
        });
        using var http = new HttpClient(handler);

        var artifact = new ModelArtifact(
            ModelSourceId.HuggingFace,
            "unsloth/Qwen3.6-27B-GGUF",
            "abc123",
            "Qwen/Qwen3.6-27B",
            ModelRelation.Quantized,
            "apache-2.0",
            1000,
            [new ModelFile("Qwen3.6-27B-Q4_K_M.gguf", LyingBodyLength, new string('a', 64))]);
        var source = new SingleArtifactSource(artifact);
        var crawler = new ModelIndexCrawler([source], headers: new PrefixHeaderReader(), http: http);

        var report = await crawler.BuildAsync(10, DateTimeOffset.UtcNow);
        var model = report.Index.Models.Single();

        Assert.IsNotNull(model.Fit);
        Assert.AreEqual("qwen3", model.Fit.Architecture);
        Assert.IsLessThanOrEqualTo(
            16L * 1024 * 1024,
            stream.BytesRead,
            "BuildAsync must enforce the 16 MB prefix cap even when the server ignores Range with HTTP 200");
    }

    private sealed class PrefixHeaderReader : IModelHeaderReader
    {
        public IndexedFit? Read(ReadOnlySpan<byte> prefix) =>
            prefix.Length >= 11 && prefix[..11].SequenceEqual("GGUF-HEADER"u8)
                ? new IndexedFit("qwen3", 32, 4096, 8, 128, 128, 32768)
                : null;
    }

    private sealed class SingleArtifactSource(ModelArtifact artifact) : IModelSource
    {
        public ModelSourceId Id => artifact.Source;

        public ValueTask<ModelArtifact?> GetArtifactAsync(string repository, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<ModelArtifact?>(string.Equals(repository, artifact.Repository, StringComparison.Ordinal) ? artifact : null);

        public ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(string query, int limit = 20, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<IReadOnlyList<ModelSearchResult>>([]);

        public ValueTask<string?> GetBaseModelAsync(string repository, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<string?>(null);

        public ValueTask<IReadOnlyList<ModelListing>> ListAsync(int limit, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<IReadOnlyList<ModelListing>>(
            [
                new ModelListing(artifact.Source, artifact.Repository, artifact.Downloads, artifact.BaseModel, artifact.Relation),
            ]);

        public Uri GetDownloadUri(string repository, string revision, string filePath) =>
            new($"https://example.invalid/{repository}/{revision}/{filePath}");

        public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
            ValueTask.FromResult<TimeSpan?>(TimeSpan.FromMilliseconds(1));
    }

    [TestMethod]
    public async Task EmbeddedModelIndex_LoadIsSafeUnderConcurrentCalls()
    {
        var results = await Task.WhenAll(
            Enumerable.Range(0, 8).Select(_ => Task.Run(EmbeddedModelIndex.Load)));

        foreach (var item in results)
        {
            Assert.AreSame(results[0], item);
        }
    }

    private sealed class AdjustableTimeProvider(DateTimeOffset start) : TimeProvider
    {
        private DateTimeOffset _now = start;

        public override DateTimeOffset GetUtcNow() => _now;

        public void Advance(TimeSpan delta) => _now += delta;
    }

    private sealed class CancelingHandler(CancellationTokenSource cts) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            cts.Cancel();
            cancellationToken.ThrowIfCancellationRequested();
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK));
        }
    }

    private sealed class VirtualHugeStream(long totalLength, byte[] prefix) : Stream
    {
        private long _position;

        public long BytesRead { get; private set; }

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => totalLength;

        public override long Position
        {
            get => _position;
            set => throw new NotSupportedException();
        }

        public override int Read(byte[] buffer, int offset, int count) =>
            Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> buffer)
        {
            var remaining = totalLength - _position;
            if (remaining <= 0)
            {
                return 0;
            }

            var toRead = (int)Math.Min(buffer.Length, remaining);
            buffer[..toRead].Clear();
            if (_position < prefix.Length)
            {
                var copy = (int)Math.Min(toRead, prefix.Length - _position);
                prefix.AsSpan((int)_position, copy).CopyTo(buffer);
            }

            _position += toRead;
            BytesRead += toRead;
            return toRead;
        }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) =>
            ValueTask.FromResult(Read(buffer.Span));

        public override void Flush() => throw new NotSupportedException();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
