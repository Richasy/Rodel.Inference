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
}
