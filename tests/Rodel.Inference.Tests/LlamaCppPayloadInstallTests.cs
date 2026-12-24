// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.LlamaCpp;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Installing a backend payload, against a release feed that is served rather than reached.
/// </summary>
/// <remarks>
/// The pure check has its own tests; this covers what the store does with the answer, which is the
/// part that touches the disk. The refusal cases matter most: an archive that failed verification
/// must leave nothing behind that a later run, or a person, could mistake for an installed backend.
/// </remarks>
[TestClass]
public sealed class LlamaCppPayloadInstallTests
{
    private static readonly LlamaCppPayloadId Payload = new("win", "cpu", "x64");

    [TestMethod]
    public async Task InstallAsync_RefusesContentThatDoesNotMatchThePublishedDigest()
    {
        var body = Encoding.UTF8.GetBytes("this is not the archive upstream published");
        using var http = Serve(Digest(new string('a', 64)), body.Length, body);

        var root = TempRoot();
        try
        {
            var store = new LlamaCppPayloadStore(http, root);

            var failure = await Assert.ThrowsExactlyAsync<InvalidDataException>(
                async () => await store.InstallAsync(Payload, "b10107"));

            Assert.IsTrue(failure.Message.Contains("Refusing to install", StringComparison.Ordinal));
            Assert.IsTrue(
                failure.Message.Contains("hash to", StringComparison.Ordinal),
                "the message must name what actually arrived, not only that something was wrong.");

            // A rejected download that stays on disk is a cache of bad bytes.
            Assert.AreEqual(0, Directory.GetDirectories(root).Length, "nothing may survive a refusal.");
            Assert.IsNull(store.Find(Payload, "b10107"));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task InstallAsync_ReportsATruncatedTransferRatherThanCorruption()
    {
        var body = Encoding.UTF8.GetBytes("short");
        using var http = Serve(Digest(new string('b', 64)), declaredSize: 5000, body);

        var root = TempRoot();
        try
        {
            var store = new LlamaCppPayloadStore(http, root);

            var failure = await Assert.ThrowsExactlyAsync<InvalidDataException>(
                async () => await store.InstallAsync(Payload, "b10107"));

            Assert.IsTrue(
                failure.Message.Contains("ended after 5 of 5000 bytes", StringComparison.Ordinal),
                $"expected a short-transfer finding, got: {failure.Message}");

            Assert.IsTrue(
                failure.Message.Contains("connection dropped", StringComparison.Ordinal),
                "a dropped connection and a rewritten download need different remedies.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task InstallAsync_RefusesAnAssetTheReleaseDoesNotDescribe()
    {
        // The model store already refuses a blob no registry will describe. A backend payload is the
        // stronger case: it is executed rather than read.
        var body = Encoding.UTF8.GetBytes("anything");
        using var http = Serve(digest: null, body.Length, body);

        var root = TempRoot();
        try
        {
            var store = new LlamaCppPayloadStore(http, root);

            var failure = await Assert.ThrowsExactlyAsync<InvalidDataException>(
                async () => await store.InstallAsync(Payload, "b10107"));

            Assert.IsTrue(failure.Message.Contains("does not publish a digest", StringComparison.Ordinal));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task InstallAsync_RefusesADigestInAnAlgorithmThisProjectDoesNotAccept()
    {
        var body = Encoding.UTF8.GetBytes("anything");
        using var http = Serve("md5:5d41402abc4b2a76b9719d911017c592", body.Length, body);

        var root = TempRoot();
        try
        {
            var store = new LlamaCppPayloadStore(http, root);

            var failure = await Assert.ThrowsExactlyAsync<InvalidDataException>(
                async () => await store.InstallAsync(Payload, "b10107"));

            Assert.IsTrue(failure.Message.Contains("not a sha256 digest", StringComparison.Ordinal));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public void ReadRecord_ReportsAbsenceRatherThanInventingAnAnswer()
    {
        var root = TempRoot();
        try
        {
            // A payload installed before verification existed has no record. "Cannot say" and
            // "not verified" are different answers and only one of them is true.
            Assert.IsNull(PayloadRecord.Read(root));

            File.WriteAllText(Path.Combine(root, "rin-payload.json"), "{ this is not json");
            Assert.IsNull(PayloadRecord.Read(root));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task InstallAsync_DeduplicatesConcurrentInstallsThroughPayloadInstallTransaction()
    {
        var archive = CreateValidArchive();
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
        var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var downloadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var handler = new GatedReleaseHandler(digest, archive, downloadStarted, gate);
        using var http = new HttpClient(handler);

        var root = TempRoot();
        try
        {
            var store = new LlamaCppPayloadStore(http, root);

            var first = store.InstallAsync(Payload, "b10107").AsTask();
            await downloadStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));

            var second = store.InstallAsync(Payload, "b10107").AsTask();
            gate.TrySetResult();

            var results = await Task.WhenAll(first, second).WaitAsync(TimeSpan.FromSeconds(10));

            Assert.AreEqual(1, handler.DownloadCount, "Second concurrent installer must reuse committed payload after lock.");
            Assert.AreEqual(results[0].ServerPath, results[1].ServerPath);
            Assert.IsTrue(File.Exists(results[0].ServerPath));
            Assert.IsNotNull(PayloadRecord.Read(results[0].Directory));
        }
        finally
        {
            Cleanup(root);
        }
    }

    private static byte[] CreateValidArchive()
    {
        using var output = new MemoryStream();
        using (var zip = new ZipArchive(output, ZipArchiveMode.Create, leaveOpen: true))
        using (var writer = new StreamWriter(zip.CreateEntry(LlamaCppPayloadStore.ServerFileName).Open(), Encoding.UTF8))
        {
            writer.Write("server fixture");
        }

        return output.ToArray();
    }

    private sealed class GatedReleaseHandler(
        string digest,
        byte[] archive,
        TaskCompletionSource downloadStarted,
        TaskCompletionSource releaseGate) : HttpMessageHandler
    {
        private int _downloads;

        public int DownloadCount => Volatile.Read(ref _downloads);

        protected override async Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var asset = Payload.ToAssetName("b10107");

            if (request.RequestUri!.Host == "api.github.com")
            {
                var json = $$"""
                    {
                      "tag_name": "b10107",
                      "assets": [
                        {
                          "name": "{{asset}}",
                          "browser_download_url": "https://objects.example/{{asset}}",
                          "size": {{archive.Length}},
                          "digest": "{{digest}}"
                        }
                      ]
                    }
                    """;

                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(json, Encoding.UTF8, "application/json"),
                };
            }

            Interlocked.Increment(ref _downloads);
            downloadStarted.TrySetResult();
            await releaseGate.Task.WaitAsync(cancellationToken).ConfigureAwait(false);

            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(archive),
            };
        }
    }

    private static string Digest(string hex) => "sha256:" + hex;

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-payload-tests-" + Guid.NewGuid().ToString("N"));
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
            // A temp directory that outlives a test run is not a test failure.
        }
    }

    private static HttpClient Serve(string? digest, long declaredSize, byte[] body) =>
        new(new ReleaseHandler(digest, declaredSize, body));

    /// <summary>Answers the release feed and the download from memory.</summary>
    private sealed class ReleaseHandler(string? digest, long declaredSize, byte[] body) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var asset = Payload.ToAssetName("b10107");

            if (request.RequestUri!.Host == "api.github.com")
            {
                var quoted = digest is null ? "null" : $"\"{digest}\"";
                var json = $$"""
                    {
                      "tag_name": "b10107",
                      "assets": [
                        {
                          "name": "{{asset}}",
                          "browser_download_url": "https://objects.example/{{asset}}",
                          "size": {{declaredSize}},
                          "digest": {{quoted}}
                        }
                      ]
                    }
                    """;

                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(json, Encoding.UTF8, "application/json"),
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(body),
            });
        }
    }
}
