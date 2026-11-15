// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.LlamaCpp;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>Protects current upstream release indirection and atomic verified CUDA dependency acquisition without executing fixture binaries.</summary>
[TestClass]
public sealed class CurrentCudaPayloadTests
{
    /// <summary>
    /// A version release may point at a binary build; its separately shipped CUDA runtime must be verified and published together.
    /// A corrupt companion must not leave an executable installation or disturb an older installed build.
    /// </summary>
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task VersionMarkerAndCudaCompanion_PublishOnlyTheCompleteVerifiedBuild(bool corruptCompanion)
    {
        var payload = new LlamaCppPayloadId("win", "cuda-13.4", "x64");
        var mainName = payload.ToAssetName("b11748");
        const string companionName = "cudart-llama-bin-win-cuda-13.4-x64.zip";
        var main = Archive("nested/" + LlamaCppPayloadStore.ServerFileName, "server fixture");
        var companion = Archive("cudart64_13.dll", "CUDA dependency fixture");
        using var http = new HttpClient(new Feed(mainName, companionName, main, companion, corruptCompanion));
        var root = Path.Combine(Path.GetTempPath(), "rin-current-cuda-" + Guid.NewGuid().ToString("N"));
        var old = Path.Combine(root, "b10181-win-cuda-13.3-x64");
        Directory.CreateDirectory(old);
        await File.WriteAllTextAsync(Path.Combine(old, LlamaCppPayloadStore.ServerFileName), "older working build", TestContext.CancellationToken);
        try
        {
            var store = new LlamaCppPayloadStore(http, root);
            Assert.AreEqual("b11748", await store.GetLatestBuildAsync(TestContext.CancellationToken));
            if (corruptCompanion)
            {
                await Assert.ThrowsAsync<InvalidDataException>(async () =>
                    await store.InstallAsync(payload, "b11748", cancellationToken: TestContext.CancellationToken));
                Assert.IsNull(store.Find(payload, "b11748"));
                Assert.IsFalse(Directory.Exists(store.GetInstallDirectory(payload, "b11748") + ".partial"));
            }
            else
            {
                var installed = await store.InstallAsync(payload, "b11748", cancellationToken: TestContext.CancellationToken);
                Assert.AreEqual("server fixture", await File.ReadAllTextAsync(installed.ServerPath, TestContext.CancellationToken));
                Assert.AreEqual("CUDA dependency fixture", await File.ReadAllTextAsync(
                    Path.Combine(Path.GetDirectoryName(installed.ServerPath)!, "cudart64_13.dll"), TestContext.CancellationToken));
                Assert.HasCount(2, PayloadRecord.Read(installed.Directory)!.Assets);
            }

            Assert.AreEqual("older working build", await File.ReadAllTextAsync(
                Path.Combine(old, LlamaCppPayloadStore.ServerFileName), TestContext.CancellationToken));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    private static byte[] Archive(string path, string text)
    {
        using var output = new MemoryStream();
        using (var zip = new ZipArchive(output, ZipArchiveMode.Create, leaveOpen: true))
        using (var writer = new StreamWriter(zip.CreateEntry(path).Open(), Encoding.UTF8))
            writer.Write(text);
        return output.ToArray();
    }

    private sealed class Feed(string mainName, string companionName, byte[] main, byte[] companion, bool corrupt) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("/latest", StringComparison.Ordinal))
                return Json(new { tag_name = "v0.7.0", assets = new[] { Asset("nightly-tag.txt", "b11748\n"u8.ToArray()) } });
            if (path.EndsWith("/nightly-tag.txt", StringComparison.Ordinal))
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("b11748\n") });
            if (path.EndsWith("/tags/b11748", StringComparison.Ordinal))
                return Json(new { tag_name = "b11748", assets = new[] { Asset(mainName, main), Asset(companionName, companion) } });
            var body = path.EndsWith("/" + mainName, StringComparison.Ordinal) ? main
                : corrupt ? "corrupted companion"u8.ToArray() : companion;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) });
        }

        private static object Asset(string name, byte[] bytes) => new
        {
            name,
            browser_download_url = "https://assets.example/" + name,
            size = bytes.Length,
            digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(bytes)),
        };

        private static Task<HttpResponseMessage> Json(object value) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(JsonSerializer.Serialize(value), Encoding.UTF8, "application/json"),
        });
    }

    /// <summary>Gets or sets the deadline for fixture asset acquisition and file cleanup.</summary>
    public TestContext TestContext { get; set; } = null!;
}
