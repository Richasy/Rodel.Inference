// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>Contracts measured against llama.cpp v1.0.0 / b12359.</summary>
[TestClass]
public sealed class LlamaV1CompatibilityTests
{
    [TestMethod]
    [DataRow("version: 1.0.0-dev (build 12359, commit b1b770d90)", "b12359")]
    [DataRow("version: 1.2.3 (build 13000, commit abc)", "b13000")]
    [DataRow("version: 10176 (f5b9bd39b)", "b10176")]
    [DataRow("version: 1.0.0", null)]
    [DataRow("version: 1.0.0-dev (build unknown)", null)]
    public void Version_ReadsBuildRatherThanSemanticMajor(string text, string? expected) =>
        Assert.AreEqual(expected, LocalBackendBuild.ParseBuild(text));

    [TestMethod]
    [DataRow(42U, 128UL, "Q2_0", 41L)]
    [DataRow(43U, 96UL, "F8_E4M3", 42L)]
    [DataRow(143U, 128UL, "PTQ1_0", 143L)]
    public void Gguf_ReadsCurrentTensorGeometry(uint type, ulong width, string name, long fileType)
    {
        using var stream = GgufBuilder.Model().Tensor("review.weight", type, width, 2).Stream();
        Assert.IsNotNull(GgufMetadata.Read(stream));
        Assert.AreEqual(name, GgmlTypeInfo.FileTypeName(fileType));
    }

    [TestMethod]
    [DataRow(42U, 96UL)]
    [DataRow(143U, 64UL)]
    public void Gguf_StillRejectsMisalignedQuantizedRows(uint type, ulong width)
    {
        using var stream = GgufBuilder.Model().Tensor("review.weight", type, width, 2).Stream();
        Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
    }

    [TestMethod]
    public void PublishedVariants_ReplaceVersionedSeedsAndPreserveFamilyPreference()
    {
        var seeds = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda, AcceleratorKind.Hip, AcceleratorKind.Vulkan]);
        var available = new[] { Id("cuda-13.9"), Id("cuda-13.10"), Id("cuda-12.4"), Id("rocm-10.0"), Id("vulkan"), Id("cpu") };
        var result = LlamaCppPayloadResolver.RefreshCandidates(seeds, available, publishedOnly: true);
        CollectionAssert.AreEqual(
            new[] { "cuda-13.10", "cuda-13.9", "cuda-12.4", "rocm-10.0", "vulkan", "cpu" },
            result.Select(id => id.Backend).ToArray());
        Assert.AreEqual(result.Count, result.Distinct().Count());
    }

    [TestMethod]
    public void InstalledVariants_PreserveHistoricalSeedsAndExcludeOtherPlatforms()
    {
        var seeds = LlamaCppPayloadResolver.Resolve([AcceleratorKind.Cuda]);
        var result = LlamaCppPayloadResolver.RefreshCandidates(seeds,
            [Id("cuda-13.5"), new("ubuntu", "cuda-13.5", "x64"), new("win", "cuda-13.5", "arm64")]);
        Assert.AreEqual(Id("cuda-13.5"), result[0]);
        Assert.IsTrue(result.Contains(Id("cuda-13.3")));
        Assert.IsTrue(result.All(id => id.Os == "win" && id.Arch == "x64"));
        CollectionAssert.AreEqual(new[] { Id("cpu") },
            LlamaCppPayloadResolver.RefreshCandidates([Id("cpu")], [Id("cuda-13.5"), Id("cpu")]).ToArray());
    }

    [TestMethod]
    public async Task InstalledCurrentVariant_IsDiscoveredOffline()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-v1-" + Guid.NewGuid().ToString("N"));
        var directory = Path.Combine(root, "b12359-win-cuda-13.5-x64");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, LlamaCppPayloadStore.ServerFileName), "fixture, never launched");
        try
        {
            using var http = new HttpClient(new Offline());
            var runtime = new LlamaCppRuntime(new LlamaCppPayloadStore(http, root), new LlamaCppRuntimeOptions { PayloadRootPath = root }, accelerators: () => []);
            var selected = await runtime.SelectBackendAsync(
                LlamaCppPayloadResolver.Resolve([AcceleratorKind.Cuda]), TestContext.CancellationToken);
            Assert.AreEqual(Id("cuda-13.5"), selected.Payload.Id);
            Assert.AreEqual(BackendOrigin.Installed, selected.Origin);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static LlamaCppPayloadId Id(string backend) => new("win", backend, "x64");

    [TestMethod]
    public void LinuxSycl_PreservesFp16PreferenceRegardlessOfAssetOrder()
    {
        var fp16 = new LlamaCppPayloadId("ubuntu", "sycl-fp16", "x64");
        var fp32 = new LlamaCppPayloadId("ubuntu", "sycl-fp32", "x64");
        CollectionAssert.AreEqual(new[] { fp16 },
            LlamaCppPayloadResolver.RefreshCandidates([fp16], [fp32, fp16], publishedOnly: true).ToArray());
    }

    [TestMethod]
    public async Task PinnedInstalledCpu_DoesNotDownloadHistoricalGpuSeeds()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-v1-" + Guid.NewGuid().ToString("N"));
        var directory = Path.Combine(root, "b12359-win-cpu-x64");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, LlamaCppPayloadStore.ServerFileName), "fixture");
        try
        {
            using var http = new HttpClient(new Offline());
            var runtime = new LlamaCppRuntime(new LlamaCppPayloadStore(http, root),
                new LlamaCppRuntimeOptions { PayloadRootPath = root, Build = "b12359" }, accelerators: () => [AcceleratorKind.Hip]);
            var selected = await runtime.SelectBackendAsync(
                LlamaCppPayloadResolver.Resolve([AcceleratorKind.Hip]), TestContext.CancellationToken);
            Assert.AreEqual(Id("cpu"), selected.Payload.Id);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [TestMethod]
    [DataRow("13.5")]
    [DataRow("13.3")]
    [DataRow("12.4")]
    public async Task GpuOnlyRelease_DoesNotAcceptABlindLastCandidate(string cudaVersion)
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-v1-" + Guid.NewGuid().ToString("N"));
        using var http = new HttpClient(new GpuOnlyRelease(cudaVersion));
        var runtime = new LlamaCppRuntime(new LlamaCppPayloadStore(http, root),
            new LlamaCppRuntimeOptions { PayloadRootPath = root }, accelerators: () => [AcceleratorKind.Cuda]);
        try
        {
            await Assert.ThrowsAsync<InvalidOperationException>(async () => await runtime.SelectBackendAsync(
                LlamaCppPayloadResolver.Resolve([AcceleratorKind.Cuda]), TestContext.CancellationToken));
        }
        finally { if (Directory.Exists(root)) Directory.Delete(root, recursive: true); }
    }

    private sealed class GpuOnlyRelease(string cudaVersion) : HttpMessageHandler
    {
        private static readonly byte[] Archive = CreateArchive();
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (request.RequestUri!.AbsolutePath.EndsWith(".zip", StringComparison.Ordinal))
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(Archive) });
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(new
                {
                    tag_name = "b12359",
                    assets = new[] { new { name = $"llama-b12359-bin-win-cuda-{cudaVersion}-x64.zip", browser_download_url = "https://assets.example/gpu.zip", size = Archive.Length, digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(Archive)) } },
                }), Encoding.UTF8, "application/json"),
            });
        }

        private static byte[] CreateArchive()
        {
            using var output = new MemoryStream();
            using (var zip = new ZipArchive(output, ZipArchiveMode.Create, leaveOpen: true))
            using (var writer = new StreamWriter(zip.CreateEntry(LlamaCppPayloadStore.ServerFileName).Open()))
                writer.Write("invalid executable fixture");
            return output.ToArray();
        }
    }

    private sealed class Offline : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            throw new AssertFailedException("Installed selection reached the network: " + request.RequestUri);
    }

    public TestContext TestContext { get; set; } = null!;
}
