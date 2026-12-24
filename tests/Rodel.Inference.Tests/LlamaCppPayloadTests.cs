// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Tests;

/// <summary>
/// Asset names are pinned to release b10107, observed on 2026-07-25. Upstream naming is not uniform
/// across platforms, so these are the cases that actually catch a wrong composition.
/// </summary>
[TestClass]
public sealed class LlamaCppPayloadIdTests
{
    [TestMethod]
    [DataRow("win", "cuda-13.3", "x64", "llama-b10107-bin-win-cuda-13.3-x64.zip")]
    [DataRow("win", "cuda-12.4", "x64", "llama-b10107-bin-win-cuda-12.4-x64.zip")]
    [DataRow("win", "vulkan", "x64", "llama-b10107-bin-win-vulkan-x64.zip")]
    [DataRow("win", "hip-radeon", "x64", "llama-b10107-bin-win-hip-radeon-x64.zip")]
    [DataRow("win", "sycl", "x64", "llama-b10107-bin-win-sycl-x64.zip")]
    [DataRow("win", "cpu", "x64", "llama-b10107-bin-win-cpu-x64.zip")]
    [DataRow("win", "cpu", "arm64", "llama-b10107-bin-win-cpu-arm64.zip")]
    [DataRow("ubuntu", "cuda-13.5", "x64", "llama-b10107-bin-ubuntu-cuda-13.5-x64.tar.gz")]
    [DataRow("ubuntu", "vulkan", "x64", "llama-b10107-bin-ubuntu-vulkan-x64.tar.gz")]
    [DataRow("ubuntu", "rocm-7.2", "x64", "llama-b10107-bin-ubuntu-rocm-7.2-x64.tar.gz")]
    [DataRow("ubuntu", "sycl-fp16", "x64", "llama-b10107-bin-ubuntu-sycl-fp16-x64.tar.gz")]
    public void ToAssetName_MatchesUpstreamNaming(string os, string backend, string arch, string expected)
    {
        Assert.AreEqual(expected, new LlamaCppPayloadId(os, backend, arch).ToAssetName("b10107"));
    }

    [TestMethod]
    public void ToAssetName_OmitsAnEmptyBackendSegment()
    {
        // Linux publishes the CPU build as plain "ubuntu-x64" and macOS carries no backend token at
        // all. Emitting "ubuntu-cpu-x64" would request an asset that does not exist.
        Assert.AreEqual(
            "llama-b10107-bin-ubuntu-x64.tar.gz",
            new LlamaCppPayloadId("ubuntu", string.Empty, "x64").ToAssetName("b10107"));
        Assert.AreEqual(
            "llama-b10107-bin-macos-arm64.tar.gz",
            new LlamaCppPayloadId("macos", string.Empty, "arm64").ToAssetName("b10107"));
    }

    [TestMethod]
    public void Cpu_LabelsTheBuildOnlyWhereUpstreamDoes()
    {
        Assert.AreEqual("llama-b10107-bin-win-cpu-x64.zip", LlamaCppPayloadId.Cpu("win", "x64").ToAssetName("b10107"));
        Assert.AreEqual(
            "llama-b10107-bin-ubuntu-x64.tar.gz",
            LlamaCppPayloadId.Cpu("ubuntu", "x64").ToAssetName("b10107"));
    }

    [TestMethod]
    public void IsAccelerated_DistinguishesGpuBuilds()
    {
        Assert.IsTrue(new LlamaCppPayloadId("win", "vulkan", "x64").IsAccelerated);
        Assert.IsFalse(LlamaCppPayloadId.Cpu("win", "x64").IsAccelerated);
        Assert.IsFalse(LlamaCppPayloadId.Cpu("ubuntu", "x64").IsAccelerated);
    }
}

[TestClass]
public sealed class LlamaCppPayloadResolverTests
{
    private static IReadOnlyList<string> Names(IReadOnlyList<LlamaCppPayloadId> ids) =>
        ids.Select(i => i.ToString()).ToList();

    [TestMethod]
    public void PrefersTheVendorBackendThenVulkanThenCpu()
    {
        var candidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda, AcceleratorKind.Vulkan],
            OSPlatform.Windows);

        CollectionAssert.AreEqual(
            new[] { "win-cuda-13.3-x64", "win-cuda-12.4-x64", "win-vulkan-x64", "win-cpu-x64" },
            Names(candidates).ToArray());
    }

    [TestMethod]
    public void AlwaysEndsWithCpu()
    {
        // A driver too old for the accelerated build must degrade to slow inference, not to none.
        foreach (var accelerators in new[]
        {
            Array.Empty<AcceleratorKind>(),
            [AcceleratorKind.Vulkan],
            new[] { AcceleratorKind.Cuda, AcceleratorKind.Hip, AcceleratorKind.Sycl, AcceleratorKind.Vulkan },
        })
        {
            var candidates = LlamaCppPayloadResolver.Resolve(accelerators, OSPlatform.Windows);
            Assert.AreEqual("win-cpu-x64", candidates[^1].ToString());
        }
    }

    [TestMethod]
    public void OffersBothCudaArchivesNewestFirst()
    {
        // The 13.3 archive is roughly 100 MB smaller because it drops older architectures, so it is
        // tried first. The older one follows rather than being unreachable: a driver below R580
        // makes 13.3 enumerate no devices at all, and without this entry such a machine falls past
        // every CUDA build to Vulkan or the CPU. Reading the driver version to choose between them
        // is what ADR 0016 D4 rejected, and it would answer wrongly for a Pascal card on a current
        // driver (ggml-org/llama.cpp#25909) — the build is right for the driver and has no kernels
        // for the GPU.
        var candidates = LlamaCppPayloadResolver.Resolve([AcceleratorKind.Cuda], OSPlatform.Windows);

        CollectionAssert.AreEqual(
            new[] { "win-cuda-13.3-x64", "win-cuda-12.4-x64", "win-cpu-x64" },
            Names(candidates).ToArray());
    }

    [TestMethod]
    public void ResolveVariant_AnswersWithExactlyTheStatedOne()
    {
        // One entry, never a list ending in CPU: a stated variant is used verbatim or the load
        // fails saying so, which is ADR 0025's rule for a stated build. Silently substituting is
        // ollama's OLLAMA_LLM_LIBRARY, whose unmatched value produces a CPU run behind a debug log.
        CollectionAssert.AreEqual(
            new[] { "win-cuda-12.4-x64" },
            Names(LlamaCppPayloadResolver.ResolveVariant("cuda-12.4", OSPlatform.Windows)).ToArray());

        CollectionAssert.AreEqual(
            new[] { "win-vulkan-x64" },
            Names(LlamaCppPayloadResolver.ResolveVariant("vulkan", OSPlatform.Windows)).ToArray());
    }

    [TestMethod]
    public void ResolveVariant_SpellsCpuTheWayEachPlatformDoes()
    {
        // Windows names the CPU build explicitly and Linux does not, so the token cannot simply be
        // pasted into the identifier.
        Assert.AreEqual(
            "win-cpu-x64",
            LlamaCppPayloadResolver.ResolveVariant("cpu", OSPlatform.Windows)[0].ToString());

        Assert.AreEqual(
            "ubuntu-x64",
            LlamaCppPayloadResolver.ResolveVariant("cpu", OSPlatform.Linux)[0].ToString());
    }

    [TestMethod]
    public void ResolveVariant_AcceptsATokenThisBuildHasNeverHeardOf()
    {
        // Upstream's tokens carry versions that move — at b10182 the OpenVINO asset is
        // `openvino-2026.2.1` — so a compiled-in list of valid variants would go stale and start
        // refusing assets that exist. What is published is answered by `rin backend ls --available`.
        Assert.AreEqual(
            "win-openvino-2026.2.1-x64",
            LlamaCppPayloadResolver.ResolveVariant("openvino-2026.2.1", OSPlatform.Windows)[0].ToString());
    }

    [TestMethod]
    public void OffersLinuxCudaArchivesNewestFirst()
    {
        var candidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda, AcceleratorKind.Vulkan],
            OSPlatform.Linux);

        CollectionAssert.AreEqual(
            new[] { "ubuntu-cuda-13.5-x64", "ubuntu-cuda-12.8-x64", "ubuntu-vulkan-x64", "ubuntu-x64" },
            Names(candidates).ToArray());

        // ARM64 Linux publishes no CUDA archive, so it falls through to Vulkan and CPU.
        var armCandidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda, AcceleratorKind.Vulkan],
            OSPlatform.Linux,
            Architecture.Arm64);

        CollectionAssert.AreEqual(
            new[] { "ubuntu-vulkan-arm64", "ubuntu-arm64" },
            Names(armCandidates).ToArray());
    }

    [TestMethod]
    public void UsesPlatformSpecificVendorTokens()
    {
        var windows = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Hip, AcceleratorKind.Sycl], OSPlatform.Windows);
        var linux = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Hip, AcceleratorKind.Sycl], OSPlatform.Linux);

        CollectionAssert.AreEqual(
            new[] { "win-hip-radeon-x64", "win-sycl-x64", "win-cpu-x64" },
            Names(windows).ToArray());
        CollectionAssert.AreEqual(
            new[] { "ubuntu-rocm-7.2-x64", "ubuntu-sycl-fp16-x64", "ubuntu-x64" },
            Names(linux).ToArray());
    }

    [TestMethod]
    public void ReturnsASingleUniversalBuildOnMacOs()
    {
        var candidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Metal],
            OSPlatform.OSX,
            Architecture.Arm64);

        CollectionAssert.AreEqual(new[] { "macos-arm64" }, Names(candidates).ToArray());
    }

    [TestMethod]
    public void SupportsWindowsOnArm()
    {
        var candidates = LlamaCppPayloadResolver.Resolve(
            [], OSPlatform.Windows, Architecture.Arm64);

        CollectionAssert.AreEqual(new[] { "win-cpu-arm64" }, Names(candidates).ToArray());
    }

    [TestMethod]
    public void RejectsAnArchitectureUpstreamDoesNotPublish()
    {
        Assert.Throws<PlatformNotSupportedException>(() =>
            LlamaCppPayloadResolver.Resolve([], OSPlatform.Windows, Architecture.X86));
    }
}

[TestClass]
public sealed class LlamaCppPayloadStoreTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize() =>
        _root = Path.Combine(Path.GetTempPath(), "rodel-inference-payload-tests", Guid.NewGuid().ToString("N"));

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [TestMethod]
    public void Find_ReturnsNullWhenNothingIsInstalled()
    {
        var store = new LlamaCppPayloadStore(new HttpClient(), _root);

        Assert.IsNull(store.Find(LlamaCppPayloadId.Cpu("win", "x64"), "b10107"));
    }

    [TestMethod]
    public void FindServerExecutable_SearchesNestedLayouts()
    {
        // Archives place binaries at the root on some platforms and under build/bin on others.
        var nested = Path.Combine(_root, "b10107-win-cpu-x64", "build", "bin");
        Directory.CreateDirectory(nested);
        File.WriteAllText(Path.Combine(nested, LlamaCppPayloadStore.ServerFileName), "stub");

        var found = LlamaCppPayloadStore.FindServerExecutable(Path.Combine(_root, "b10107-win-cpu-x64"));

        Assert.IsNotNull(found);
        StringAssert.Contains(found, LlamaCppPayloadStore.ServerFileName);
    }

    [TestMethod]
    public void FindBest_TakesTheFirstInstalledCandidate()
    {
        var store = new LlamaCppPayloadStore(new HttpClient(), _root);
        var cpu = LlamaCppPayloadId.Cpu("win", "x64");
        var vulkan = new LlamaCppPayloadId("win", "vulkan", "x64");

        // Only the CPU payload is installed, so a machine that prefers Vulkan still gets a runnable
        // backend instead of nothing.
        var directory = store.GetInstallDirectory(cpu, "b10107");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, LlamaCppPayloadStore.ServerFileName), "stub");

        var best = store.FindBest([vulkan, cpu], "b10107");

        Assert.IsNotNull(best);
        Assert.AreEqual(cpu, best.Id);
    }

    [TestMethod]
    public void GetInstallDirectory_SeparatesBuildsAndVariants()
    {
        var store = new LlamaCppPayloadStore(new HttpClient(), _root);

        // Several payloads must coexist so falling back from an accelerated build to CPU, or
        // rolling forward to a newer build, does not require re-downloading the other.
        var a = store.GetInstallDirectory(LlamaCppPayloadId.Cpu("win", "x64"), "b10107");
        var b = store.GetInstallDirectory(new LlamaCppPayloadId("win", "vulkan", "x64"), "b10107");
        var c = store.GetInstallDirectory(LlamaCppPayloadId.Cpu("win", "x64"), "b10200");

        Assert.AreNotEqual(a, b);
        Assert.AreNotEqual(a, c);
        StringAssert.EndsWith(a, "b10107-win-cpu-x64");
    }

    [TestMethod]
    public async Task InstallAsync_FlattensNestedLinuxCudaCompanionLibrariesBesideServer()
    {
        var serverTar = CreateTarGz(
            ($"llama-b13642/{LlamaCppPayloadStore.ServerFileName}", "elf-server"),
            ("llama-b13642/libllama.so", "elf-llama"));
        var cudartTar = CreateTarGz(
            ("cudart-llama-b13642-bin-ubuntu-cuda-13.5-x64/libcudart.so.13", "elf-cudart"),
            ("cudart-llama-b13642-bin-ubuntu-cuda-13.5-x64/libcublas.so.13", "elf-cublas"));

        using var http = new HttpClient(new LinuxCudaReleaseHandler(serverTar, cudartTar));
        var store = new LlamaCppPayloadStore(http, _root);

        var installed = await store.InstallAsync(
            new LlamaCppPayloadId("ubuntu", "cuda-13.5", "x64"),
            "b13642");

        var serverDirectory = Path.GetDirectoryName(installed.ServerPath)!;
        Assert.IsTrue(File.Exists(Path.Combine(serverDirectory, "libcudart.so.13")));
        Assert.IsTrue(File.Exists(Path.Combine(serverDirectory, "libcublas.so.13")));
        Assert.IsFalse(Directory.Exists(Path.Combine(serverDirectory, "cudart-llama-b13642-bin-ubuntu-cuda-13.5-x64")));
        Assert.IsFalse(Directory.Exists(Path.Combine(installed.Directory, ".cudart-stage")));
    }

    private static byte[] CreateTarGz(params (string Name, string Content)[] entries)
    {
        using var output = new MemoryStream();
        using (var gzip = new System.IO.Compression.GZipStream(output, System.IO.Compression.CompressionLevel.Fastest, leaveOpen: true))
        using (var tar = new System.Formats.Tar.TarWriter(gzip, leaveOpen: true))
        {
            foreach (var (name, content) in entries)
            {
                var bytes = System.Text.Encoding.UTF8.GetBytes(content);
                using var stream = new MemoryStream(bytes);
                var entry = new System.Formats.Tar.PaxTarEntry(System.Formats.Tar.TarEntryType.RegularFile, name)
                {
                    DataStream = stream,
                };
                tar.WriteEntry(entry);
            }
        }

        return output.ToArray();
    }

    private sealed class LinuxCudaReleaseHandler(byte[] serverTar, byte[] cudartTar) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("cudart.tar.gz", StringComparison.Ordinal))
            {
                return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(cudartTar),
                });
            }

            if (path.EndsWith("server.tar.gz", StringComparison.Ordinal))
            {
                return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(serverTar),
                });
            }

            var json = System.Text.Json.JsonSerializer.Serialize(new
            {
                tag_name = "b13642",
                assets = new[]
                {
                    new
                    {
                        name = "llama-b13642-bin-ubuntu-cuda-13.5-x64.tar.gz",
                        browser_download_url = "https://assets.example/server.tar.gz",
                        size = serverTar.Length,
                        digest = "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(serverTar)),
                    },
                    new
                    {
                        name = "cudart-llama-b13642-bin-ubuntu-cuda-13.5-x64.tar.gz",
                        browser_download_url = "https://assets.example/cudart.tar.gz",
                        size = cudartTar.Length,
                        digest = "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(cudartTar)),
                    },
                },
            });

            return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent(json, System.Text.Encoding.UTF8, "application/json"),
            });
        }
    }
}
