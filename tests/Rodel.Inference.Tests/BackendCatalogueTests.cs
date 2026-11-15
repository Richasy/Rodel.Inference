// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Which variants a release offers this machine, and how they are presented.
/// </summary>
/// <remarks>
/// A pure function over asset names, so every case here is reachable on a machine with none of the
/// hardware involved. The asset list is real: it is what <c>ggml-org/llama.cpp</c> published at
/// b10182, read from the release API.
/// </remarks>
[TestClass]
public sealed class BackendCatalogueTests
{
    private static readonly string[] B10182 =
    [
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-13.3-x64.zip",
        "llama-b10182-bin-win-cpu-arm64.zip",
        "llama-b10182-bin-win-cpu-x64.zip",
        "llama-b10182-bin-win-cuda-12.4-x64.zip",
        "llama-b10182-bin-win-cuda-13.3-x64.zip",
        "llama-b10182-bin-win-hip-radeon-x64.zip",
        "llama-b10182-bin-win-opencl-adreno-arm64.zip",
        "llama-b10182-bin-win-openvino-2026.2.1-x64.zip",
        "llama-b10182-bin-win-sycl-x64.zip",
        "llama-b10182-bin-win-vulkan-x64.zip",
        "llama-b10182-bin-ubuntu-x64.tar.gz",
        "llama-b10182-bin-macos-arm64.tar.gz",
    ];

    private static IReadOnlyList<BackendOffer> Offers(
        IReadOnlyList<LlamaCppPayloadId>? candidates = null,
        IReadOnlyDictionary<LlamaCppPayloadId, string>? installed = null) =>
        BackendCatalogue.Offers(
            B10182,
            candidates ?? [],
            _ => 1024,
            _ => "sha256:" + new string('a', 64),
            installed ?? new Dictionary<LlamaCppPayloadId, string>(),
            "win",
            "x64");

    [TestMethod]
    public void Offers_KeepsOnlyThisPlatformsArchives()
    {
        // Another platform's archive is not an option this machine has, and listing it would invite
        // somebody to pin a variant that can never be installed here.
        CollectionAssert.AreEquivalent(
            new[] { "cuda-13.3", "cuda-12.4", "hip-radeon", "openvino-2026.2.1", "sycl", "vulkan", "cpu" },
            Offers().Select(offer => offer.Variant).ToArray());
    }

    [TestMethod]
    public void Offers_RejectsTheCudaRuntimeRedistributable()
    {
        // `cudart-llama-bin-win-cuda-13.3-x64.zip` redistributes the CUDA runtime, not a server.
        // Read as a payload it would offer a 372 MB download that cannot run a model.
        Assert.IsFalse(Offers().Any(offer => offer.AssetName.StartsWith("cudart", StringComparison.Ordinal)));
    }

    [TestMethod]
    public void Offers_PutsThisMachinesCandidatesFirstInCandidateOrder()
    {
        var candidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda, AcceleratorKind.Vulkan],
            System.Runtime.InteropServices.OSPlatform.Windows);

        var offers = Offers(candidates);

        CollectionAssert.AreEqual(
            new[] { "cuda-13.3", "cuda-12.4", "vulkan", "cpu" },
            offers.Take(4).Select(offer => offer.Variant).ToArray());

        // What the probe found is marked, and what it did not is still offered — the probe is a
        // file-presence test and this repository has measured it being wrong.
        Assert.IsTrue(offers.Take(4).All(offer => offer.Detected));
        Assert.IsTrue(offers.Skip(4).All(offer => !offer.Detected));
    }

    [TestMethod]
    public void Offers_OrdersWhatWasNotDetectedByAscendingSize()
    {
        // The remaining choice is usually "I need something the probe did not detect", so the
        // cheapest download that could serve is the one to see first.
        var sizes = new Dictionary<string, long>
        {
            ["llama-b10182-bin-win-hip-radeon-x64.zip"] = 308,
            ["llama-b10182-bin-win-sycl-x64.zip"] = 114,
            ["llama-b10182-bin-win-openvino-2026.2.1-x64.zip"] = 76,
        };

        var offers = BackendCatalogue.Offers(
            B10182,
            [],
            name => sizes.TryGetValue(name, out var size) ? size : 1000,
            _ => null,
            new Dictionary<LlamaCppPayloadId, string>(),
            "win",
            "x64");

        var ranked = offers.Select(offer => offer.Variant).Take(3).ToArray();
        CollectionAssert.AreEqual(new[] { "openvino-2026.2.1", "sycl", "hip-radeon" }, ranked);
    }

    [TestMethod]
    public void Offers_ReportsWhatIsAlreadyInstalled()
    {
        var vulkan = new LlamaCppPayloadId("win", "vulkan", "x64");
        var offers = Offers(installed: new Dictionary<LlamaCppPayloadId, string>
        {
            [vulkan] = @"C:\payloads\b10182-win-vulkan-x64",
        });

        var installed = offers.Single(offer => offer.Variant == "vulkan");
        Assert.IsTrue(installed.IsInstalled);
        Assert.AreEqual(@"C:\payloads\b10182-win-vulkan-x64", installed.InstalledDirectory);
        Assert.IsTrue(offers.Where(offer => offer.Variant != "vulkan").All(offer => !offer.IsInstalled));
    }

    [TestMethod]
    public void Offers_ReportsWhetherADigestWasPublished()
    {
        // ADR 0012's whole basis. A payload with nothing to verify against is refused at install,
        // so saying so at the point of choosing is cheaper than finding out afterwards.
        var none = BackendCatalogue.Offers(
            B10182, [], _ => 1, _ => null, new Dictionary<LlamaCppPayloadId, string>(), "win", "x64");

        Assert.IsTrue(Offers().All(offer => offer.HasDigest));
        Assert.IsTrue(none.All(offer => !offer.HasDigest));
    }

    [TestMethod]
    public void TryParseAssetName_ReadsTheTokensBackWhateverTheyContain()
    {
        // The backend segment is the part that carries hyphens and dots, so it cannot be found by
        // counting separators from the left.
        var cases = new (string Asset, string Build, string Id)[]
        {
            ("llama-b10182-bin-win-cuda-13.3-x64.zip", "b10182", "win-cuda-13.3-x64"),
            ("llama-b10182-bin-win-hip-radeon-x64.zip", "b10182", "win-hip-radeon-x64"),
            ("llama-b10182-bin-win-openvino-2026.2.1-x64.zip", "b10182", "win-openvino-2026.2.1-x64"),
            ("llama-b10182-bin-win-opencl-adreno-arm64.zip", "b10182", "win-opencl-adreno-arm64"),
            ("llama-b10182-bin-win-cpu-x64.zip", "b10182", "win-cpu-x64"),
            ("llama-b10182-bin-ubuntu-x64.tar.gz", "b10182", "ubuntu-x64"),
            ("llama-b10182-bin-macos-arm64.tar.gz", "b10182", "macos-arm64"),
        };

        foreach (var (asset, expectedBuild, expectedId) in cases)
        {
            Assert.IsTrue(LlamaCppPayloadId.TryParseAssetName(asset, out var build, out var id), asset);
            Assert.AreEqual(expectedBuild, build, asset);
            Assert.AreEqual(expectedId, id.ToString(), asset);
        }
    }

    [TestMethod]
    public void TryParseAssetName_RoundTripsWithToAssetName()
    {
        // The two halves are one fact, and computing it twice is how they come to disagree.
        foreach (var asset in B10182.Where(name => name.StartsWith("llama-", StringComparison.Ordinal)))
        {
            Assert.IsTrue(LlamaCppPayloadId.TryParseAssetName(asset, out var build, out var id), asset);
            Assert.AreEqual(asset, id.ToAssetName(build));
        }
    }

    [TestMethod]
    public void TryParseAssetName_RefusesWhatIsNotAPayload()
    {
        foreach (var name in new[]
        {
            "cudart-llama-bin-win-cuda-13.3-x64.zip",
            "llama-b10182.zip",
            "SHA256SUMS",
            string.Empty,
        })
        {
            Assert.IsFalse(LlamaCppPayloadId.TryParseAssetName(name, out _, out _), name);
        }
    }

    [TestMethod]
    public void Rows_DoesNotMarkTheCpuArchiveAsDetected()
    {
        // The CPU archive is always a candidate — it is the terminal fallback — so a tick beside it
        // would be a tick no probe put there, and a reader scanning the column could no longer tell
        // which ticks are hardware findings.
        var candidates = LlamaCppPayloadResolver.Resolve(
            [AcceleratorKind.Cuda],
            System.Runtime.InteropServices.OSPlatform.Windows);

        var rows = BackendPicker.Rows(Offers(candidates), ConsoleGlyphs.Ascii);
        var cells = rows.Skip(1).Select(row => (row.Cells[0].Text, row.Cells[2].Text)).ToList();

        var cpu = cells.Single(cell => cell.Item1 == "cpu");
        StringAssert.Contains(cpu.Item2, "always works");
        Assert.IsFalse(cpu.Item2.Contains("detected", StringComparison.Ordinal));

        var cuda = cells.Single(cell => cell.Item1 == "cuda-13.3");
        StringAssert.Contains(cuda.Item2, "detected");
    }

    [TestMethod]
    public void Label_NamesTheVariantAndItsSizeAndState()
    {
        var offer = new BackendOffer(
            new LlamaCppPayloadId("win", "cuda-13.3", "x64"),
            "cuda-13.3",
            "llama-b10182-bin-win-cuda-13.3-x64.zip",
            144_179_200,
            HasDigest: true,
            Detected: true,
            InstalledDirectory: null);

        var label = BackendPicker.Label(offer);

        StringAssert.Contains(label, "cuda-13.3");
        StringAssert.Contains(label, "detected");
        Assert.IsFalse(label.Contains("installed", StringComparison.Ordinal));

        var installed = BackendPicker.Label(offer with { InstalledDirectory = @"C:\payloads\x" });
        StringAssert.Contains(installed, "installed");
    }

    [TestMethod]
    public void IsVariantToken_AcceptsUpstreamsSpellingsAndRefusesAPath()
    {
        // Shape only, never a list of known tokens: upstream's carry versions that move, so a
        // compiled-in set would start refusing archives that exist.
        foreach (var token in new[] { "cuda-12.4", "vulkan", "cpu", "hip-radeon", "openvino-2026.2.1" })
        {
            Assert.IsTrue(BackendCommand.IsVariantToken(token), token);
        }

        foreach (var token in new[] { string.Empty, "  ", @"..\..\windows", "cuda/13.3", "a b" })
        {
            Assert.IsFalse(BackendCommand.IsVariantToken(token), token);
        }
    }
}
