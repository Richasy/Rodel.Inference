// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.Onnx;
using System.IO.Compression;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Naming the ONNX Runtime release asset a machine needs, and carrying a capture as a document.
/// </summary>
/// <remarks>
/// The asset names are pinned against what <c>microsoft/onnxruntime</c> actually publishes, read
/// from the release API for v1.28.0. Composing a name that does not exist fails at download time
/// with a message about a missing asset, which reads as an upstream change rather than as a
/// spelling mistake here.
/// </remarks>
[TestClass]
public sealed class OnnxPayloadTests
{
    [TestMethod]
    public void ToAssetName_MatchesWhatUpstreamPublishes()
    {
        // Verified against the v1.28.0 release listing.
        Assert.AreEqual(
            "onnxruntime-win-x64-1.28.0.zip",
            OnnxPayloadId.Plain("x64").ToAssetName("1.28.0"));

        Assert.AreEqual(
            "onnxruntime-win-arm64-1.28.0.zip",
            OnnxPayloadId.Plain("arm64").ToAssetName("1.28.0"));

        // Upstream puts the flavour before the version, not after it.
        Assert.AreEqual(
            "onnxruntime-win-x64-gpu_cuda13-1.28.0.zip",
            new OnnxPayloadId("x64", "gpu_cuda13").ToAssetName("1.28.0"));
    }

    [TestMethod]
    public void Resolve_ChoosesForTheProcessArchitectureRatherThanTheMachines()
    {
        // An x64 process on an ARM64 Copilot+ PC runs under emulation and cannot load an arm64
        // native library. Resolving from the machine would hand it a payload it is structurally
        // unable to use, and the failure would surface as a DLL load error naming nothing useful.
        Assert.AreEqual("win-arm64", OnnxPayloadResolver.Resolve(Architecture.Arm64)[0].ToString());
        Assert.AreEqual("win-x64", OnnxPayloadResolver.Resolve(Architecture.X64)[0].ToString());
    }

    [TestMethod]
    public void Resolve_EndsWithAPayloadEverySupportedMachineCanRun()
    {
        var candidates = OnnxPayloadResolver.Resolve(Architecture.X64);

        Assert.IsTrue(candidates.Count > 0);
        Assert.IsFalse(candidates[^1].IsAccelerated, "the last candidate must be the plain build.");
    }

    [TestMethod]
    public void Resolve_RefusesAnArchitectureUpstreamDoesNotPublishFor()
    {
        // Better than composing a plausible name for an asset that does not exist and failing at
        // download time, which reads as an upstream change rather than an unsupported machine.
        Assert.ThrowsExactly<PlatformNotSupportedException>(
            () => OnnxPayloadResolver.Resolve(Architecture.X86));
    }

    [TestMethod]
    public void Parse_RoundTripsWhatToStringRendered()
    {
        // A worker child is told which payload it was given as text. The obvious reconstruction -
        // treating the whole string as the architecture - renders "win-win-x64", which is wrong in
        // exactly the place a person reads it and nowhere the code would notice. Found by running
        // the command rather than by a test, which is why there is now a test.
        foreach (var id in new[]
        {
            OnnxPayloadId.Plain("x64"),
            OnnxPayloadId.Plain("arm64"),
            new OnnxPayloadId("x64", "gpu_cuda13"),
        })
        {
            Assert.AreEqual(id, OnnxPayloadId.Parse(id.ToString()));
            Assert.AreEqual(id.ToString(), OnnxPayloadId.Parse(id.ToString()).ToString());
        }
    }

    [TestMethod]
    public void Document_UsesOneSpellingThroughout()
    {
        var json = OnnxProbeDocument.Write(new OnnxProbe
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows", "Arm64", "Arm64", 1),
            Devices =
            [
                new OnnxEpDevice(
                    "CPUExecutionProvider",
                    "Microsoft",
                    OnnxDeviceType.Cpu,
                    "Intel",
                    0x8086,
                    7,
                    "some cpu",
                    new Dictionary<string, string>(),
                    new Dictionary<string, string>()),
            ],
        });

        // A capture whose top level is snake_case while its nested records are PascalCase reads as
        // a bug in the thing that produced it, and this document is meant to be read by a person.
        StringAssert.Contains(json, "\"execution_provider\":", StringComparison.Ordinal);
        StringAssert.Contains(json, "\"device_type\":", StringComparison.Ordinal);
        StringAssert.Contains(json, "\"process_architecture\":", StringComparison.Ordinal);
        Assert.IsFalse(json.Contains("\"ExecutionProvider\"", StringComparison.Ordinal), json);
    }

    [TestMethod]
    public void Document_RoundTripsACapture()
    {
        var probe = new OnnxProbe
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows 11", "Arm64", "Arm64", 12),
            NeuralProcessors =
            [
                new NpuDevice(
                    "Snapdragon(R) X Elite - NPU",
                    NpuVendor.Qualcomm,
                    0x5143,
                    "Qualcomm Technologies Inc.",
                    "30.0.145.1000",
                    "5-2-2026",
                    @"acpi\ven_5143&dev_0001"),
            ],
            AvailableProviders = ["QNNExecutionProvider", "CPUExecutionProvider"],
            Devices =
            [
                new OnnxEpDevice(
                    "QNNExecutionProvider",
                    "Qualcomm",
                    OnnxDeviceType.Npu,
                    "Qualcomm",
                    0x5143,
                    1,
                    "Snapdragon(R) X Elite - NPU",
                    new Dictionary<string, string> { ["Description"] = "Snapdragon(R) X Elite - NPU" },
                    new Dictionary<string, string> { ["version"] = "1.28.0" }),
            ],
            Problems = ["nothing"],
        };

        var round = OnnxProbeDocument.Read(OnnxProbeDocument.Write(probe));

        Assert.AreEqual(1, round.NeuralProcessors.Count);
        Assert.AreEqual(NpuVendor.Qualcomm, round.NeuralProcessors[0].Vendor);
        Assert.AreEqual("30.0.145.1000", round.NeuralProcessors[0].DriverVersion);
        Assert.AreEqual(1, round.Devices.Count);
        Assert.AreEqual(OnnxDeviceType.Npu, round.Devices[0].DeviceType);
        Assert.AreEqual("1.28.0", round.Devices[0].ProviderMetadata["version"]);

        // A capture is chosen from by a pure function, so the round trip has to preserve the answer
        // and not merely the fields.
        Assert.AreEqual(EpSelector.Select(probe).Outcome, EpSelector.Select(round).Outcome);
    }

    [TestMethod]
    public void Document_WritesEnumsByNameSoACaptureCanBeReadByAPerson()
    {
        var json = OnnxProbeDocument.Write(new OnnxProbe
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows", "Arm64", "Arm64", 1),
            NeuralProcessors = [new NpuDevice("x", NpuVendor.Qualcomm, 0x5143, null, null, null, null)],
        });

        // The document is the deliverable of a visit to hardware the developer does not have. A
        // number where a name should be makes it unreadable at exactly the moment it matters.
        StringAssert.Contains(json, "\"Qualcomm\"", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Document_LeavesNonAsciiAlone()
    {
        var json = OnnxProbeDocument.Write(new OnnxProbe
        {
            CapturedAt = DateTimeOffset.UnixEpoch,
            Machine = new OnnxProbeMachine("Windows", "Arm64", "Arm64", 1),
            NeuralProcessors = [new NpuDevice("神经处理器", NpuVendor.Unknown, 0, null, null, null, null)],
        });

        // The default encoder escapes every non-ASCII character to \uXXXX, which turns a capture a
        // person is meant to eyeball and paste into an unreadable one.
        StringAssert.Contains(json, "神经处理器", StringComparison.Ordinal);
    }

    [TestMethod]
    public async Task OnnxPayloadStore_DoesNotPublishIncompleteArchiveMissingRuntimeDll()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnx-store-bad-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var archive = BuildZip(("onnxruntime-win-x64-1.28.0/lib/README.txt", "no dll here"));
            var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
            const string assetName = "onnxruntime-win-x64-1.28.0.zip";
            const string assetUrl = "https://example.test/" + assetName;
            var release = $$"""
                {
                  "tag_name":"v1.28.0",
                  "assets":[{
                    "name":"{{assetName}}",
                    "browser_download_url":"{{assetUrl}}",
                    "size":{{archive.Length}},
                    "digest":"{{digest}}"
                  }]
                }
                """;

            using var http = new HttpClient(new StaticPayloadHandler(release, assetUrl, archive));
            http.DefaultRequestHeaders.UserAgent.ParseAdd("rin-test");
            var store = new OnnxPayloadStore(http, root);
            var id = OnnxPayloadId.Plain("x64");

            await Assert.ThrowsExactlyAsync<InvalidOperationException>(
                async () => await store.InstallAsync(id, "1.28.0").ConfigureAwait(false)).ConfigureAwait(false);

            // Must NOT have published the incomplete payload directory or left staging dirs behind.
            Assert.IsFalse(Directory.Exists(store.GetInstallDirectory(id, "1.28.0")));
            Assert.AreEqual(0, Directory.GetDirectories(root, "*.stage-*").Length);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task OnnxPayloadStore_WritesProvenanceBeforePublishingValidPayload()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnx-store-ok-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var archive = BuildZip(("onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll", "dll-bytes"));
            var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(archive));
            const string assetName = "onnxruntime-win-x64-1.28.0.zip";
            const string assetUrl = "https://example.test/" + assetName;
            var release = $$"""
                {
                  "tag_name":"v1.28.0",
                  "assets":[{
                    "name":"{{assetName}}",
                    "browser_download_url":"{{assetUrl}}",
                    "size":{{archive.Length}},
                    "digest":"{{digest}}"
                  }]
                }
                """;

            using var http = new HttpClient(new StaticPayloadHandler(release, assetUrl, archive));
            http.DefaultRequestHeaders.UserAgent.ParseAdd("rin-test");
            var store = new OnnxPayloadStore(http, root);
            var id = OnnxPayloadId.Plain("x64");

            var payload = await store.InstallAsync(id, "1.28.0").ConfigureAwait(false);

            Assert.IsTrue(File.Exists(Path.Combine(payload.NativeDirectory, OnnxPayloadStore.RuntimeLibraryName)));
            var record = PayloadRecord.Read(payload.Directory);
            Assert.IsNotNull(record);
            Assert.AreEqual(digest, record.Assets.Single().Digest);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static byte[] BuildZip(params (string Name, string Content)[] entries)
    {
        using var stream = new MemoryStream();
        using (var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach (var (name, content) in entries)
            {
                var entry = archive.CreateEntry(name);
                using var writer = new StreamWriter(entry.Open(), Encoding.UTF8);
                writer.Write(content);
            }
        }

        return stream.ToArray();
    }

    private sealed class StaticPayloadHandler(string releaseJson, string assetUrl, byte[] archive) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            if (request.RequestUri?.ToString() == assetUrl)
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new ByteArrayContent(archive),
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(releaseJson, Encoding.UTF8, "application/json"),
            });
        }
    }
}
