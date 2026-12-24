// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

/// <summary>
/// A payload transfer is reported to somebody.
/// </summary>
/// <remarks>
/// The parameter existed, was plumbed from the CLI down to the byte loop, and <b>every production
/// call site passed null</b> — so a 17 to 308 MB download printed nothing at all. It is the third
/// time this repository has shipped an optional parameter nothing supplies, after
/// <c>projectorPath</c> and <c>LlamaCppRuntimeOptions.Build</c>, and the first two were found by
/// reading the call sites rather than by any test. This one is held by assertions.
/// </remarks>
[TestClass]
public sealed class PayloadProgressTests
{
    private sealed class Recorder : IProgress<PayloadProgress>
    {
        public List<PayloadProgress> Reports { get; } = [];

        public void Report(PayloadProgress value) => Reports.Add(value);
    }

    [TestMethod]
    public void Fraction_NeedsATotalToMeanAnything()
    {
        // The reason the old shape could not be wired: a bare byte count has no total and no name,
        // so nothing downstream could draw a bar from it.
        Assert.AreEqual(0.5, new PayloadProgress("a.zip", 50, 100).Fraction);
        Assert.IsNull(new PayloadProgress("a.zip", 50, 0).Fraction);
    }

    [TestMethod]
    public async Task InstallAsync_ReportsTheTransferItWasGiven()
    {
        // Drives the real fetcher over a real HTTP handler, so what is asserted is that the sink is
        // actually reached — not that a parameter exists.
        var payload = new byte[3 * 1024 * 1024];
        Random.Shared.NextBytes(payload);

        using var handler = new ArchiveHandler(payload);
        using var http = new HttpClient(handler);
        var fetcher = new PayloadFetcher(http);
        var recorder = new Recorder();

        var destination = Path.Combine(Path.GetTempPath(), "rin-progress-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(destination);

        try
        {
            var asset = new ReleaseAsset(
                "payload.zip",
                new Uri("https://example.invalid/payload.zip"),
                payload.Length,
                PayloadVerification.Normalize("sha256:" + Convert.ToHexStringLower(
                    System.Security.Cryptography.SHA256.HashData(payload))));

            await Assert.ThrowsExactlyAsync<InvalidDataException>(
                () => fetcher.InstallAsync(asset, destination, recorder).AsTask());
        }
        catch (InvalidDataException)
        {
        }
        finally
        {
            try
            {
                Directory.Delete(destination, recursive: true);
            }
            catch (IOException)
            {
            }
        }

        // The archive is not a real zip, so extraction fails — after the transfer, which is the part
        // under test. Progress must have been reported, named, and totalled.
        Assert.IsNotEmpty(recorder.Reports);
        Assert.IsTrue(recorder.Reports.All(report => report.Asset == "payload.zip"));
        Assert.IsTrue(recorder.Reports.All(report => report.TotalBytes == payload.Length));
        Assert.AreEqual(0, recorder.Reports[0].BytesCompleted, "a bar should appear before the first block arrives");
        Assert.AreEqual(payload.Length, recorder.Reports[^1].BytesCompleted);
    }

    [TestMethod]
    public async Task InstallAsync_DeletesArchiveWhenDigestVerificationFails()
    {
        var payload = "tampered-archive-bytes"u8.ToArray();
        using var handler = new ArchiveHandler(payload);
        using var http = new HttpClient(handler);
        var fetcher = new PayloadFetcher(http);

        var destination = Path.Combine(Path.GetTempPath(), "rin-progress-cleanup-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(destination);

        try
        {
            var asset = new ReleaseAsset(
                "bad.zip",
                new Uri("https://example.invalid/bad.zip"),
                payload.Length,
                "sha256:" + new string('0', 64));

            await Assert.ThrowsExactlyAsync<InvalidDataException>(
                () => fetcher.InstallAsync(asset, destination).AsTask());

            Assert.IsFalse(
                File.Exists(Path.Combine(destination, "bad.zip")),
                "Rejected archive must be deleted before InstallAsync returns.");
        }
        finally
        {
            try
            {
                Directory.Delete(destination, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [TestMethod]
    public void RuntimeOptions_CarryTheSinkSoEveryPathReachesIt()
    {
        // On the options rather than on IInferenceRuntime.StartWorkerAsync, which is the stable
        // contract the scheduler is written against and has no business carrying a display concern.
        var recorder = new Recorder();
        var options = new LlamaCppRuntimeOptions
        {
            PayloadRootPath = "x",
            PayloadProgress = recorder,
        };

        Assert.AreSame(recorder, options.PayloadProgress);
        Assert.IsNull(new LlamaCppRuntimeOptions { PayloadRootPath = "x" }.PayloadProgress);
    }

    private sealed class ArchiveHandler(byte[] body) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(body),
            });
    }
}
