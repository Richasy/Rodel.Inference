// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Net;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// What happens when the newest upstream build cannot be obtained.
/// </summary>
/// <remarks>
/// Measured against the live feed: release <c>b10156</c> was tagged with <b>zero</b> assets, which
/// upstream does routinely while binaries are still uploading. Before this, "the newest build" being
/// unobtainable meant every model load failed — on a machine with two complete, verified payloads
/// already installed. A backend one build behind is a far better answer than no inference at all.
/// </remarks>
[TestClass]
public sealed class PayloadFallbackTests
{
    [TestMethod]
    public async Task StartWorkerAsync_UsesAnInstalledBuildWhenTheNewestPublishesNoAssets()
    {
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            using var http = new HttpClient(new EmptyReleaseHandler("b10156"));
            var runtime = Runtime(http, root);

            var payload = await runtime.SelectPayloadAsync(Candidates, "b10156", CancellationToken.None);

            Assert.IsNotNull(payload);
            Assert.AreEqual("b10145", payload.Build);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task StartWorkerAsync_PrefersTheNewestInstalledBuildWhenSeveralAreThere()
    {
        var root = TempRoot();
        try
        {
            // Ordered by build number, not by name: b9999 must not outrank b10145.
            Install(root, "b9999", "win-cpu-x64");
            Install(root, "b10145", "win-cpu-x64");

            using var http = new HttpClient(new EmptyReleaseHandler("b10156"));
            var runtime = Runtime(http, root);

            var payload = await runtime.SelectPayloadAsync(Candidates, "b10156", CancellationToken.None);

            Assert.AreEqual("b10145", payload!.Build);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task StartWorkerAsync_ReportsTheInstallFailureWhenNothingIsInstalledEither()
    {
        // A fresh machine has nothing to fall back to, and the reason it could not install is the
        // only useful thing anybody can be told.
        var root = TempRoot();
        try
        {
            using var http = new HttpClient(new EmptyReleaseHandler("b10156"));
            var runtime = Runtime(http, root);

            var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
                async () => await runtime.SelectPayloadAsync(Candidates, "b10156", CancellationToken.None));

            StringAssert.Contains(failure.Message, "b10156");
        }
        finally
        {
            Cleanup(root);
        }
    }

    private static readonly IReadOnlyList<LlamaCppPayloadId> Candidates =
        LlamaCppPayloadResolver.Resolve([], architecture: System.Runtime.InteropServices.Architecture.X64);

    private static LlamaCppRuntime Runtime(HttpClient http, string root) => new(
        new LlamaCppPayloadStore(http, root),
        new LlamaCppRuntimeOptions { PayloadRootPath = root },
        accelerators: static () => []);

    /// <summary>Puts a payload on disk the way an install would leave one.</summary>
    private static void Install(string root, string build, string id)
    {
        var directory = Path.Combine(root, $"{build}-{id}");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "llama-server.exe"), "not a real executable");
    }

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-fallback-" + Guid.NewGuid().ToString("N"));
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

    /// <summary>A release that exists and carries nothing, which is what upstream published.</summary>
    private sealed class EmptyReleaseHandler(string tag) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
            => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(
                    $$"""{ "tag_name": "{{tag}}", "assets": [] }""",
                    Encoding.UTF8,
                    "application/json"),
            });
    }
}
