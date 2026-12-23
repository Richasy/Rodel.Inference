// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class BackendCommandTests
{
    [TestMethod]
    public async Task BackendListInstalled_MakesZeroNetworkRequestsAndZeroInstallations()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-backend-ls-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);

        try
        {
            var httpCalls = 0;
            using var http = new HttpClient(new ThrowingHttpHandler(() => httpCalls++));
            var store = new LlamaCppPayloadStore(http, root);

            // 1. Empty payload directory: must neither fetch nor create anything on disk.
            using (var output = new StringWriter())
            {
                var reporter = new ConsoleReporter(output, interactive: false);
                var exit = await BackendCommand.ListInstalledAsync(
                    store,
                    new LlamaCppRuntimeOptions { PayloadRootPath = root },
                    root,
                    reporter,
                    CancellationToken.None);

                Assert.AreEqual(0, exit);
                Assert.AreEqual(0, httpCalls, "backend ls must make zero network calls when empty.");
                Assert.AreEqual(0, Directory.GetDirectories(root).Length, "backend ls must not install payloads.");
                StringAssert.Contains(output.ToString(), "nothing yet");
            }

            // 2. Installed CPU build + pinned missing build: still zero network calls or installs.
            var installedDir = Path.Combine(root, "b10180-win-cpu-x64");
            Directory.CreateDirectory(installedDir);
            await File.WriteAllBytesAsync(Path.Combine(installedDir, "llama-server.exe"), [0x4D, 0x5A]);

            using (var output = new StringWriter())
            {
                var reporter = new ConsoleReporter(output, interactive: false);
                var exit = await BackendCommand.ListInstalledAsync(
                    store,
                    new LlamaCppRuntimeOptions
                    {
                        PayloadRootPath = root,
                        Build = "b99999",
                        Variant = "cpu",
                    },
                    root,
                    reporter,
                    CancellationToken.None);

                Assert.AreEqual(0, exit);
                Assert.AreEqual(0, httpCalls, "backend ls must make zero network calls when pinned build is absent.");
                Assert.AreEqual(1, Directory.GetDirectories(root).Length, "backend ls must not download missing pinned build.");
                StringAssert.Contains(output.ToString(), "b10180");
            }

            // 3. Installed build matches pinned build: marks active with zero network calls.
            using (var output = new StringWriter())
            {
                var reporter = new ConsoleReporter(output, interactive: false);
                var exit = await BackendCommand.ListInstalledAsync(
                    store,
                    new LlamaCppRuntimeOptions
                    {
                        PayloadRootPath = root,
                        Build = "b10180",
                        Variant = "cpu",
                    },
                    root,
                    reporter,
                    CancellationToken.None);

                Assert.AreEqual(0, exit);
                Assert.AreEqual(0, httpCalls, "backend ls must make zero network calls when active build is installed.");
                StringAssert.Contains(output.ToString(), $"{reporter.Glyphs.Ok} b10180");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task DoctorReportBackend_MakesZeroNetworkRequestsAndZeroInstallations()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-doctor-backend-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);

        try
        {
            var httpCalls = 0;
            using var http = new HttpClient(new ThrowingHttpHandler(() => httpCalls++));
            var store = new LlamaCppPayloadStore(http, root);
            IReadOnlyList<LlamaCppPayloadId> candidates = [new("win", "cpu", "x64")];

            // 1. Nothing installed: reports absence without fetching upstream.
            var defaultOptions = new LlamaCppRuntimeOptions { PayloadRootPath = root, Variant = "cpu" };
            var defaultRuntime = new LlamaCppRuntime(store, defaultOptions, accelerators: () => []);
            using (var output = new StringWriter())
            {
                var selection = await DoctorCommand.ReportBackendAsync(
                    defaultRuntime,
                    defaultOptions,
                    new ConsoleReporter(output, interactive: false),
                    [],
                    candidates,
                    CancellationToken.None);

                Assert.IsNull(selection);
                Assert.AreEqual(0, httpCalls);
                Assert.AreEqual(0, Directory.GetDirectories(root).Length);
                StringAssert.Contains(output.ToString(), "not installed yet");
            }

            // 2. Pinned build not yet installed: warns without fetching upstream.
            var pinnedOptions = new LlamaCppRuntimeOptions { PayloadRootPath = root, Build = "b99999", Variant = "cpu" };
            var pinnedRuntime = new LlamaCppRuntime(store, pinnedOptions, accelerators: () => []);
            using (var output = new StringWriter())
            {
                var selection = await DoctorCommand.ReportBackendAsync(
                    pinnedRuntime,
                    pinnedOptions,
                    new ConsoleReporter(output, interactive: false),
                    [],
                    candidates,
                    CancellationToken.None);

                Assert.IsNull(selection);
                Assert.AreEqual(0, httpCalls);
                Assert.AreEqual(0, Directory.GetDirectories(root).Length);
                StringAssert.Contains(output.ToString(), "b99999");
                StringAssert.Contains(output.ToString(), "not installed yet");
            }

            // 3. Installed build present: selects installed build with zero network requests.
            var installedDir = Path.Combine(root, "b10180-win-cpu-x64");
            Directory.CreateDirectory(installedDir);
            await File.WriteAllBytesAsync(Path.Combine(installedDir, "llama-server.exe"), [0x4D, 0x5A]);

            using (var output = new StringWriter())
            {
                var selection = await DoctorCommand.ReportBackendAsync(
                    defaultRuntime,
                    defaultOptions,
                    new ConsoleReporter(output, interactive: false),
                    [],
                    candidates,
                    CancellationToken.None);

                Assert.IsNotNull(selection);
                Assert.AreEqual("b10180", selection.Payload.Build);
                Assert.AreEqual(0, httpCalls);
                StringAssert.Contains(output.ToString(), "llama.cpp b10180");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void CommandContext_Trimmed_NormalizesBlankAndPaddedValues()
    {
        Assert.IsNull(CommandContext.Trimmed(null));
        Assert.IsNull(CommandContext.Trimmed(string.Empty));
        Assert.IsNull(CommandContext.Trimmed("   \t\r\n "));
        Assert.AreEqual("b10176", CommandContext.Trimmed("  b10176  "));
    }

    private sealed class ThrowingHttpHandler(Action onRequest) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            onRequest();
            throw new InvalidOperationException($"Unexpected HTTP request during read-only inspection: {request.RequestUri}");
        }
    }
}
