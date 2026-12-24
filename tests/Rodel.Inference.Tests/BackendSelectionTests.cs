// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using System.Net;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Which llama.cpp build a worker is launched from, and why.
/// </summary>
/// <remarks>
/// <para>
/// The rule this file exists for: <b>a stated build is used verbatim or the load fails saying so.</b>
/// The alternative is ollama's, where naming a library that does not exist skips every candidate
/// behind a <c>slog.Debug</c> and lands on the CPU with nothing reported —
/// <see href="https://github.com/ollama/ollama/issues/3891">#3891</see>,
/// <see href="https://github.com/ollama/ollama/issues/14258">#14258</see>.
/// </para>
/// <para>
/// Every ordered pair of tiers is covered, not just adjacent ones. Comparing each layer only with
/// the one below it leaves the diagonal untested, and that is exactly where this repository's one
/// precedence defect lived.
/// </para>
/// <para>
/// <b>Precedence is asserted through which failure arrives.</b> A local build is a directory
/// somebody compiled, which no test machine has, so these tests point at one that is absent: if the
/// answer is the local directory's error rather than the pin's, the local tier was consulted first.
/// That also pins what a user actually meets, and needs no fake executable pretending to be
/// llama.cpp. The successful path is verified against the real binary and recorded in the guide.
/// </para>
/// </remarks>
[TestClass]
public sealed class BackendSelectionTests
{
    // ---- Tier 1 beats every tier below it -----------------------------------------------------

    [TestMethod]
    public async Task SelectBackend_ConsultsTheLocalBuildBeforeThePin()
    {
        var root = TempRoot();
        try
        {
            // The pinned build is installed and perfectly usable. It must still not be the answer.
            Install(root, "b10145", "win-cpu-x64");
            var absent = AbsentDirectory();

            var failure = await Assert.ThrowsExactlyAsync<DirectoryNotFoundException>(
                async () => await Runtime(root, build: "b10145", localPath: absent)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            StringAssert.Contains(failure.Message, absent);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_ConsultsTheLocalBuildBeforeAnInstalledPayload()
    {
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            await Assert.ThrowsExactlyAsync<DirectoryNotFoundException>(
                async () => await Runtime(root, localPath: AbsentDirectory())
                    .SelectBackendAsync(Candidates, CancellationToken.None));
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_ConsultsTheLocalBuildBeforeTheReleaseFeed()
    {
        var root = TempRoot();
        try
        {
            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            await Assert.ThrowsExactlyAsync<DirectoryNotFoundException>(
                async () => await Runtime(root, localPath: AbsentDirectory(), http: http)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            Assert.AreEqual(0, handler.Requests, "a local build must reach no network.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- Tier 2 beats tiers 3 and 4 -----------------------------------------------------------

    [TestMethod]
    public async Task SelectBackend_UsesThePinnedBuildEvenWhenANewerOneIsInstalled()
    {
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");
            Install(root, "b10176", "win-cpu-x64");

            var selection = await Runtime(root, build: "b10145")
                .SelectBackendAsync(Candidates, CancellationToken.None);

            Assert.AreEqual(BackendOrigin.Pinned, selection.Origin);
            Assert.AreEqual("b10145", selection.Payload.Build);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_NeverAsksUpstreamWhenABuildIsPinnedAndInstalled()
    {
        // A pin that still consulted the release feed would keep the coupling it exists to remove.
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            await Runtime(root, build: "b10145", http: http)
                .SelectBackendAsync(Candidates, CancellationToken.None);

            Assert.AreEqual(0, handler.Requests, "a pinned, installed build must reach no network.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- A stated selection is never substituted ----------------------------------------------

    [TestMethod]
    public async Task SelectBackend_FailsWhenThePinnedBuildCannotBeObtained()
    {
        // The heart of it. Another build is installed and usable, and it is still not offered:
        // answering with something the caller did not ask for is what makes a pin worthless. This
        // is the one place the behaviour deliberately differs from an unpinned load, which falls
        // back precisely so a release tagged before its binaries upload cannot stop all inference.
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            using var http = new HttpClient(new EmptyReleaseHandler("b10176"));

            var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
                async () => await Runtime(root, build: "b10176", http: http)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            StringAssert.Contains(failure.Message, "b10176");
            StringAssert.Contains(failure.Message, "never substituted");

            // It names the build that would run instead, and the way out. A refusal that leaves the
            // reader with no next step is why RamaLama had to add `ramalama info` afterwards.
            StringAssert.Contains(failure.Message, "b10145");
            StringAssert.Contains(failure.Message, "rin backend use --latest");
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_SeparatesAMissingDirectoryFromOneHoldingNoServer()
    {
        // Two failures that must not read the same, because the remedies differ: one is a path that
        // is wrong, the other is a path that is right and a build that was never made. Collapsing
        // both into "failed to start" is the defect this repository already records against its own
        // error writer.
        var empty = TempRoot();
        try
        {
            File.WriteAllText(Path.Combine(empty, "readme.txt"), "not a server");

            var missingDirectory = await Assert.ThrowsExactlyAsync<DirectoryNotFoundException>(
                async () => await Runtime(AbsentDirectory(), localPath: AbsentDirectory())
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            var missingServer = await Assert.ThrowsExactlyAsync<FileNotFoundException>(
                async () => await Runtime(AbsentDirectory(), localPath: empty)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            StringAssert.Contains(missingDirectory.Message, "does not exist");
            StringAssert.Contains(missingServer.Message, LlamaCppPayloadStore.ServerFileName);
            StringAssert.Contains(missingServer.Message, empty);
        }
        finally
        {
            Cleanup(empty);
        }
    }

    [TestMethod]
    public async Task SelectBackend_ReportsALocalFileThatCannotBeRun()
    {
        // A file with the right name is not a llama.cpp build. Accepting it defers the failure to
        // the next model load, where it surfaces as a worker that would not start and says nothing
        // about the setting that caused it.
        var local = TempRoot();
        try
        {
            File.WriteAllText(
                Path.Combine(local, LlamaCppPayloadStore.ServerFileName),
                "this is not an executable");

            var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
                async () => await Runtime(AbsentDirectory(), localPath: local)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            StringAssert.Contains(failure.Message, LlamaCppPayloadStore.ServerFileName);
        }
        finally
        {
            Cleanup(local);
        }
    }

    // ---- Tier 3 beats tier 4, which is the behaviour change -----------------------------------

    [TestMethod]
    public async Task SelectBackend_UsesAnInstalledBuildWithoutAskingUpstreamAtAll()
    {
        // Measured motivation: upstream b10180 published only the Windows CPU archives, so asking
        // "what is newest" and taking it ran an RTX 4090 in system memory while a working b10176
        // CUDA payload sat on disk. What is installed is the lock; nothing is written to make it one.
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            var selection = await Runtime(root, http: http)
                .SelectBackendAsync(Candidates, CancellationToken.None);

            Assert.AreEqual(BackendOrigin.Installed, selection.Origin);
            Assert.AreEqual("b10145", selection.Payload.Build);
            Assert.AreEqual(0, handler.Requests, "an installed backend must reach no network.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_PrefersTheNewestInstalledBuild()
    {
        var root = TempRoot();
        try
        {
            // b9999 must not outrank b10145: upstream tags are `b` plus a decimal, so a string
            // comparison would pin the machine to a stale payload forever.
            Install(root, "b9999", "win-cpu-x64");
            Install(root, "b10145", "win-cpu-x64");

            var selection = await Runtime(root).SelectBackendAsync(Candidates, CancellationToken.None);

            Assert.AreEqual("b10145", selection.Payload.Build);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task SelectBackend_ReachesTheFeedOnlyWhenNothingIsInstalled()
    {
        var root = TempRoot();
        try
        {
            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            // Nothing installed, so the feed is the only remaining source. It answers with a
            // release carrying no assets, which is a fetch failure rather than a pin being ignored.
            var failure = await Assert.ThrowsExactlyAsync<InvalidOperationException>(
                async () => await Runtime(root, http: http)
                    .SelectBackendAsync(Candidates, CancellationToken.None));

            Assert.IsTrue(handler.Requests > 0, "with nothing installed the feed is the only source.");
            Assert.IsFalse(
                failure.Message.Contains("never substituted", StringComparison.Ordinal),
                "nobody pinned anything here, so the pin's wording must not appear.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- The reason travels with the answer ---------------------------------------------------

    [TestMethod]
    public async Task SelectBackend_SaysWhichSettingDecidedIt()
    {
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            var pinned = await Runtime(root, build: "b10145")
                .SelectBackendAsync(Candidates, CancellationToken.None);
            var installed = await Runtime(root).SelectBackendAsync(Candidates, CancellationToken.None);

            Assert.AreEqual(BackendOrigin.Pinned, pinned.Origin);
            Assert.IsTrue(pinned.IsExplicit, "a pin is something the user stated.");

            Assert.AreEqual(BackendOrigin.Installed, installed.Origin);
            Assert.IsFalse(installed.IsExplicit, "nobody stated this one.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- Reading a build number out of what the executable prints -------------------------------

    [TestMethod]
    public void ParseBuild_ReadsWhatTheRealExecutablePrints()
    {
        // Copied from a real run of llama-server --version, which exits 0 and writes both lines.
        const string Real = """
            version: 10176 (f5b9bd39b)
            built with Clang 20.1.8 for Windows x86_64
            """;

        Assert.AreEqual("b10176", LocalBackendBuild.ParseBuild(Real));
    }

    [TestMethod]
    public void ParseBuild_AddsThePrefixUpstreamOmits()
    {
        // Release tags carry a `b`; --version does not. One spelling has to reach the directory
        // names and the release feed, or a build named one way would be looked up the other.
        Assert.AreEqual("b10180", LocalBackendBuild.ParseBuild("version: 10180 (11b068d06)"));
    }

    [TestMethod]
    public void ParseBuild_RejectsOutputThatIsNotLlamaCpps()
    {
        Assert.IsNull(LocalBackendBuild.ParseBuild(null));
        Assert.IsNull(LocalBackendBuild.ParseBuild(string.Empty));
        Assert.IsNull(LocalBackendBuild.ParseBuild("'--version' is not recognized"));
        Assert.IsNull(LocalBackendBuild.ParseBuild("version: unknown"));
    }

    // ---- A build tag as somebody would type it -------------------------------------------------

    [TestMethod]
    public void Normalize_AcceptsBothSpellingsAndEmitsOne()
    {
        // The prefix is optional going in, because --version prints the number without it and
        // whoever read that will type what they saw.
        Assert.AreEqual("b10176", Server.BackendCommand.Normalize("b10176"));
        Assert.AreEqual("b10176", Server.BackendCommand.Normalize("10176"));
        Assert.AreEqual("b10176", Server.BackendCommand.Normalize("  B10176 "));
    }

    [TestMethod]
    public void Normalize_RejectsAnythingThatIsNotABuildTag()
    {
        // This value reaches a directory name and a release URL, so it is refused rather than
        // sanitized.
        Assert.IsNull(Server.BackendCommand.Normalize(null));
        Assert.IsNull(Server.BackendCommand.Normalize(string.Empty));
        Assert.IsNull(Server.BackendCommand.Normalize("latest"));
        Assert.IsNull(Server.BackendCommand.Normalize("b10176-win-cpu-x64"));
        Assert.IsNull(Server.BackendCommand.Normalize("../../etc"));
        Assert.IsNull(Server.BackendCommand.Normalize("b" + new string('9', 13)));
    }

    // ---- What the settings select, before anything is probed ------------------------------------

    [TestMethod]
    public void DescribeSelection_NamesTheSettingBehindEachAnswer()
    {
        // Nobody being able to tell which setting won is the single most reported configuration
        // failure upstream — ollama #14347 — so the name of the setting is part of the answer.
        var local = Server.BackendCommand.DescribeSelection(new LlamaCppRuntimeOptions
        {
            PayloadRootPath = "x",
            LocalPath = @"C:\src\llama.cpp\build\bin",
            Build = "b10145",
        });

        var pinned = Server.BackendCommand.DescribeSelection(
            new LlamaCppRuntimeOptions { PayloadRootPath = "x", Build = "b10145" });

        var neither = Server.BackendCommand.DescribeSelection(
            new LlamaCppRuntimeOptions { PayloadRootPath = "x" });

        StringAssert.Contains(local, "llamaCppPath");
        StringAssert.Contains(local, @"C:\src\llama.cpp\build\bin");

        StringAssert.Contains(pinned, "llamaCppBuild");
        StringAssert.Contains(pinned, "b10145");

        StringAssert.Contains(neither, "newest installed");
    }

    [TestMethod]
    public void DescribeSelection_NamesAPinnedVariantToo()
    {
        // A line that reported only the build would say "the newest installed build" on a machine
        // pinned to cuda-12.4 — true about half the selection and silent about the half somebody
        // chose deliberately. Found by running the command, not by a test: `backend ls` reported
        // the default while `config.json` held a variant.
        var variantOnly = Server.BackendCommand.DescribeSelection(
            new LlamaCppRuntimeOptions { PayloadRootPath = "x", Variant = "cuda-12.4" });

        var both = Server.BackendCommand.DescribeSelection(
            new LlamaCppRuntimeOptions { PayloadRootPath = "x", Build = "b10145", Variant = "vulkan" });

        StringAssert.Contains(variantOnly, "cuda-12.4");
        StringAssert.Contains(variantOnly, "llamaCppVariant");

        StringAssert.Contains(both, "b10145");
        StringAssert.Contains(both, "vulkan");
    }

    [TestMethod]
    public void ResolveCandidates_HonoursAPinnedVariantAndOffersNoFallback()
    {
        // A stated variant is used verbatim: the walk that would quietly move to the next candidate
        // is what somebody choosing a variant is trying to stop.
        var automatic = new LlamaCppRuntimeOptions { PayloadRootPath = "x" }
            .ResolveCandidates([AcceleratorKind.Cuda, AcceleratorKind.Vulkan]);

        var pinned = new LlamaCppRuntimeOptions { PayloadRootPath = "x", Variant = "vulkan" }
            .ResolveCandidates([AcceleratorKind.Cuda, AcceleratorKind.Vulkan]);

        Assert.IsGreaterThan(1, automatic.Count);
        Assert.HasCount(1, pinned);
        StringAssert.Contains(pinned[0].ToString(), "vulkan");
    }

    [TestMethod]
    public void ResolveCandidates_IsWhatEveryCommandAsks()
    {
        // Found by running `rin backend ls` with a variant pinned: the tick sat beside cuda-13.3
        // while the line two rows above read `variant vulkan`. Two commands asked the raw resolver
        // directly and so answered with the automatic first choice — the same disagreement ADR 0025
        // records between `doctor` and a load, one setting later.
        //
        // Asserted by reflection rather than by wording: a new command that resolves candidates for
        // itself is the way this returns, and the count is what notices.
        var offenders = new List<string>();

        foreach (var file in Directory.EnumerateFiles(
            CommandsDirectory(),
            "*.cs",
            SearchOption.AllDirectories))
        {
            var text = File.ReadAllText(file);
            var name = Path.GetFileName(file);

            // Two legitimate uses remain, and both answer a question about the machine rather than
            // about the configuration: BackendCommand asks what the hardware offers (the "detected"
            // column) and what platform tokens this build uses, and doctor prints the hardware's
            // candidate list beside the one thing a load would actually try.
            var allowance = name switch
            {
                "BackendCommand.cs" => 2,
                "StoreCommands.cs" => 1,
                _ => 0,
            };

            var uses = text.Split("LlamaCppPayloadResolver.Resolve(").Length - 1;
            if (uses > allowance)
            {
                offenders.Add($"{name}: {uses} direct uses, {allowance} allowed");
            }
        }

        Assert.IsEmpty(
            offenders,
            "resolve candidates through LlamaCppRuntimeOptions.ResolveCandidates so a pinned "
            + $"variant is honoured: {string.Join("; ", offenders)}");
    }

    private static string CommandsDirectory()
    {
        var directory = AppContext.BaseDirectory;
        while (directory is { Length: > 0 })
        {
            var candidate = Path.Combine(directory, "src", "Rodel.Inference.Server", "Commands");
            if (Directory.Exists(candidate))
            {
                return candidate;
            }

            directory = Path.GetDirectoryName(directory);
        }

        throw new DirectoryNotFoundException("Could not locate the commands directory from the test host.");
    }

    // ---- What is claimed about a build, and what is merely known -------------------------------

    [TestMethod]
    public void LocalBuildIdentifier_ClaimsNothingAboutAcceleration()
    {
        // Measured on a real machine: pointing --path at a directory holding the CUDA payload made
        // doctor report "no accelerator support" two lines above a device probe that listed the
        // RTX 4090. A local build's identifier carries no backend token, so reading acceleration
        // out of it invents a claim about hardware nothing examined — the Foundry Local #792 shape.
        // The identifier is therefore not accelerated AND must never be used to say so.
        Assert.IsFalse(
            LocalBackendBuild.LocalId.IsAccelerated,
            "there is no asset name to read a backend out of.");

        // A downloaded payload is the opposite: its asset name is exactly that claim.
        Assert.IsTrue(new LlamaCppPayloadId("win", "cuda-13.3", "x64").IsAccelerated);
        Assert.IsFalse(new LlamaCppPayloadId("win", "cpu", "x64").IsAccelerated);
    }

    [TestMethod]
    public void LocalBuildIdentifier_IsNotAnAssetNameThatCouldBeFetched()
    {
        // Nothing about a local build is downloadable, and an identifier that composed into a
        // plausible release asset would invite an attempt to fetch one.
        var rendered = LocalBackendBuild.LocalId.ToString();

        Assert.AreEqual("local-build", rendered);
        StringAssert.Contains(
            LocalBackendBuild.LocalId.ToAssetName("b10176"),
            "local",
            "if this ever looks like a real asset name, the reason above has been lost.");
    }

    // ---- Probing answers a question about the hardware ------------------------------------------

    [TestMethod]
    public async Task ProbeHardware_FallsBackToAnyInstalledPayloadWhenThePinIsNotFetchedYet()
    {
        // Measured: pinning a build that was not on disk made the probe report no devices, so a run
        // printed `0/28 layers fit on device` and `Cuda, Vulkan detected but unusable by this
        // backend` — seconds before the worker fetched that same build's CUDA payload and put all
        // 28 layers on the card. Reporting an RTX 4090 as absent is confidently wrong; "does this
        // machine have a device" is answered by any installed payload, while what runs stays pinned.
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");

            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            var profile = await Runtime(root, build: "b99999", http: http)
                .ProbeHardwareAsync(CancellationToken.None);

            Assert.IsNotNull(profile);

            // The installed payload was reached rather than the pin's absence being reported as a
            // machine with nothing on it. The fake executable enumerates nothing, so what is pinned
            // here is that the fallback happened at all: the backend named is the installed one.
            Assert.AreEqual("win-cpu-x64", profile.BackendId);
            Assert.AreEqual(0, handler.Requests, "probing must not fetch anything.");
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public async Task ProbeHardware_ReportsTheCpuCandidateWhenNothingIsInstalledAtAll()
    {
        // Unchanged behaviour, pinned so the fallback above cannot quietly turn a fresh machine
        // into something that claims a backend it does not have.
        var root = TempRoot();
        try
        {
            var profile = await Runtime(root, build: "b10145").ProbeHardwareAsync(CancellationToken.None);

            Assert.IsNotNull(profile);
            Assert.AreEqual(0, profile.Devices.Count);
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- Read-only installed selection has zero network/install side effects -------------------

    [TestMethod]
    public async Task TrySelectInstalledAsync_ReturnsNullWithoutNetworkWhenNothingOrPinIsMissing()
    {
        var root = TempRoot();
        try
        {
            var handler = new CountingHandler();
            using var http = new HttpClient(handler);

            // Empty store, unpinned -> null with zero network traffic.
            var unpinnedEmpty = await Runtime(root, http: http)
                .TrySelectInstalledAsync(Candidates, CancellationToken.None);
            Assert.IsNull(unpinnedEmpty);
            Assert.AreEqual(0, handler.Requests);

            // Another build installed, pinned build missing -> null (never substitutes, zero network).
            Install(root, "b10145", "win-cpu-x64");
            var pinnedMissing = await Runtime(root, build: "b10176", http: http)
                .TrySelectInstalledAsync(Candidates, CancellationToken.None);
            Assert.IsNull(pinnedMissing);
            Assert.AreEqual(0, handler.Requests);

            // Installed pinned build -> Pinned with zero network.
            var pinnedPresent = await Runtime(root, build: "b10145", http: http)
                .TrySelectInstalledAsync(Candidates, CancellationToken.None);
            Assert.IsNotNull(pinnedPresent);
            Assert.AreEqual(BackendOrigin.Pinned, pinnedPresent.Origin);
            Assert.AreEqual("b10145", pinnedPresent.Payload.Build);
            Assert.AreEqual(0, handler.Requests);

            // Installed unpinned build -> Installed with zero network.
            var unpinnedPresent = await Runtime(root, http: http)
                .TrySelectInstalledAsync(Candidates, CancellationToken.None);
            Assert.IsNotNull(unpinnedPresent);
            Assert.AreEqual(BackendOrigin.Installed, unpinnedPresent.Origin);
            Assert.AreEqual("b10145", unpinnedPresent.Payload.Build);
            Assert.AreEqual(0, handler.Requests);
        }
        finally
        {
            Cleanup(root);
        }
    }

    [TestMethod]
    public void ListInstalledIds_ReturnsDistinctIdsWithoutMeasuringSizes()
    {
        var root = TempRoot();
        try
        {
            Install(root, "b10145", "win-cpu-x64");
            Install(root, "b10176", "win-cpu-x64");
            Install(root, "b10176", "win-vulkan-x64");

            using var http = new HttpClient(new CountingHandler());
            var store = new LlamaCppPayloadStore(http, root);

            var ids = store.ListInstalledIds();
            Assert.AreEqual(2, ids.Count);
            CollectionAssert.Contains(ids.ToArray(), new LlamaCppPayloadId("win", "cpu", "x64"));
            CollectionAssert.Contains(ids.ToArray(), new LlamaCppPayloadId("win", "vulkan", "x64"));
        }
        finally
        {
            Cleanup(root);
        }
    }

    // ---- Helpers ------------------------------------------------------------------------------

    private static readonly IReadOnlyList<LlamaCppPayloadId> Candidates =
        LlamaCppPayloadResolver.Resolve([], architecture: System.Runtime.InteropServices.Architecture.X64);

    private static LlamaCppRuntime Runtime(
        string root,
        string? build = null,
        string? localPath = null,
        HttpClient? http = null) => new(
        new LlamaCppPayloadStore(http ?? new HttpClient(new EmptyReleaseHandler("b0")), root),
        new LlamaCppRuntimeOptions { PayloadRootPath = root, Build = build, LocalPath = localPath },
        accelerators: static () => []);

    /// <summary>Puts a payload on disk the way an install would leave one.</summary>
    private static void Install(string root, string build, string id)
    {
        var directory = Path.Combine(root, $"{build}-{id}");
        Directory.CreateDirectory(directory);
        File.WriteAllText(
            Path.Combine(directory, LlamaCppPayloadStore.ServerFileName),
            "not a real executable");
    }

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-backend-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    /// <summary>A path that is guaranteed not to exist.</summary>
    private static string AbsentDirectory() =>
        Path.Combine(Path.GetTempPath(), "rin-absent-" + Guid.NewGuid().ToString("N"));

    private static void Cleanup(string root)
    {
        try
        {
            Directory.Delete(root, recursive: true);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException
            or DirectoryNotFoundException)
        {
            // A temp directory that outlives a test run is not a test failure.
        }
    }

    /// <summary>A release that exists and carries nothing, which is what upstream publishes.</summary>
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

    /// <summary>Counts requests, so "reaches no network" is asserted rather than assumed.</summary>
    private sealed class CountingHandler : HttpMessageHandler
    {
        private int _requests;

        public int Requests => _requests;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            Interlocked.Increment(ref _requests);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(
                    """{ "tag_name": "b99999", "assets": [] }""",
                    Encoding.UTF8,
                    "application/json"),
            });
        }
    }
}
