// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;

namespace Rodel.Inference.Tests;

/// <summary>
/// Publishing an extracted payload races whatever is scanning it.
/// </summary>
/// <remarks>
/// Observed on a real machine installing <c>b10184-win-cuda-13.3-x64</c>: all 52 files were
/// present and correct, including <c>llama-server.exe</c>, and <c>Directory.Move</c> failed with
/// access denied to the <em>staging</em> path. Several dozen unsigned executables had just landed
/// on disk, which is precisely when a security product opens every one of them. The same install
/// succeeded minutes later with no change but time.
/// </remarks>
[TestClass]
public sealed class PayloadStagingTests
{
    private string _root = null!;

    [TestInitialize]
    public void Setup()
    {
        _root = Path.Combine(Path.GetTempPath(), "rin-staging-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_root);
    }

    [TestCleanup]
    public void Cleanup()
    {
        try
        {
            Directory.Delete(_root, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private string Staged(string name = "payload")
    {
        var staging = Path.Combine(_root, name + ".partial");
        Directory.CreateDirectory(staging);
        File.WriteAllText(Path.Combine(staging, "llama-server.exe"), "stub");
        return staging;
    }

    [TestMethod]
    public async Task PublishAsync_MovesTheStagedPayloadIntoPlace()
    {
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");

        await PayloadStaging.PublishAsync(staging, directory);

        Assert.IsFalse(Directory.Exists(staging));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "llama-server.exe")));
    }

    [TestMethod]
    public async Task PublishAsync_ReplacesAPreviousInstall()
    {
        var directory = Path.Combine(_root, "payload");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "stale.dll"), "old");

        await PayloadStaging.PublishAsync(Staged(), directory);

        Assert.IsFalse(File.Exists(Path.Combine(directory, "stale.dll")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "llama-server.exe")));
    }

    [TestMethod]
    public async Task PublishAsync_SucceedsOnceTheHandleIsReleased()
    {
        // A file inside the staged directory is held open, which is what a scanner does, and
        // Windows refuses to rename the directory while it is. Retrying is the fix, verified
        // deterministically via explicit retry signal and controllable clock instead of sleeps.
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");
        var clock = new TestTimeProvider();
        var firstRetry = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        var publish = PayloadStaging.PublishAsync(
            staging,
            directory,
            PayloadStaging.RetryBudget,
            clock,
            _ => firstRetry.TrySetResult(),
            moveDirectory: null,
            CancellationToken.None).AsTask();

        await firstRetry.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.IsFalse(publish.IsCompleted, "the publish should still be retrying");

        await held.DisposeAsync();
        clock.Advance(TimeSpan.FromMilliseconds(200));
        await publish.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.IsTrue(File.Exists(Path.Combine(directory, "llama-server.exe")));
    }

    [TestMethod]
    public async Task PublishAsync_GivesUpWhenCancelled()
    {
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");
        var clock = new TestTimeProvider();
        var firstRetry = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        using var cancellation = new CancellationTokenSource();
        var publish = PayloadStaging.PublishAsync(
            staging,
            directory,
            PayloadStaging.RetryBudget,
            clock,
            _ => firstRetry.TrySetResult(),
            moveDirectory: null,
            cancellation.Token).AsTask();

        await firstRetry.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await cancellation.CancelAsync();

        await Assert.ThrowsExactlyAsync<TaskCanceledException>(
            () => publish.WaitAsync(TimeSpan.FromSeconds(5)));
    }

    [TestMethod]
    public async Task PublishAsync_GivesUpAndSaysWhyWhenBudgetExpires()
    {
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");
        var clock = new TestTimeProvider();
        var retrySignal = new SemaphoreSlim(0);

        using var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        var publish = PayloadStaging.PublishAsync(
            staging,
            directory,
            TimeSpan.FromMilliseconds(350),
            clock,
            _ => retrySignal.Release(),
            moveDirectory: null,
            CancellationToken.None).AsTask();

        while (!publish.IsCompleted)
        {
            var waited = await Task.WhenAny(publish, retrySignal.WaitAsync()).WaitAsync(TimeSpan.FromSeconds(5));
            if (waited == publish)
            {
                break;
            }

            clock.Advance(TimeSpan.FromMilliseconds(200));
        }

        var failure = await Assert.ThrowsExactlyAsync<IOException>(() => publish);
        StringAssert.Contains(failure.Message, "payload");
        StringAssert.Contains(failure.Message, "Anti-virus");
    }

    [TestMethod]
    public async Task PublishAsync_RollsBackAndPreservesPriorInstallOnSwapFailure()
    {
        var directory = Path.Combine(_root, "payload");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "prior.dll"), "v1-prior");

        var staging = Staged("swap-fail");
        var clock = new TestTimeProvider();
        var retrySignal = new SemaphoreSlim(0);
        var stagingMoveAttempts = 0;

        var publish = PayloadStaging.PublishAsync(
            staging,
            directory,
            TimeSpan.FromMilliseconds(250),
            clock,
            _ => retrySignal.Release(),
            moveDirectory: (source, destination) =>
            {
                if (string.Equals(source, staging, StringComparison.OrdinalIgnoreCase))
                {
                    stagingMoveAttempts++;
                    throw new IOException("Simulated swap failure on staged directory.");
                }

                Directory.Move(source, destination);
            },
            CancellationToken.None).AsTask();

        while (!publish.IsCompleted)
        {
            var waited = await Task.WhenAny(publish, retrySignal.WaitAsync()).WaitAsync(TimeSpan.FromSeconds(5));
            if (waited == publish)
            {
                break;
            }

            clock.Advance(TimeSpan.FromMilliseconds(200));
        }

        await Assert.ThrowsExactlyAsync<IOException>(() => publish);

        Assert.IsGreaterThan(0, stagingMoveAttempts);
        Assert.IsTrue(Directory.Exists(directory), "Prior installation directory must be restored on swap failure.");
        Assert.AreEqual("v1-prior", File.ReadAllText(Path.Combine(directory, "prior.dll")));
        Assert.IsFalse(File.Exists(Path.Combine(directory, "llama-server.exe")));
        Assert.IsFalse(Directory.Exists(staging), "Failed staging directory must be cleaned up.");
        Assert.IsEmpty(
            Directory.GetDirectories(_root, "*.backup-*"),
            "No backup directory may remain after rollback.");
    }

    [TestMethod]
    public async Task PayloadInstallTransaction_CommitsVerifiedPayloadWithProvenanceBeforeSwap()
    {
        var zipBytes = CreateZipArchive(("llama-server.exe", "binary-v2"));
        var digest = "sha256:" + Convert.ToHexStringLower(SHA256.HashData(zipBytes));
        var asset = new ReleaseAsset("payload.zip", new Uri("https://example.invalid/payload.zip"), zipBytes.Length, digest);

        using var handler = new StaticBytesHandler(zipBytes);
        using var http = new HttpClient(handler);
        var fetcher = new PayloadFetcher(http);

        var destination = Path.Combine(_root, "b10184-win-cpu-x64");
        string? observedStaging = null;
        var provenanceExistedBeforeMove = false;

        var result = await PayloadInstallTransaction.ExecuteAsync(
            destination,
            tryFindInstalled: dir => File.Exists(Path.Combine(dir, "llama-server.exe")) ? dir : null,
            stageAndValidateAsync: async (context, ct) =>
            {
                observedStaging = context.StagingDirectory;
                Assert.AreEqual(
                    Path.GetFullPath(_root),
                    Path.GetDirectoryName(Path.GetFullPath(context.StagingDirectory)),
                    "Staging directory must live on the same volume/parent as destination.");

                var record = await context.FetchAndVerifyAsync(fetcher, asset, progress: null, ct);
                Assert.IsTrue(File.Exists(Path.Combine(context.StagingDirectory, "llama-server.exe")));
                return [record];
            },
            resolveInstalled: dir => dir,
            PayloadStaging.RetryBudget,
            TimeProvider.System,
            moveDirectory: (source, target) =>
            {
                if (string.Equals(source, observedStaging, StringComparison.OrdinalIgnoreCase))
                {
                    provenanceExistedBeforeMove = File.Exists(Path.Combine(source, PayloadRecord.FileName));
                }

                Directory.Move(source, target);
            },
            onPublishRetry: null,
            onLockWait: null,
            CancellationToken.None);

        Assert.AreEqual(Path.GetFullPath(destination), result);
        Assert.IsTrue(provenanceExistedBeforeMove, "Provenance record must be written before atomic commit.");
        Assert.IsFalse(Directory.Exists(observedStaging!));

        var payloadRecord = PayloadRecord.Read(destination);
        Assert.IsNotNull(payloadRecord);
        Assert.AreEqual(1, payloadRecord.Assets.Count);
        Assert.AreEqual("payload.zip", payloadRecord.Assets[0].Asset);
        Assert.AreEqual(digest, payloadRecord.Assets[0].Digest);
    }

    [TestMethod]
    public async Task PayloadInstallTransaction_ConcurrentInstallersStageOnceAndRecheckUnderLock()
    {
        var destination = Path.Combine(_root, "concurrent-payload");
        var stagingEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseFirst = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var stageCount = 0;

        async Task<string> RunInstallAsync() =>
            await PayloadInstallTransaction.ExecuteAsync(
                destination,
                tryFindInstalled: dir => File.Exists(Path.Combine(dir, "worker.bin")) ? dir : null,
                stageAndValidateAsync: async (context, _) =>
                {
                    Interlocked.Increment(ref stageCount);
                    stagingEntered.TrySetResult();
                    await releaseFirst.Task;
                    File.WriteAllText(Path.Combine(context.StagingDirectory, "worker.bin"), "ok");
                    return [new PayloadAssetRecord { Asset = "worker.zip", Digest = "sha256:" + new string('a', 64), SizeBytes = 2 }];
                },
                resolveInstalled: dir => dir,
                CancellationToken.None);

        var first = Task.Run(RunInstallAsync);
        await stagingEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        var second = Task.Run(RunInstallAsync);
        releaseFirst.TrySetResult();

        var results = await Task.WhenAll(first, second).WaitAsync(TimeSpan.FromSeconds(5));

        Assert.AreEqual(1, Volatile.Read(ref stageCount), "Second installer must see installed payload after acquiring lock.");
        Assert.AreEqual(Path.GetFullPath(destination), results[0]);
        Assert.AreEqual(Path.GetFullPath(destination), results[1]);
        Assert.IsEmpty(Directory.GetDirectories(_root, "*.stage-*"));
    }

    [TestMethod]
    public async Task PayloadInstallTransaction_WaitsForCrossProcessLockAndRechecksAfterRelease()
    {
        var destination = Path.Combine(_root, "cross-process-payload");
        var lockPath = PayloadInstallTransaction.GetLockFilePath(destination);
        var clock = new TestTimeProvider();
        var lockWaitHit = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var stageCount = 0;

        var externalLock = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);

        var installTask = PayloadInstallTransaction.ExecuteAsync(
            destination,
            tryFindInstalled: dir => File.Exists(Path.Combine(dir, "worker.bin")) ? dir : null,
            stageAndValidateAsync: (_, _) =>
            {
                Interlocked.Increment(ref stageCount);
                return ValueTask.FromResult<IReadOnlyList<PayloadAssetRecord>>([]);
            },
            resolveInstalled: dir => dir,
            PayloadStaging.RetryBudget,
            clock,
            moveDirectory: null,
            onPublishRetry: null,
            onLockWait: _ => lockWaitHit.TrySetResult(),
            CancellationToken.None).AsTask();

        await lockWaitHit.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.IsFalse(installTask.IsCompleted);
        Assert.AreEqual(0, Volatile.Read(ref stageCount));

        // Simulate the other process completing installation while holding the lock.
        Directory.CreateDirectory(destination);
        File.WriteAllText(Path.Combine(destination, "worker.bin"), "from-other-process");
        await externalLock.DisposeAsync();

        clock.Advance(TimeSpan.FromMilliseconds(50));
        var resolved = await installTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.AreEqual(Path.GetFullPath(destination), resolved);
        Assert.AreEqual(0, Volatile.Read(ref stageCount));
    }

    [TestMethod]
    public async Task PayloadInstallTransaction_PreservesPriorInstallAndCleansStagingOnValidationOrSwapFailure()
    {
        var destination = Path.Combine(_root, "rollback-tx");
        Directory.CreateDirectory(destination);
        File.WriteAllText(Path.Combine(destination, "existing.dll"), "keep-me");

        string? validationStaging = null;
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await PayloadInstallTransaction.ExecuteAsync<string>(
                destination,
                tryFindInstalled: _ => null,
                stageAndValidateAsync: (context, _) =>
                {
                    validationStaging = context.StagingDirectory;
                    File.WriteAllText(Path.Combine(context.StagingDirectory, "partial.bin"), "bad");
                    throw new InvalidOperationException("Missing required binary.");
                },
                resolveInstalled: dir => dir,
                CancellationToken.None));

        Assert.IsNotNull(validationStaging);
        Assert.IsFalse(Directory.Exists(validationStaging), "Staging directory must be deleted on validation failure.");
        Assert.AreEqual("keep-me", File.ReadAllText(Path.Combine(destination, "existing.dll")));

        var clock = new TestTimeProvider();
        var retrySignal = new SemaphoreSlim(0);
        string? swapStaging = null;

        var failedSwap = PayloadInstallTransaction.ExecuteAsync<string>(
            destination,
            tryFindInstalled: _ => null,
            stageAndValidateAsync: (context, _) =>
            {
                swapStaging = context.StagingDirectory;
                File.WriteAllText(Path.Combine(context.StagingDirectory, "new.dll"), "v2");
                return ValueTask.FromResult<IReadOnlyList<PayloadAssetRecord>>(
                    [new PayloadAssetRecord { Asset = "v2.zip", Digest = "sha256:" + new string('b', 64), SizeBytes = 2 }]);
            },
            resolveInstalled: dir => dir,
            TimeSpan.FromMilliseconds(200),
            clock,
            moveDirectory: (source, target) =>
            {
                if (string.Equals(source, swapStaging, StringComparison.OrdinalIgnoreCase))
                {
                    throw new IOException("Simulated swap failure.");
                }

                Directory.Move(source, target);
            },
            onPublishRetry: _ => retrySignal.Release(),
            onLockWait: null,
            CancellationToken.None).AsTask();

        while (!failedSwap.IsCompleted)
        {
            var waited = await Task.WhenAny(failedSwap, retrySignal.WaitAsync()).WaitAsync(TimeSpan.FromSeconds(5));
            if (waited == failedSwap)
            {
                break;
            }

            clock.Advance(TimeSpan.FromMilliseconds(200));
        }

        await Assert.ThrowsExactlyAsync<IOException>(() => failedSwap);
        Assert.IsNotNull(swapStaging);
        Assert.IsFalse(Directory.Exists(swapStaging));
        Assert.AreEqual("keep-me", File.ReadAllText(Path.Combine(destination, "existing.dll")));
        Assert.IsFalse(File.Exists(Path.Combine(destination, "new.dll")));
    }

    [TestMethod]
    public async Task PrepareAsync_ClearsWhatAFailedInstallLeftBehind()
    {
        // The same race one run later: a previous install that could not publish leaves a fully
        // populated staging directory, and preparing to stage again has to remove it.
        var staging = Staged();
        File.WriteAllText(Path.Combine(staging, "ggml.dll"), "old");

        await PayloadStaging.PrepareAsync(staging);

        Assert.IsTrue(Directory.Exists(staging));
        Assert.IsEmpty(Directory.GetFileSystemEntries(staging));
    }

    [TestMethod]
    public async Task PrepareAsync_CreatesTheDirectoryWhenThereIsNone()
    {
        var staging = Path.Combine(_root, "fresh.partial");

        await PayloadStaging.PrepareAsync(staging);

        Assert.IsTrue(Directory.Exists(staging));
    }

    [TestMethod]
    public void Discard_DoesNotThrowWhenItCannotDelete()
    {
        // It runs on paths that are already reporting a failure, so throwing here would replace the
        // reason an install failed with the reason its cleanup did.
        var staging = Staged();

        using var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        PayloadStaging.Discard(staging);
        PayloadStaging.Discard(Path.Combine(_root, "never-existed"));
    }

    private static byte[] CreateZipArchive(params (string EntryName, string Content)[] entries)
    {
        using var stream = new MemoryStream();
        using (var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach (var (entryName, content) in entries)
            {
                var entry = archive.CreateEntry(entryName);
                using var writer = new StreamWriter(entry.Open());
                writer.Write(content);
            }
        }

        return stream.ToArray();
    }

    private sealed class StaticBytesHandler(byte[] body) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(body),
            });
    }
}
