// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;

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
        // The defect itself, reproduced: a file inside the staged directory is held open, which is
        // what a scanner does, and Windows refuses to rename the directory while it is. Retrying is
        // the whole fix — the first attempt fails and a later one does not.
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");

        var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        var publish = PayloadStaging.PublishAsync(staging, directory).AsTask();

        // Long enough that the first attempt has certainly run and failed.
        await Task.Delay(400);
        Assert.IsFalse(publish.IsCompleted, "the publish should still be retrying");

        await held.DisposeAsync();
        await publish;

        Assert.IsTrue(File.Exists(Path.Combine(directory, "llama-server.exe")));
    }

    [TestMethod]
    public async Task PublishAsync_GivesUpAndSaysWhy()
    {
        // Bounded, because a directory that is genuinely unwritable has to be reported — and
        // reported before somebody concludes the command has hung. The budget is shortened here by
        // holding the handle for the whole run rather than by changing it.
        var staging = Staged();
        var directory = Path.Combine(_root, "payload");

        using var held = new FileStream(
            Path.Combine(staging, "llama-server.exe"),
            FileMode.Open,
            FileAccess.Read,
            FileShare.None);

        using var cancellation = new CancellationTokenSource(TimeSpan.FromSeconds(2));

        await Assert.ThrowsExactlyAsync<TaskCanceledException>(
            () => PayloadStaging.PublishAsync(staging, directory, cancellation.Token).AsTask());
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
}
