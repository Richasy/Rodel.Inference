// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Payloads;

/// <summary>
/// Context passed to the staging callback of <see cref="PayloadInstallTransaction"/>.
/// </summary>
internal sealed class PayloadStagingContext
{
    internal PayloadStagingContext(string stagingDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stagingDirectory);
        StagingDirectory = stagingDirectory;
    }

    /// <summary>Unique same-volume directory dedicated to this install attempt.</summary>
    internal string StagingDirectory { get; }

    /// <summary>Downloads, verifies SHA-256, and extracts an asset directly into <see cref="StagingDirectory"/>.</summary>
    internal ValueTask<PayloadAssetRecord> FetchAndVerifyAsync(
        PayloadFetcher fetcher,
        ReleaseAsset asset,
        IProgress<PayloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(fetcher);
        return fetcher.InstallAsync(asset, StagingDirectory, progress, cancellationToken);
    }

    /// <summary>Downloads, verifies SHA-256, and extracts an asset into an isolated subdirectory of <see cref="StagingDirectory"/>.</summary>
    internal ValueTask<PayloadAssetRecord> FetchAndVerifyAsync(
        PayloadFetcher fetcher,
        ReleaseAsset asset,
        string relativeSubdirectory,
        IProgress<PayloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(fetcher);
        ArgumentException.ThrowIfNullOrWhiteSpace(relativeSubdirectory);

        var target = Path.Combine(StagingDirectory, relativeSubdirectory);
        Directory.CreateDirectory(target);
        return fetcher.InstallAsync(asset, target, progress, cancellationToken);
    }
}

/// <summary>
/// Coordinates transactional backend payload installation with per-destination cross-process
/// locking, recheck-after-lock, unique same-volume staging, provenance-before-commit,
/// rollback-safe swap, and guaranteed staging cleanup.
/// </summary>
internal static class PayloadInstallTransaction
{
    private static readonly TimeSpan[] LockBackoff =
    [
        TimeSpan.FromMilliseconds(20),
        TimeSpan.FromMilliseconds(40),
        TimeSpan.FromMilliseconds(80),
        TimeSpan.FromMilliseconds(100),
    ];

    private static readonly Lock InProcessLockTableGate = new();
    private static readonly Dictionary<string, RefCountedLock> InProcessLocks = new(
        OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

    internal static string GetLockFilePath(string destinationDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationDirectory);

        var (parentDirectory, directoryName) = NormalizeDestination(destinationDirectory);
        return Path.Combine(parentDirectory, $".{directoryName}.lock");
    }

    internal static ValueTask<TResult> ExecuteAsync<TResult>(
        string destinationDirectory,
        Func<string, TResult?> tryFindInstalled,
        Func<PayloadStagingContext, CancellationToken, ValueTask<IReadOnlyList<PayloadAssetRecord>>> stageAndValidateAsync,
        Func<string, TResult> resolveInstalled,
        CancellationToken cancellationToken = default)
        where TResult : class =>
        ExecuteAsync(
            destinationDirectory,
            tryFindInstalled,
            stageAndValidateAsync,
            resolveInstalled,
            PayloadStaging.RetryBudget,
            TimeProvider.System,
            moveDirectory: null,
            onPublishRetry: null,
            onLockWait: null,
            cancellationToken);

    internal static async ValueTask<TResult> ExecuteAsync<TResult>(
        string destinationDirectory,
        Func<string, TResult?> tryFindInstalled,
        Func<PayloadStagingContext, CancellationToken, ValueTask<IReadOnlyList<PayloadAssetRecord>>> stageAndValidateAsync,
        Func<string, TResult> resolveInstalled,
        TimeSpan publishRetryBudget,
        TimeProvider timeProvider,
        Action<string, string>? moveDirectory,
        Action<int>? onPublishRetry,
        Action<int>? onLockWait,
        CancellationToken cancellationToken)
        where TResult : class
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationDirectory);
        ArgumentNullException.ThrowIfNull(tryFindInstalled);
        ArgumentNullException.ThrowIfNull(stageAndValidateAsync);
        ArgumentNullException.ThrowIfNull(resolveInstalled);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(publishRetryBudget, TimeSpan.Zero);
        ArgumentNullException.ThrowIfNull(timeProvider);

        var fullDestination = Path.GetFullPath(destinationDirectory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var (parentDirectory, directoryName) = NormalizeDestination(fullDestination);

        if (tryFindInstalled(fullDestination) is { } fastExisting)
        {
            return fastExisting;
        }

        using var inProcessLease = await AcquireInProcessLockAsync(fullDestination, cancellationToken)
            .ConfigureAwait(false);

        Directory.CreateDirectory(parentDirectory);

        var lockPath = Path.Combine(parentDirectory, $".{directoryName}.lock");
        using var fileLock = await AcquireFileLockAsync(lockPath, timeProvider, onLockWait, cancellationToken)
            .ConfigureAwait(false);

        // Recheck under both in-process and cross-process locks so concurrent installers reuse
        // the freshly committed payload instead of redownloading or overwriting it.
        if (tryFindInstalled(fullDestination) is { } lockedExisting)
        {
            return lockedExisting;
        }

        var stagingDirectory = Path.Combine(
            parentDirectory,
            $".{directoryName}.stage-{Guid.NewGuid():N}");

        Directory.CreateDirectory(stagingDirectory);

        try
        {
            var context = new PayloadStagingContext(stagingDirectory);
            var assets = await stageAndValidateAsync(context, cancellationToken).ConfigureAwait(false);
            ArgumentNullException.ThrowIfNull(assets);

            // Write provenance inside staging before commit so the published payload is complete
            // the instant it appears at its final path.
            await PayloadRecord.WriteAsync(stagingDirectory, assets, cancellationToken).ConfigureAwait(false);

            await PayloadStaging.PublishAsync(
                stagingDirectory,
                fullDestination,
                publishRetryBudget,
                timeProvider,
                onPublishRetry,
                moveDirectory,
                cancellationToken).ConfigureAwait(false);

            return resolveInstalled(fullDestination);
        }
        finally
        {
            PayloadStaging.Discard(stagingDirectory);
        }
    }

    private static (string ParentDirectory, string DirectoryName) NormalizeDestination(string destinationDirectory)
    {
        var full = Path.GetFullPath(destinationDirectory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var parent = Path.GetDirectoryName(full);
        var name = Path.GetFileName(full);

        if (string.IsNullOrWhiteSpace(parent) || string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException(
                $"Destination '{destinationDirectory}' must have a parent directory and folder name.",
                nameof(destinationDirectory));
        }

        return (parent, name);
    }

    private static async ValueTask<InProcessLockLease> AcquireInProcessLockAsync(
        string key,
        CancellationToken cancellationToken)
    {
        RefCountedLock entry;
        lock (InProcessLockTableGate)
        {
            if (!InProcessLocks.TryGetValue(key, out entry!))
            {
                entry = new RefCountedLock();
                InProcessLocks[key] = entry;
            }

            entry.RefCount++;
        }

        try
        {
            await entry.Semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
            return new InProcessLockLease(key, entry);
        }
        catch
        {
            ReleaseInProcessReference(key, entry);
            throw;
        }
    }

    private static void ReleaseInProcessReference(string key, RefCountedLock entry)
    {
        var dispose = false;
        lock (InProcessLockTableGate)
        {
            entry.RefCount--;
            if (entry.RefCount == 0)
            {
                InProcessLocks.Remove(key);
                dispose = true;
            }
        }

        if (dispose)
        {
            entry.Semaphore.Dispose();
        }
    }

    private static async ValueTask<FileStream> AcquireFileLockAsync(
        string lockPath,
        TimeProvider timeProvider,
        Action<int>? onLockWait,
        CancellationToken cancellationToken)
    {
        var attempt = 0;

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();

            try
            {
                // Do not use FileOptions.DeleteOnClose: unlinking a lock file while closing lets
                // another process create a distinct inode on Unix or hit STATUS_DELETE_PENDING on
                // Windows.
                return new FileStream(
                    lockPath,
                    FileMode.OpenOrCreate,
                    FileAccess.ReadWrite,
                    FileShare.None);
            }
            catch (IOException)
            {
            }

            var delay = LockBackoff[Math.Min(attempt, LockBackoff.Length - 1)];
            attempt++;

            var waitTask = Task.Delay(delay, timeProvider, cancellationToken);
            onLockWait?.Invoke(attempt);
            await waitTask.ConfigureAwait(false);
        }
    }

    private sealed class RefCountedLock
    {
        public SemaphoreSlim Semaphore { get; } = new(1, 1);

        public int RefCount { get; set; }
    }

    private sealed class InProcessLockLease(string key, RefCountedLock entry) : IDisposable
    {
        private RefCountedLock? _entry = entry;

        public void Dispose()
        {
            var leased = Interlocked.Exchange(ref _entry, null);
            if (leased is null)
            {
                return;
            }

            leased.Semaphore.Release();
            ReleaseInProcessReference(key, leased);
        }
    }
}
