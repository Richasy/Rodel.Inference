// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Payloads;

/// <summary>
/// Publishes a staged payload directory under its final name.
/// </summary>
/// <remarks>
/// <para>
/// Extraction happens under a <c>.partial</c> name and is renamed once complete, so an interrupted
/// install can never be mistaken for a usable payload. The rename is the step this exists for: it
/// runs immediately after several dozen freshly written, <em>unsigned</em> executables have landed
/// on disk, which is exactly when a security product opens every one of them. Windows refuses to
/// rename a directory whose contents are held open, and the failure surfaces as access being denied
/// to the staging path — the source, not the destination, which reads like a permission problem
/// with the wrong directory.
/// </para>
/// <para>
/// Observed on a real machine while installing <c>b10184-win-cuda-13.3-x64</c>: all 52 files were
/// present and correct, including <c>llama-server.exe</c>, and the move failed anyway. The same
/// install succeeded minutes later with no change but time.
/// </para>
/// <para>
/// So the rename is retried on a bounded ladder rather than attempted once. It is bounded because a
/// directory that is genuinely unwritable must still be reported, and reported before somebody
/// concludes the command has hung.
/// </para>
/// </remarks>
public static class PayloadStaging
{
    /// <summary>The longest a publish will keep retrying before reporting the failure.</summary>
    /// <remarks>
    /// Long enough to outlast a scan of a few hundred megabytes — the largest llama.cpp payload is
    /// over 300 MB — and short enough that a real permission error does not look like a hang.
    /// </remarks>
    public static readonly TimeSpan RetryBudget = TimeSpan.FromSeconds(30);

    private static readonly TimeSpan FirstDelay = TimeSpan.FromMilliseconds(100);
    private static readonly TimeSpan MaximumDelay = TimeSpan.FromSeconds(2);

    /// <summary>
    /// Moves a completed staging directory into place, replacing any previous install.
    /// </summary>
    /// <param name="staging">The directory holding the extracted payload.</param>
    /// <param name="directory">The name it should be published under.</param>
    /// <param name="cancellationToken">Cancels the publish.</param>
    /// <returns>A task that completes when the payload is in place.</returns>
    /// <exception cref="IOException">The payload could not be published within the budget.</exception>
    /// <remarks>
    /// On failure the staging directory is discarded, so the next attempt starts from nothing. The
    /// archive is not kept either way, so leaving it would save no download and would guarantee
    /// that the next run's first act is the delete that just failed.
    /// </remarks>
    public static ValueTask PublishAsync(
        string staging,
        string directory,
        CancellationToken cancellationToken = default) =>
        PublishAsync(
            staging,
            directory,
            RetryBudget,
            TimeProvider.System,
            onRetry: null,
            moveDirectory: null,
            cancellationToken);

    internal static async ValueTask PublishAsync(
        string staging,
        string directory,
        TimeSpan retryBudget,
        TimeProvider timeProvider,
        Action<int>? onRetry,
        Action<string, string>? moveDirectory,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(staging);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(retryBudget, TimeSpan.Zero);
        ArgumentNullException.ThrowIfNull(timeProvider);

        var fullDirectory = Path.GetFullPath(directory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var parentDirectory = Path.GetDirectoryName(fullDirectory)
            ?? throw new ArgumentException($"Destination '{directory}' has no parent directory.", nameof(directory));
        var directoryName = Path.GetFileName(fullDirectory);
        var move = moveDirectory ?? Directory.Move;

        try
        {
            await RetryAsync(
                () => SwapIntoPlace(staging, fullDirectory, parentDirectory, directoryName, move),
                retryBudget,
                timeProvider,
                onRetry,
                cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            Discard(staging);

            throw new IOException(
                $"The payload was downloaded, verified and extracted, but could not be published as "
                + $"'{directoryName}' within {retryBudget.TotalSeconds:0} seconds: "
                + $"{failure.Message} Anti-virus software holding the freshly extracted binaries "
                + "open is the usual cause; the same install normally succeeds on a second attempt.",
                failure);
        }
    }

    /// <summary>
    /// Removes a staging directory, tolerating a failure to do so.
    /// </summary>
    /// <param name="staging">The directory to remove.</param>
    /// <remarks>
    /// Best effort by design. This runs on paths that are already reporting a failure, and throwing
    /// here would replace the reason an install failed with the reason its cleanup did.
    /// </remarks>
    public static void Discard(string staging)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(staging);

        try
        {
            if (Directory.Exists(staging))
            {
                Directory.Delete(staging, recursive: true);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // Left behind. The next install deletes it before staging again, by which time whatever
            // held it open has let go.
        }
    }

    /// <summary>
    /// Clears a staging directory and creates it empty, retrying while it is held open.
    /// </summary>
    /// <param name="staging">The directory to prepare.</param>
    /// <param name="cancellationToken">Cancels the preparation.</param>
    /// <returns>A task that completes when the directory is ready.</returns>
    /// <remarks>
    /// The same race, one run later: a previous install that could not publish leaves a fully
    /// populated staging directory, and the scan that stopped it publishing is what stops this
    /// deleting it.
    /// </remarks>
    public static ValueTask PrepareAsync(
        string staging,
        CancellationToken cancellationToken = default) =>
        PrepareAsync(staging, RetryBudget, TimeProvider.System, onRetry: null, cancellationToken);

    internal static async ValueTask PrepareAsync(
        string staging,
        TimeSpan retryBudget,
        TimeProvider timeProvider,
        Action<int>? onRetry,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(staging);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(retryBudget, TimeSpan.Zero);
        ArgumentNullException.ThrowIfNull(timeProvider);

        await RetryAsync(
            () =>
            {
                if (Directory.Exists(staging))
                {
                    Directory.Delete(staging, recursive: true);
                }

                Directory.CreateDirectory(staging);
            },
            retryBudget,
            timeProvider,
            onRetry,
            cancellationToken).ConfigureAwait(false);
    }

    private static void SwapIntoPlace(
        string staging,
        string fullDirectory,
        string parentDirectory,
        string directoryName,
        Action<string, string> move)
    {
        string? backup = null;
        if (Directory.Exists(fullDirectory))
        {
            backup = Path.Combine(parentDirectory, $".{directoryName}.backup-{Guid.NewGuid():N}");
            move(fullDirectory, backup);
        }

        try
        {
            move(staging, fullDirectory);
        }
        catch
        {
            if (backup is not null && Directory.Exists(backup) && !Directory.Exists(fullDirectory))
            {
                RestoreBackup(backup, fullDirectory, move);
            }

            throw;
        }

        if (backup is not null)
        {
            Discard(backup);
        }
    }

    private static void RestoreBackup(string backup, string fullDirectory, Action<string, string> move)
    {
        try
        {
            move(backup, fullDirectory);
            return;
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }

        try
        {
            if (Directory.Exists(backup) && !Directory.Exists(fullDirectory))
            {
                Directory.Move(backup, fullDirectory);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }

    /// <summary>
    /// Runs a filesystem operation until it succeeds or the budget runs out.
    /// </summary>
    /// <param name="operation">The operation.</param>
    /// <param name="retryBudget">Maximum retry window.</param>
    /// <param name="timeProvider">Clock and timer source.</param>
    /// <param name="onRetry">Optional signal invoked once the retry delay timer is armed.</param>
    /// <param name="cancellationToken">Cancels the retries.</param>
    /// <returns>A task that completes when the operation does.</returns>
    /// <remarks>
    /// Only <see cref="IOException"/> and <see cref="UnauthorizedAccessException"/> are retried:
    /// those are what Windows raises for a handle held elsewhere. Anything else is not a race and
    /// waiting would only delay reporting it.
    /// </remarks>
    private static async ValueTask RetryAsync(
        Action operation,
        TimeSpan retryBudget,
        TimeProvider timeProvider,
        Action<int>? onRetry,
        CancellationToken cancellationToken)
    {
        var deadline = timeProvider.GetUtcNow() + retryBudget;
        var delay = FirstDelay;
        var attempt = 0;

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();

            try
            {
                operation();
                return;
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                if (timeProvider.GetUtcNow() + delay >= deadline)
                {
                    throw;
                }
            }

            attempt++;
            var waitTask = Task.Delay(delay, timeProvider, cancellationToken);
            onRetry?.Invoke(attempt);
            await waitTask.ConfigureAwait(false);

            var next = delay + delay;
            delay = next > MaximumDelay ? MaximumDelay : next;
        }
    }
}
