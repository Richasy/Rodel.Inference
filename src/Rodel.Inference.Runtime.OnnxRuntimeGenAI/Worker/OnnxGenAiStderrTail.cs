// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.IO;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Drains a worker's standard error for the worker's whole life, keeping only a bounded tail.
/// </summary>
/// <remarks>
/// <para>
/// <b>Bounded, owned, and always observed.</b> A worker can write to standard error for as long as
/// it runs; reading it into an unbounded buffer grows without limit, and not reading it at all lets
/// the pipe fill and deadlock the child. So the drain runs for the worker's lifetime and retains
/// only the last few lines — enough for a failure snippet, never the whole log.
/// </para>
/// <para>
/// The drain task is not fire-and-forget. It is held here and awaited on <see cref="DisposeAsync"/>,
/// so it is never an unobserved task, and disposal happens after the process has been killed — which
/// closes the stream, ends the read, and completes the task without a deadlock.
/// </para>
/// </remarks>
internal sealed class OnnxGenAiStderrTail : IAsyncDisposable
{
    /// <summary>How many trailing lines are kept.</summary>
    private const int MaxLines = 24;

    /// <summary>How many characters of any one line are kept.</summary>
    private const int MaxLineLength = 512;

    /// <summary>The largest snippet returned to a caller.</summary>
    private const int MaxSnippet = 400;

    private readonly TextReader _reader;
    private readonly Task _drain;
    private readonly Lock _gate = new();
    private readonly Queue<string> _lines = new();

    /// <summary>Starts draining a reader in the background.</summary>
    /// <param name="reader">The worker's standard error reader.</param>
    public OnnxGenAiStderrTail(TextReader reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        _reader = reader;
        _drain = Task.Run(DrainAsync);
    }

    private async Task DrainAsync()
    {
        try
        {
            string? line;
            while ((line = await _reader.ReadLineAsync().ConfigureAwait(false)) is not null)
            {
                if (line.Length > MaxLineLength)
                {
                    line = line[..MaxLineLength];
                }

                lock (_gate)
                {
                    _lines.Enqueue(line);
                    while (_lines.Count > MaxLines)
                    {
                        _lines.Dequeue();
                    }
                }
            }
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
            // The stream closed under the read, which is how a killed or exited worker ends its
            // error stream. There is nothing to report; the tail holds whatever arrived first.
        }
    }

    /// <summary>
    /// Waits briefly for the worker to finish writing, then returns a bounded tail of its output.
    /// </summary>
    /// <param name="cancellationToken">Cancels the wait.</param>
    /// <returns>A one-line snippet, or null when nothing was written.</returns>
    /// <remarks>
    /// A worker that died without a frame has usually said why on the error stream, but the write and
    /// the parent's read race, so the drain is given a bounded moment to flush. Bounded so a
    /// still-running worker cannot stall the caller.
    /// </remarks>
    public async ValueTask<string?> SnapshotAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            await Task.WhenAny(_drain, Task.Delay(TimeSpan.FromSeconds(2), cancellationToken)).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }

        return Snapshot();
    }

    /// <summary>Returns the current bounded tail without waiting.</summary>
    /// <returns>A one-line snippet, or null when nothing has been captured.</returns>
    public string? Snapshot()
    {
        string text;
        lock (_gate)
        {
            if (_lines.Count == 0)
            {
                return null;
            }

            text = string.Join(' ', _lines);
        }

        text = text.ReplaceLineEndings(" ").Trim();
        return text.Length == 0
            ? null
            : text.Length <= MaxSnippet ? text : text[..MaxSnippet] + "…";
    }

    /// <summary>Awaits the drain so it is observed, never abandoned.</summary>
    /// <returns>A task that completes when the drain has ended.</returns>
    /// <remarks>
    /// Call only after the process has been killed or has exited, so the read has ended and this does
    /// not wait on a live worker.
    /// </remarks>
    public async ValueTask DisposeAsync()
    {
        try
        {
            await _drain.ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
        }
    }
}
