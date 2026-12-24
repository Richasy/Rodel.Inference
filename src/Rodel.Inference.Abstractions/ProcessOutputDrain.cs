// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Text;

namespace Rodel.Inference;

/// <summary>
/// Concurrently drains a child process output stream into a bounded <see cref="DiagnosticTail"/>
/// while isolating per-line observer exceptions and retaining the background drain task.
/// </summary>
internal sealed class ProcessOutputDrain : IAsyncDisposable
{
    private const int ReadBufferChars = 4096;
    private const int DefaultMaxObservedLineChars = 8192;

    private readonly TextReader _reader;
    private readonly Action<string>? _observer;
    private readonly Action<Exception>? _onObserverError;
    private readonly int _maxObservedLineChars;

    internal ProcessOutputDrain(
        TextReader reader,
        DiagnosticTail? tail = null,
        Action<string>? observer = null,
        Action<Exception>? onObserverError = null,
        int maxObservedLineChars = DefaultMaxObservedLineChars)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxObservedLineChars, 0);

        _reader = reader;
        Tail = tail ?? new DiagnosticTail();
        _observer = observer;
        _onObserverError = onObserverError;
        _maxObservedLineChars = maxObservedLineChars;
        Completion = Task.Run(DrainAsync);
    }

    /// <summary>The bounded diagnostic tail fed by this drain.</summary>
    internal DiagnosticTail Tail { get; }

    /// <summary>The retained background drain task; never fire-and-forget.</summary>
    internal Task Completion { get; }

    /// <summary>
    /// Waits up to <paramref name="flushTimeout"/> for the stream to finish flushing, then returns
    /// the bounded diagnostic snippet.
    /// </summary>
    internal async ValueTask<string?> SnapshotAsync(
        TimeSpan flushTimeout,
        TimeProvider? timeProvider = null,
        CancellationToken cancellationToken = default)
    {
        if (!Completion.IsCompleted && flushTimeout > TimeSpan.Zero)
        {
            var provider = timeProvider ?? TimeProvider.System;
            using var delayCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var delay = Task.Delay(flushTimeout, provider, delayCts.Token);
            var completed = await Task.WhenAny(Completion, delay).ConfigureAwait(false);
            if (completed == Completion)
            {
                await delayCts.CancelAsync().ConfigureAwait(false);
            }
            else if (cancellationToken.IsCancellationRequested)
            {
                cancellationToken.ThrowIfCancellationRequested();
            }
        }

        return Tail.Snapshot();
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        try
        {
            await Completion.ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
        }
    }

    private async Task DrainAsync()
    {
        var buffer = ArrayPool<char>.Shared.Rent(ReadBufferChars);
        var lineBuilder = new StringBuilder(256);
        var skippingLine = false;
        var pendingCr = false;

        try
        {
            while (true)
            {
                var read = await _reader.ReadAsync(buffer.AsMemory(0, ReadBufferChars)).ConfigureAwait(false);
                if (read == 0)
                {
                    break;
                }

                for (var i = 0; i < read; i++)
                {
                    var ch = buffer[i];
                    if (pendingCr)
                    {
                        pendingCr = false;
                        if (ch == '\n')
                        {
                            continue;
                        }
                    }

                    if (ch is '\r' or '\n')
                    {
                        pendingCr = ch == '\r';
                        EmitLine(lineBuilder);
                        lineBuilder.Clear();
                        skippingLine = false;
                        continue;
                    }

                    if (skippingLine)
                    {
                        continue;
                    }

                    if (lineBuilder.Length < _maxObservedLineChars)
                    {
                        lineBuilder.Append(ch);
                    }
                    else
                    {
                        skippingLine = true;
                    }
                }
            }

            if (lineBuilder.Length > 0)
            {
                EmitLine(lineBuilder);
            }
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
            // Pipe closed as the child exited or was terminated; flush any partial buffered content.
            if (lineBuilder.Length > 0)
            {
                EmitLine(lineBuilder);
            }
        }
        finally
        {
            ArrayPool<char>.Shared.Return(buffer);
        }
    }

    private void EmitLine(StringBuilder lineBuilder)
    {
        var line = lineBuilder.ToString();
        Tail.Append(line);

        if (_observer is null)
        {
            return;
        }

        try
        {
            _observer(line);
        }
        catch (Exception failure)
        {
            // Observer faults must never abort draining the pipe; an undrained pipe fills the OS
            // buffer and deadlocks the worker process.
            try
            {
                _onObserverError?.Invoke(failure);
            }
            catch (Exception)
            {
            }
        }
    }
}
