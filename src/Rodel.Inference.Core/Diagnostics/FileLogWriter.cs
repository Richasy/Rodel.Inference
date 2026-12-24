// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Core;

/// <summary>How the rolling file log behaves.</summary>
/// <remarks>
/// Both caps exist because an uncapped log is a disk-space incident waiting to happen. ollama rolls
/// only when the server restarts — its own source carries the note
/// <c>// TODO consider rotation based on size or time, not just every server invocation</c>
/// (<c>app/server/server.go</c>) — so a daemon that stays up for a month has one arbitrarily large
/// file. llama.cpp truncates on every start instead (<c>common/log.cpp</c>), which loses the
/// evidence from the run that just crashed.
/// </remarks>
public sealed record FileLogOptions
{
    /// <summary>The current log file.</summary>
    public required string Path { get; init; }

    /// <summary>Size at which the current file is rolled.</summary>
    public long MaxBytes { get; init; } = 8 * 1024 * 1024;

    /// <summary>How many rolled generations to keep, beyond the current file.</summary>
    public int MaxGenerations { get; init; } = 5;

    /// <summary>The lowest level written to the file.</summary>
    public LogLevel MinimumLevel { get; init; } = LogLevel.Information;
}

/// <summary>
/// Writes log lines to a size-capped file, keeping a bounded number of older generations.
/// </summary>
/// <remarks>
/// <para>
/// Writes are synchronous and flushed, under a lock. A background drain would be faster and would
/// lose the last lines before a crash — which is the one moment the file exists for.
/// </para>
/// <para>
/// A failure to write is swallowed. Diagnostics that can take the process down are worse than no
/// diagnostics: ollama <see href="https://github.com/ollama/ollama/issues/2147">#2147</see> is a
/// daemon that crash-looped 151 times because a directory could not be created.
/// </para>
/// </remarks>
public sealed class FileLogWriter : IDisposable
{
    private readonly Lock _gate = new();
    private readonly FileLogOptions _options;
    private FileStream? _stream;
    private bool _disposed;

    /// <summary>Opens, or reopens, the log file.</summary>
    /// <param name="options">Where to write and how much to keep.</param>
    public FileLogWriter(FileLogOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _options = options;

        Failure = Open();
    }

    /// <summary>Why the log file could not be opened, or null when it was.</summary>
    /// <remarks>
    /// Reported rather than thrown, and read back by <c>rin doctor</c>. A logging channel that fails
    /// silently is indistinguishable from one that has nothing to say — which is why this is
    /// refreshed on every reopen and not only on the first. A roll that cannot reopen the file stops
    /// every subsequent write, and reporting the *first* open forever would have <c>doctor</c> call
    /// the log healthy while nothing had reached it since the last rotation.
    /// </remarks>
    public string? Failure { get; private set; }

    /// <summary>The file being written.</summary>
    public string Path => _options.Path;

    /// <summary>Appends one already-formatted line.</summary>
    /// <param name="line">The line, without a trailing newline.</param>
    public void Write(string line)
    {
        ArgumentNullException.ThrowIfNull(line);

        lock (_gate)
        {
            if (_disposed || _stream is null)
            {
                return;
            }

            try
            {
                var bytes = Encoding.UTF8.GetBytes(line + Environment.NewLine);
                _stream.Write(bytes);
                _stream.Flush();

                if (_stream.Length >= _options.MaxBytes)
                {
                    Roll();
                }
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                // A full disk or a revoked permission stops the log, not the daemon.
                _stream.Dispose();
                _stream = null;
            }
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _stream?.Dispose();
            _stream = null;
        }
    }

    private string? Open()
    {
        try
        {
            var directory = System.IO.Path.GetDirectoryName(_options.Path);
            if (directory is { Length: > 0 })
            {
                Directory.CreateDirectory(directory);
            }

            // Shared for reading so the file can be tailed, and by other writers so a second host
            // on the same path degrades to interleaving rather than to an exception.
            _stream = new FileStream(
                _options.Path,
                FileMode.Append,
                FileAccess.Write,
                FileShare.ReadWrite);

            return null;
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException
            or ArgumentException or NotSupportedException)
        {
            _stream = null;
            return failure.Message;
        }
    }

    private void Roll()
    {
        _stream?.Dispose();
        _stream = null;

        try
        {
            // Oldest first, so nothing is overwritten before it has been shifted along.
            for (var generation = _options.MaxGenerations; generation >= 1; generation--)
            {
                var older = Generation(generation);
                var newer = generation == 1 ? _options.Path : Generation(generation - 1);

                if (!File.Exists(newer))
                {
                    continue;
                }

                if (generation == _options.MaxGenerations)
                {
                    File.Delete(older);
                }

                File.Move(newer, older, overwrite: true);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // A generation that could not be shifted is not a reason to stop logging; the current
            // file is reopened either way and simply keeps growing until the next attempt.
        }

        Failure = Open();
    }

    private string Generation(int index) => string.Create(
        CultureInfo.InvariantCulture,
        $"{_options.Path}.{index}");
}
