// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Thread-safe bounded ring buffer capturing the trailing diagnostic output of a worker process.
/// </summary>
/// <remarks>
/// Bounds both retained line count and total character footprint so a noisy or looping child
/// process cannot cause unbounded memory growth, while <see cref="Snapshot()"/> remains strictly
/// non-blocking.
/// </remarks>
internal sealed class DiagnosticTail
{
    internal const int DefaultMaxLines = 24;
    internal const int DefaultMaxLineChars = 512;
    internal const int DefaultMaxTotalChars = 4096;
    internal const int DefaultMaxSnippetChars = 400;

    private readonly int _maxLines;
    private readonly int _maxLineChars;
    private readonly int _maxTotalChars;
    private readonly int _maxSnippetChars;
    private readonly Lock _gate = new();
    private readonly Queue<string> _lines = new();
    private int _totalChars;

    internal DiagnosticTail(
        int maxLines = DefaultMaxLines,
        int maxLineChars = DefaultMaxLineChars,
        int maxTotalChars = DefaultMaxTotalChars,
        int maxSnippetChars = DefaultMaxSnippetChars)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxLines, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxLineChars, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxTotalChars, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxSnippetChars, 0);

        _maxLines = maxLines;
        _maxLineChars = Math.Min(maxLineChars, maxTotalChars);
        _maxTotalChars = maxTotalChars;
        _maxSnippetChars = maxSnippetChars;
    }

    internal int MaxLines => _maxLines;

    internal int MaxLineChars => _maxLineChars;

    internal int MaxTotalChars => _maxTotalChars;

    internal int LineCount
    {
        get
        {
            lock (_gate)
            {
                return _lines.Count;
            }
        }
    }

    internal int TotalChars
    {
        get
        {
            lock (_gate)
            {
                return _totalChars;
            }
        }
    }

    internal void Append(string? line)
    {
        if (string.IsNullOrEmpty(line))
        {
            return;
        }

        var bounded = line.Length > _maxLineChars ? line[.._maxLineChars] : line;

        lock (_gate)
        {
            _lines.Enqueue(bounded);
            _totalChars += bounded.Length;

            while (_lines.Count > _maxLines || (_totalChars > _maxTotalChars && _lines.Count > 1))
            {
                var evicted = _lines.Dequeue();
                _totalChars -= evicted.Length;
            }
        }
    }

    /// <summary>Returns the current bounded tail as a single-line snippet without waiting.</summary>
    internal string? Snapshot() => Snapshot(_maxSnippetChars);

    /// <summary>Returns the current bounded tail capped to <paramref name="maxChars"/> without waiting.</summary>
    internal string? Snapshot(int maxChars)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxChars, 0);

        string joined;
        lock (_gate)
        {
            if (_lines.Count == 0)
            {
                return null;
            }

            joined = string.Join(' ', _lines);
        }

        var normalized = joined.ReplaceLineEndings(" ").Trim();
        if (normalized.Length == 0)
        {
            return null;
        }

        return normalized.Length <= maxChars ? normalized : normalized[..maxChars] + "…";
    }

    /// <summary>Returns a point-in-time copy of the retained lines without blocking readers.</summary>
    internal IReadOnlyList<string> SnapshotLines()
    {
        lock (_gate)
        {
            return _lines.Count == 0 ? [] : [.. _lines];
        }
    }
}
