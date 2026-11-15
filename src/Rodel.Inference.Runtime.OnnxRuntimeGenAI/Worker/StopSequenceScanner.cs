// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Withholds text that might be the beginning of a stop sequence, so a stop that spans several token
/// fragments is caught without its prefix leaking to the client.
/// </summary>
/// <remarks>
/// <para>
/// <b>Bounded, and never a scan of the whole output.</b> The naive approach appends every token to
/// the full generated string and searches all of it for a stop on each token — quadratic in the
/// output length, and worse, it emits everything up to the current end, so the leading fragments of
/// a stop that has not fully arrived yet are streamed to the client before the match completes. A
/// stop of <c>"STOP"</c> arriving as <c>"ST"</c> then <c>"OP"</c> leaks <c>"ST"</c>.
/// </para>
/// <para>
/// Instead only a small pending suffix is held back: the longest suffix of what has arrived that is
/// a prefix of some stop. Everything before it is safe to emit, because it cannot be part of a stop.
/// When a full stop appears the text before it is emitted and the match is reported; the pending
/// buffer is therefore never longer than the longest stop, so both the memory and the per-token work
/// are bounded by the stops, not by the output.
/// </para>
/// </remarks>
internal sealed class StopSequenceScanner
{
    private readonly List<string> _stops;
    private readonly int _maxStopLength;
    private readonly StringBuilder _pending = new();

    /// <summary>Builds a scanner over the caller's stop sequences.</summary>
    /// <param name="stops">The stop sequences; empty and null entries are ignored.</param>
    public StopSequenceScanner(IReadOnlyList<string>? stops)
    {
        var filtered = new List<string>();
        var max = 0;

        foreach (var stop in stops ?? [])
        {
            if (!string.IsNullOrEmpty(stop))
            {
                filtered.Add(stop);
                max = Math.Max(max, stop.Length);
            }
        }

        _stops = filtered;
        _maxStopLength = max;
    }

    /// <summary>Whether any stop sequence is in effect.</summary>
    public bool HasStops => _stops.Count > 0;

    /// <summary>The result of feeding one token fragment.</summary>
    /// <param name="Emit">Text safe to stream now, possibly empty.</param>
    /// <param name="Stopped">Whether a full stop sequence has now been matched.</param>
    internal readonly record struct StopScan(string Emit, bool Stopped);

    /// <summary>
    /// Adds a token fragment and reports what may be emitted and whether a stop was hit.
    /// </summary>
    /// <param name="piece">The newly decoded fragment.</param>
    /// <returns>The safe-to-emit text and whether generation should stop.</returns>
    public StopScan Add(string piece)
    {
        ArgumentNullException.ThrowIfNull(piece);

        if (_stops.Count == 0)
        {
            return new StopScan(piece, false);
        }

        _pending.Append(piece);
        var text = _pending.ToString();

        var earliest = EarliestStop(text);
        if (earliest >= 0)
        {
            // Emit up to the match and discard the rest: text at or after the stop is not part of the
            // answer.
            _pending.Clear();
            return new StopScan(text[..earliest], true);
        }

        // Hold back the longest suffix that could still become a stop; emit everything before it.
        var hold = LongestStopPrefixSuffix(text);
        var emitLength = text.Length - hold;

        _pending.Clear();
        _pending.Append(text, emitLength, hold);

        return new StopScan(emitLength > 0 ? text[..emitLength] : string.Empty, false);
    }

    /// <summary>
    /// Returns any text still withheld, for when generation ended without a stop matching.
    /// </summary>
    /// <returns>The remaining pending text, possibly empty.</returns>
    public string Flush()
    {
        var rest = _pending.ToString();
        _pending.Clear();
        return rest;
    }

    private int EarliestStop(string text)
    {
        var earliest = -1;

        foreach (var stop in _stops)
        {
            var index = text.IndexOf(stop, StringComparison.Ordinal);
            if (index >= 0 && (earliest < 0 || index < earliest))
            {
                earliest = index;
            }
        }

        return earliest;
    }

    private int LongestStopPrefixSuffix(string text)
    {
        // The longest k for which text's last k characters are the first k of some stop. A full match
        // was already ruled out above, so k is at most one below the longest stop.
        var max = Math.Min(text.Length, _maxStopLength - 1);

        for (var k = max; k > 0; k--)
        {
            var suffix = text.AsSpan(text.Length - k, k);
            foreach (var stop in _stops)
            {
                if (stop.Length >= k && suffix.SequenceEqual(stop.AsSpan(0, k)))
                {
                    return k;
                }
            }
        }

        return 0;
    }
}
