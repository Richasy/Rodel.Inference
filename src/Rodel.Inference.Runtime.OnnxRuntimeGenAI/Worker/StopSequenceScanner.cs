// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Withholds text that might be the beginning of a stop sequence, so a stop that spans several token
/// fragments is caught without its prefix leaking to the client.
/// </summary>
/// <remarks>
/// <para>
/// Only a small pending suffix is held back in a reusable <see cref="char"/> buffer: the longest
/// suffix of what has arrived that is a prefix of some stop. Everything before it is safe to emit,
/// because it cannot be part of a stop. Scanning works directly over spans without calling
/// <c>StringBuilder.ToString()</c> per token, and ordinary non-matching tokens with an empty pending
/// buffer return the original fragment without allocating.
/// </para>
/// </remarks>
internal sealed class StopSequenceScanner
{
    private readonly string[] _stops;
    private readonly int _maxStopLength;
    private char[] _buffer;
    private int _length;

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

        _stops = [.. filtered];
        _maxStopLength = max;
        _buffer = _stops.Length > 0 ? new char[Math.Max(64, max * 2)] : [];
    }

    /// <summary>Whether any stop sequence is in effect.</summary>
    public bool HasStops => _stops.Length > 0;

    /// <summary>The result of feeding one token fragment.</summary>
    /// <param name="Emit">Text safe to stream now, possibly empty.</param>
    /// <param name="Stopped">Whether a full stop sequence has now been matched.</param>
    internal readonly record struct StopScan(string Emit, bool Stopped);

    /// <summary>
    /// Adds a token fragment and reports what may be emitted and whether a stop was hit.
    /// </summary>
    public StopScan Add(string piece)
    {
        ArgumentNullException.ThrowIfNull(piece);

        if (_stops.Length == 0 || piece.Length == 0)
        {
            return new StopScan(piece, false);
        }

        // Fast path: nothing previously held back. Scan the incoming piece span directly so ordinary
        // non-matching tokens do not touch the buffer or allocate a new string.
        if (_length == 0)
        {
            var pieceSpan = piece.AsSpan();
            var pieceStop = EarliestStop(pieceSpan);
            if (pieceStop >= 0)
            {
                return new StopScan(pieceStop > 0 ? piece[..pieceStop] : string.Empty, true);
            }

            var pieceHold = LongestStopPrefixSuffix(pieceSpan);
            if (pieceHold == 0)
            {
                return new StopScan(piece, false);
            }

            var pieceEmitLength = piece.Length - pieceHold;
            EnsureCapacity(pieceHold);
            pieceSpan.Slice(pieceEmitLength, pieceHold).CopyTo(_buffer);
            _length = pieceHold;
            return new StopScan(pieceEmitLength > 0 ? piece[..pieceEmitLength] : string.Empty, false);
        }

        EnsureCapacity(_length + piece.Length);
        piece.AsSpan().CopyTo(_buffer.AsSpan(_length));
        _length += piece.Length;

        var span = _buffer.AsSpan(0, _length);
        var earliest = EarliestStop(span);
        if (earliest >= 0)
        {
            var emitBeforeStop = earliest > 0 ? new string(span[..earliest]) : string.Empty;
            _length = 0;
            return new StopScan(emitBeforeStop, true);
        }

        var hold = LongestStopPrefixSuffix(span);
        var emitLength = _length - hold;
        var emit = emitLength > 0 ? new string(span[..emitLength]) : string.Empty;

        if (hold > 0 && emitLength > 0)
        {
            span.Slice(emitLength, hold).CopyTo(_buffer);
        }

        _length = hold;
        return new StopScan(emit, false);
    }

    /// <summary>
    /// Returns any text still withheld, for when generation ended without a stop matching.
    /// </summary>
    public string Flush()
    {
        if (_length == 0)
        {
            return string.Empty;
        }

        var rest = new string(_buffer, 0, _length);
        _length = 0;
        return rest;
    }

    private void EnsureCapacity(int required)
    {
        if (_buffer.Length >= required)
        {
            return;
        }

        var next = Math.Max(required, _buffer.Length * 2);
        Array.Resize(ref _buffer, next);
    }

    private int EarliestStop(ReadOnlySpan<char> text)
    {
        var earliest = -1;

        foreach (var stop in _stops)
        {
            var index = text.IndexOf(stop.AsSpan(), StringComparison.Ordinal);
            if (index >= 0 && (earliest < 0 || index < earliest))
            {
                earliest = index;
            }
        }

        return earliest;
    }

    private int LongestStopPrefixSuffix(ReadOnlySpan<char> text)
    {
        // The longest k for which text's last k characters are the first k of some stop. A full match
        // was already ruled out above, so k is at most one below the longest stop.
        var max = Math.Min(text.Length, _maxStopLength - 1);

        for (var k = max; k > 0; k--)
        {
            var suffix = text.Slice(text.Length - k, k);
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
