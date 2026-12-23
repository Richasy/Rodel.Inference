// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Flushes the very first non-empty token immediately to preserve TTFT, coalesces subsequent fast
/// bursts within a short bounded window, and flushes deterministically before stop/cancel/usage/terminal.
/// </summary>
internal sealed class OnnxGenAiTokenCoalescer
{
    internal static readonly TimeSpan DefaultWindow = TimeSpan.FromMilliseconds(16);
    internal const int DefaultMaxBufferedChars = 4096;

    private readonly TimeProvider _time;
    private readonly TimeSpan _window;
    private readonly int _maxBufferedChars;
    private readonly Action<string> _emit;
    private readonly StringBuilder _buffer = new(128);
    private bool _emittedFirst;
    private long _lastFlushTimestamp;

    internal OnnxGenAiTokenCoalescer(
        TimeProvider timeProvider,
        TimeSpan window,
        int maxBufferedChars,
        Action<string> emit)
    {
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentOutOfRangeException.ThrowIfLessThan(window, TimeSpan.Zero);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxBufferedChars, 0);
        ArgumentNullException.ThrowIfNull(emit);

        _time = timeProvider;
        _window = window;
        _maxBufferedChars = maxBufferedChars;
        _emit = emit;
    }

    internal void Add(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return;
        }

        if (!_emittedFirst)
        {
            _emittedFirst = true;
            _lastFlushTimestamp = _time.GetTimestamp();
            _emit(text);
            return;
        }

        _buffer.Append(text);
        if (_buffer.Length >= _maxBufferedChars
            || _window == TimeSpan.Zero
            || _time.GetElapsedTime(_lastFlushTimestamp) >= _window)
        {
            Flush();
        }
    }

    internal void Flush()
    {
        if (_buffer.Length == 0)
        {
            return;
        }

        var text = _buffer.ToString();
        _buffer.Clear();
        _emittedFirst = true;
        _lastFlushTimestamp = _time.GetTimestamp();
        _emit(text);
    }
}
