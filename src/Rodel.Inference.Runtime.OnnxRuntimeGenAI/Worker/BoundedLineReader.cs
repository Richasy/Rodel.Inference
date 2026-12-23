// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Reads newline-delimited frames from a <see cref="TextReader"/> while enforcing a strict character
/// ceiling during accumulation, before any oversized <see cref="string"/> can be materialized.
/// </summary>
internal sealed class BoundedLineReader
{
    private readonly TextReader _reader;
    private readonly int _maxChars;
    private readonly char[] _buffer = new char[4096];
    private readonly StringBuilder _line = new(256);
    private int _bufferPos;
    private int _bufferLen;
    private bool _skipLeadingLf;

    internal BoundedLineReader(TextReader reader, int maxChars = OnnxGenAiFrames.MaxFrameLength)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxChars, 0);

        _reader = reader;
        _maxChars = maxChars;
    }

    internal async ValueTask<string?> ReadLineAsync(CancellationToken cancellationToken = default)
    {
        _line.Clear();

        while (true)
        {
            if (_bufferPos >= _bufferLen)
            {
                _bufferPos = 0;
                _bufferLen = await _reader.ReadAsync(_buffer.AsMemory(), cancellationToken).ConfigureAwait(false);
                if (_bufferLen == 0)
                {
                    return _line.Length > 0 ? TakeLine() : null;
                }
            }

            if (TryConsumeBuffer(out var completed))
            {
                return completed;
            }
        }
    }

    internal string? ReadLine()
    {
        _line.Clear();

        while (true)
        {
            if (_bufferPos >= _bufferLen)
            {
                _bufferPos = 0;
                _bufferLen = _reader.Read(_buffer, 0, _buffer.Length);
                if (_bufferLen == 0)
                {
                    return _line.Length > 0 ? TakeLine() : null;
                }
            }

            if (TryConsumeBuffer(out var completed))
            {
                return completed;
            }
        }
    }

    private bool TryConsumeBuffer(out string completed)
    {
        if (_skipLeadingLf)
        {
            _skipLeadingLf = false;
            if (_buffer[_bufferPos] == '\n')
            {
                _bufferPos++;
                if (_bufferPos >= _bufferLen)
                {
                    completed = string.Empty;
                    return false;
                }
            }
        }

        var start = _bufferPos;
        for (var i = start; i < _bufferLen; i++)
        {
            var ch = _buffer[i];
            if (ch is '\n' or '\r')
            {
                AppendBounded(_buffer.AsSpan(start, i - start));
                _bufferPos = i + 1;
                if (ch == '\r')
                {
                    if (_bufferPos < _bufferLen)
                    {
                        if (_buffer[_bufferPos] == '\n')
                        {
                            _bufferPos++;
                        }
                    }
                    else
                    {
                        _skipLeadingLf = true;
                    }
                }

                completed = TakeLine();
                return true;
            }
        }

        AppendBounded(_buffer.AsSpan(start, _bufferLen - start));
        _bufferPos = _bufferLen;
        completed = string.Empty;
        return false;
    }

    private void AppendBounded(ReadOnlySpan<char> chunk)
    {
        if (chunk.IsEmpty)
        {
            return;
        }

        if ((long)_line.Length + chunk.Length > _maxChars)
        {
            _line.Clear();
            throw new OnnxGenAiProtocolException(
                $"An inbound frame exceeds the {_maxChars} character limit.");
        }

        _line.Append(chunk);
    }

    private string TakeLine()
    {
        var result = _line.ToString();
        _line.Clear();
        return result;
    }
}
