// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Markdown;

namespace Rodel.Inference.Server;

/// <summary>
/// Splits a streaming Markdown answer into blocks that are safe to render.
/// </summary>
/// <remarks>
/// A console cannot revise a line it has already printed, and Markdown is not decidable one token
/// at a time: a fence is not a fence until it closes, and a pipe row is not a table until the
/// delimiter row arrives. Styling tokens as they stream is what ollama
/// <see href="https://github.com/ollama/ollama/pull/6374">#6374</see> tried, and its author
/// withdrew it saying it "breaks wordwrap, and doesn't render multi-line things at all - e.g.
/// tables".
/// <para>
/// So text is held until a block is provably complete and only then rendered. The cost is latency
/// of one block — in practice one paragraph — and the gain is that every construct renders, once,
/// correctly.
/// </para>
/// </remarks>
internal sealed class MarkdownBlockAccumulator
{
    private const int DefaultCapacity = 256;
    private const int CompactionThreshold = 4096;
    private const int ShrinkThreshold = 65536;
    private static readonly string[] EmptyBlocks = [];

    private char[] _buffer = [];
    private int _blockStart;
    private int _scanPos;
    private int _writePos;
    private bool _inFence;
    private char _fenceChar;
    private int _fenceLength;
    private bool _hasNonBlankInBlock;

    /// <summary>Gets whether anything is held that has not been released.</summary>
    public bool HasPending => _writePos > _blockStart;

    /// <summary>
    /// Adds streamed text and releases every block that has become complete.
    /// </summary>
    /// <param name="text">The delta just received.</param>
    /// <returns>The complete blocks, in order; empty while the current block is still open.</returns>
    public IReadOnlyList<string> Add(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return EmptyBlocks;
        }

        EnsureCapacity(text.Length);
        var oldWritePos = _writePos;
        text.CopyTo(_buffer.AsSpan(_writePos));
        _writePos += text.Length;

        List<string>? blocks = null;

        // Invariant: _buffer[_scanPos..oldWritePos) contains no '\n', so any newly completed line
        // must have its terminator at or after oldWritePos. Each completed line is inspected ONCE.
        var searchFrom = oldWritePos;
        while (searchFrom < _writePos)
        {
            var rel = _buffer.AsSpan(searchFrom, _writePos - searchFrom).IndexOf('\n');
            if (rel < 0)
            {
                break;
            }

            var lineEnd = searchFrom + rel;
            var line = _buffer.AsSpan(_scanPos, lineEnd - _scanPos);
            if (line.Length > 0 && line[^1] == '\r')
            {
                line = line[..^1];
            }

            var nextLineStart = lineEnd + 1;

            if (_inFence)
            {
                if (MarkdownFence.IsClose(line, _fenceChar, _fenceLength))
                {
                    _inFence = false;
                    _fenceChar = '\0';
                    _fenceLength = 0;
                    _hasNonBlankInBlock = false;

                    var block = ExtractTrimmed(_blockStart, nextLineStart);
                    if (block.Length > 0)
                    {
                        (blocks ??= []).Add(block);
                    }

                    _blockStart = nextLineStart;
                }
            }
            else if (MarkdownFence.TryParseStart(line, out var fenceChar, out var fenceLength, out _, out _))
            {
                _inFence = true;
                _fenceChar = fenceChar;
                _fenceLength = fenceLength;
                _hasNonBlankInBlock = true;
            }
            else if (line.IsWhiteSpace())
            {
                if (_hasNonBlankInBlock)
                {
                    var block = ExtractTrimmed(_blockStart, _scanPos);
                    if (block.Length > 0)
                    {
                        (blocks ??= []).Add(block);
                    }

                    _hasNonBlankInBlock = false;
                }

                _blockStart = nextLineStart;
            }
            else
            {
                _hasNonBlankInBlock = true;
            }

            _scanPos = nextLineStart;
            searchFrom = nextLineStart;
        }

        CompactIfNeeded();
        return blocks is null ? EmptyBlocks : blocks;
    }

    /// <summary>
    /// Releases whatever is still held, complete or not.
    /// </summary>
    /// <remarks>
    /// Called when generation ends. An answer that stops inside an unclosed fence still has to be
    /// shown: holding it back to protect the formatting would lose the content entirely.
    /// </remarks>
    /// <returns>The remaining text, or null when nothing was held.</returns>
    public string? Flush()
    {
        if (_writePos <= _blockStart)
        {
            Reset();
            return null;
        }

        var rest = ExtractTrimmed(_blockStart, _writePos);
        Reset();
        return rest.Length > 0 ? rest : null;
    }

    private void EnsureCapacity(int additional)
    {
        if (_buffer.Length - _writePos >= additional)
        {
            return;
        }

        var live = _writePos - _blockStart;
        if (_blockStart > 0 && _buffer.Length - live >= additional)
        {
            if (live > 0)
            {
                Array.Copy(_buffer, _blockStart, _buffer, 0, live);
            }

            _scanPos -= _blockStart;
            _writePos = live;
            _blockStart = 0;
            return;
        }

        var needed = checked(live + additional);
        var doubled = _buffer.Length == 0
            ? DefaultCapacity
            : (int)Math.Min((long)_buffer.Length * 2, Array.MaxLength);
        var newCapacity = Math.Max(needed, doubled);
        var next = new char[newCapacity];
        if (live > 0)
        {
            Array.Copy(_buffer, _blockStart, next, 0, live);
        }

        _buffer = next;
        _scanPos -= _blockStart;
        _writePos = live;
        _blockStart = 0;
    }

    private void CompactIfNeeded()
    {
        if (_blockStart == _writePos)
        {
            _blockStart = 0;
            _scanPos = 0;
            _writePos = 0;
            if (_buffer.Length > ShrinkThreshold)
            {
                _buffer = [];
            }

            return;
        }

        if (_blockStart >= CompactionThreshold && _blockStart >= _writePos / 2)
        {
            var live = _writePos - _blockStart;
            Array.Copy(_buffer, _blockStart, _buffer, 0, live);
            _scanPos -= _blockStart;
            _writePos = live;
            _blockStart = 0;
        }
    }

    private void Reset()
    {
        _blockStart = 0;
        _scanPos = 0;
        _writePos = 0;
        _inFence = false;
        _fenceChar = '\0';
        _fenceLength = 0;
        _hasNonBlankInBlock = false;
        if (_buffer.Length > ShrinkThreshold)
        {
            _buffer = [];
        }
    }

    private string ExtractTrimmed(int start, int end)
    {
        while (start < end && (_buffer[start] == '\n' || _buffer[start] == '\r'))
        {
            start++;
        }

        while (end > start && (_buffer[end - 1] == '\n' || _buffer[end - 1] == '\r'))
        {
            end--;
        }

        return start < end ? new string(_buffer, start, end - start) : string.Empty;
    }
}
