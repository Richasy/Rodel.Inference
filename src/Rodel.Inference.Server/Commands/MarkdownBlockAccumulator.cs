// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    private readonly System.Text.StringBuilder _pending = new();
    private bool _inFence;
    private string _fence = string.Empty;

    /// <summary>Gets whether anything is held that has not been released.</summary>
    public bool HasPending => _pending.Length > 0;

    /// <summary>
    /// Adds streamed text and releases every block that has become complete.
    /// </summary>
    /// <param name="text">The delta just received.</param>
    /// <returns>The complete blocks, in order; empty while the current block is still open.</returns>
    public IReadOnlyList<string> Add(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return [];
        }

        _pending.Append(text);
        return Drain();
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
        if (_pending.Length == 0)
        {
            return null;
        }

        var rest = _pending.ToString();
        _pending.Clear();
        _inFence = false;
        _fence = string.Empty;
        return rest.Trim('\n', '\r');
    }

    /// <summary>
    /// Cuts the buffer at every boundary that is currently provable.
    /// </summary>
    /// <remarks>
    /// A blank line ends a block in CommonMark — except inside a fenced code block, where it is
    /// ordinary content. Fence state is therefore tracked across deltas, and the closing fence must
    /// be at least as long as the opening one (CommonMark §4.5).
    /// </remarks>
    private List<string> Drain()
    {
        var blocks = new List<string>();

        while (true)
        {
            var content = _pending.ToString();
            var cut = FindBoundary(content);
            if (cut < 0)
            {
                break;
            }

            var block = content[..cut].Trim('\n', '\r');
            if (block.Length > 0)
            {
                blocks.Add(block);
            }

            _pending.Remove(0, cut);
        }

        return blocks;
    }

    private int FindBoundary(string content)
    {
        var line = 0;

        while (line < content.Length)
        {
            var end = content.IndexOf('\n', line);
            if (end < 0)
            {
                // A trailing partial line: nothing after it is known yet.
                return -1;
            }

            var text = content[line..end].TrimEnd('\r');
            var trimmed = text.TrimStart();

            if (_inFence)
            {
                if (IsClosingFence(trimmed))
                {
                    _inFence = false;
                    _fence = string.Empty;
                    return end + 1;
                }
            }
            else if (OpeningFence(trimmed) is { } opening)
            {
                _inFence = true;
                _fence = opening;
            }
            else if (trimmed.Length == 0 && line > 0)
            {
                return end + 1;
            }

            line = end + 1;
        }

        return -1;
    }

    private static string? OpeningFence(string line)
    {
        var marker = line.Length > 0 && (line[0] == '`' || line[0] == '~') ? line[0] : '\0';
        if (marker == '\0')
        {
            return null;
        }

        var count = 0;
        while (count < line.Length && line[count] == marker)
        {
            count++;
        }

        return count >= 3 ? line[..count] : null;
    }

    private bool IsClosingFence(string line)
    {
        if (_fence.Length == 0 || line.Length < _fence.Length)
        {
            return false;
        }

        var marker = _fence[0];
        var count = 0;
        while (count < line.Length && line[count] == marker)
        {
            count++;
        }

        // A closing fence is only marker characters, and at least as long as the opening one.
        return count >= _fence.Length && line[count..].Trim().Length == 0;
    }
}
