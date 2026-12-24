// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Markdown;

/// <summary>
/// Parsing helpers for GFM tables (extension 4.10): recognizing a delimiter row (and its per-column alignment) and
/// splitting a row into cells on unescaped pipes. A leading/trailing table-border pipe is stripped; a backslash-escaped
/// pipe (<c>\|</c>) is unescaped to a literal '|' at the table layer (before inline parsing, so it survives inside a
/// code span); any other backslash escape is left verbatim for the inline parser.
/// </summary>
internal static class GfmTables
{
    /// <summary>
    /// If <paramref name="line"/> is a valid GFM delimiter row — it contains a pipe (which disambiguates it from a
    /// setext underline / thematic break) and every cell is <c>:?-+:?</c> — returns true and the per-column alignment.
    /// </summary>
    internal static bool TryParseDelimiterRow(string line, out List<MarkdownTableAlignment> alignments)
    {
        alignments = [];

        // A pipe is required: "foo\n---" is a setext heading, not a one-column table.
        if (!line.Contains('|', StringComparison.Ordinal))
        {
            return false;
        }

        var cells = SplitCells(line);
        if (cells.Count == 0)
        {
            return false;
        }

        foreach (var cell in cells)
        {
            if (!TryParseDelimiterCell(cell, out var align))
            {
                return false;
            }

            alignments.Add(align);
        }

        return true;
    }

    /// <summary>Splits a table row into trimmed cell texts on unescaped pipes, stripping one optional border pipe each side.</summary>
    internal static List<string> SplitCells(string line)
    {
        var s = line.Trim();

        var from = 0;
        var to = s.Length;
        if (from < to && s[from] == '|')
        {
            from++;
        }

        if (to - 1 > from && s[to - 1] == '|' && !IsEscaped(s, to - 1))
        {
            to--;
        }

        var cells = new List<string>();
        var sb = new StringBuilder();
        for (var k = from; k < to; k++)
        {
            var c = s[k];
            if (c == '\\' && k + 1 < to)
            {
                var next = s[k + 1];
                if (next == '|')
                {
                    // GFM table layer: "\|" is a literal pipe in the cell BEFORE inline parsing, so it survives even
                    // inside a code span (where the inline parser would not process the backslash escape).
                    sb.Append('|');
                }
                else
                {
                    // Any other escape (e.g. "\*", or "\\" which leaves the next pipe live) is left for the inline parser.
                    sb.Append(c).Append(next);
                }

                k++;
                continue;
            }

            if (c == '|')
            {
                cells.Add(sb.ToString().Trim());
                sb.Clear();
                continue;
            }

            sb.Append(c);
        }

        cells.Add(sb.ToString().Trim());
        return cells;
    }

    private static bool TryParseDelimiterCell(string cell, out MarkdownTableAlignment align)
    {
        align = MarkdownTableAlignment.None;
        var t = cell.Trim();
        if (t.Length == 0)
        {
            return false;
        }

        var left = t[0] == ':';
        var right = t[^1] == ':';
        var start = left ? 1 : 0;
        var end = right ? t.Length - 1 : t.Length;
        if (end <= start)
        {
            return false;
        }

        for (var k = start; k < end; k++)
        {
            if (t[k] != '-')
            {
                return false;
            }
        }

        align = (left, right) switch
        {
            (true, true) => MarkdownTableAlignment.Center,
            (true, false) => MarkdownTableAlignment.Left,
            (false, true) => MarkdownTableAlignment.Right,
            _ => MarkdownTableAlignment.None,
        };
        return true;
    }

    private static bool IsEscaped(string s, int index)
    {
        var backslashes = 0;
        var k = index - 1;
        while (k >= 0 && s[k] == '\\')
        {
            backslashes++;
            k--;
        }

        return (backslashes & 1) == 1;
    }
}
