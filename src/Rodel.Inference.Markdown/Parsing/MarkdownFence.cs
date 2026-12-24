// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// Shared CommonMark §4.5 fenced code block recognition used by both <see cref="MarkdownParser"/>
/// and streaming block accumulation so opening and closing rules can never drift.
/// </summary>
internal static class MarkdownFence
{
    /// <summary>
    /// Recognizes a CommonMark opening code fence: at most 3 leading spaces, 3+ <c>`</c> or
    /// <c>~</c> characters, and (for backtick fences) an info string containing no backticks.
    /// </summary>
    internal static bool TryParseStart(
        ReadOnlySpan<char> line,
        out char fenceChar,
        out int fenceLength,
        out ReadOnlySpan<char> info,
        out int indent)
    {
        fenceChar = '\0';
        fenceLength = 0;
        info = default;

        var start = LeadingSpaces(line, 3);
        indent = start;
        if (start >= line.Length || (line[start] != '`' && line[start] != '~'))
        {
            return false;
        }

        fenceChar = line[start];
        var j = start;
        while (j < line.Length && line[j] == fenceChar)
        {
            j++;
        }

        fenceLength = j - start;
        if (fenceLength < 3)
        {
            return false;
        }

        var trimmedInfo = line[j..].Trim();

        // A backtick info string may not itself contain a backtick (it would be ambiguous with a code span).
        if (fenceChar == '`' && trimmedInfo.Contains('`'))
        {
            return false;
        }

        info = trimmedInfo;
        return true;
    }

    /// <summary>
    /// Recognizes a CommonMark closing code fence: at most 3 leading spaces, at least
    /// <paramref name="openLength"/> characters of <paramref name="fenceChar"/>, and only optional
    /// trailing whitespace.
    /// </summary>
    internal static bool IsClose(ReadOnlySpan<char> line, char fenceChar, int openLength)
    {
        var start = LeadingSpaces(line, 3);
        var j = start;
        while (j < line.Length && line[j] == fenceChar)
        {
            j++;
        }

        return j - start >= openLength && line[j..].Trim().IsEmpty;
    }

    private static int LeadingSpaces(ReadOnlySpan<char> line, int maxColumns)
    {
        var i = 0;
        while (i < line.Length && i < maxColumns && line[i] == ' ')
        {
            i++;
        }

        return i;
    }
}
