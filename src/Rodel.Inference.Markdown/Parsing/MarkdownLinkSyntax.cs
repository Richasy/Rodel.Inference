// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Markdown;

/// <summary>
/// Shared CommonMark link-syntax parsing — a link label (<c>[…]</c>), a destination (<c>&lt;…&gt;</c> or a bare run with
/// balanced parentheses), and a title (<c>"…"</c> / <c>'…'</c> / <c>(…)</c>). Used by BOTH the block-level link
/// reference definition collector (<see cref="LinkReferenceDefinitions"/>) and the inline link parser
/// (<see cref="InlineParser"/>), so the two agree on the grammar. Destinations and titles are returned with backslash
/// escapes and entity references decoded (the CommonMark rule).
/// </summary>
internal static class MarkdownLinkSyntax
{
    internal const int MaxLabelLength = 999;

    /// <summary>
    /// Checks CommonMark §4.7 link-label validity without allocating: length in [1, 999],
    /// at least one non-whitespace character, and no unescaped square brackets.
    /// </summary>
    internal static bool IsValidLinkLabel(ReadOnlySpan<char> span)
    {
        if (span.IsEmpty || span.Length > MaxLabelLength)
        {
            return false;
        }

        var hasNonWhitespace = false;
        for (var i = 0; i < span.Length; i++)
        {
            var c = span[i];
            if (c == '\\' && i + 1 < span.Length)
            {
                hasNonWhitespace = true;
                i++;
                continue;
            }

            if (c is '[' or ']')
            {
                return false;
            }

            if (!char.IsWhiteSpace(c))
            {
                hasNonWhitespace = true;
            }
        }

        return hasNonWhitespace;
    }

    /// <summary>Parses a link label starting at the <c>[</c> at <paramref name="start"/>; no nested unescaped brackets.</summary>
    public static bool TryParseLabel(string text, int start, out string label, out int next)
    {
        label = string.Empty;
        next = start;
        var i = start + 1;
        while (i < text.Length && i - start - 1 <= MaxLabelLength)
        {
            var c = text[i];
            if (c == '\\' && i + 1 < text.Length)
            {
                i += 2;
                continue;
            }

            if (c == '[')
            {
                return false; // an unescaped nested bracket means this is not a label
            }

            if (c == ']')
            {
                label = text[(start + 1)..i];
                next = i + 1;
                return label.Trim().Length > 0;
            }

            i++;
        }

        return false;
    }

    /// <summary>Skips spaces/tabs, then at most one line ending, then spaces/tabs (CommonMark <c>spnl</c>).</summary>
    public static void Spnl(string text, ref int i)
    {
        while (i < text.Length && (text[i] == ' ' || text[i] == '\t'))
        {
            i++;
        }

        if (i < text.Length && text[i] == '\n')
        {
            i++;
            while (i < text.Length && (text[i] == ' ' || text[i] == '\t'))
            {
                i++;
            }
        }
    }

    /// <summary>Parses a link destination at <paramref name="i"/> (angle <c>&lt;…&gt;</c> or a bare run with balanced parens).</summary>
    public static bool TryParseDestination(string text, ref int i, out string destination)
    {
        destination = string.Empty;
        if (i >= text.Length)
        {
            return false;
        }

        if (text[i] == '<')
        {
            var sb = new StringBuilder();
            var j = i + 1;
            while (j < text.Length)
            {
                var c = text[j];
                if (c is '\n' or '<')
                {
                    return false;
                }

                if (c == '\\' && j + 1 < text.Length)
                {
                    sb.Append(c).Append(text[j + 1]);
                    j += 2;
                    continue;
                }

                if (c == '>')
                {
                    destination = DecodeString(sb.ToString());
                    i = j + 1;
                    return true;
                }

                sb.Append(c);
                j++;
            }

            return false;
        }

        var bare = new StringBuilder();
        var depth = 0;
        var k = i;
        while (k < text.Length)
        {
            var c = text[k];
            if (c == '\\' && k + 1 < text.Length)
            {
                bare.Append(c).Append(text[k + 1]);
                k += 2;
                continue;
            }

            if (c <= ' ' || char.IsControl(c))
            {
                break;
            }

            if (c == '(')
            {
                depth++;
            }
            else if (c == ')')
            {
                if (depth == 0)
                {
                    break;
                }

                depth--;
            }

            bare.Append(c);
            k++;
        }

        if (k == i)
        {
            return false;
        }

        destination = DecodeString(bare.ToString());
        i = k;
        return true;
    }

    /// <summary>Parses a link title at <paramref name="i"/> (<c>"…"</c> / <c>'…'</c> / <c>(…)</c>); may span lines, no blank line.</summary>
    public static bool TryParseTitle(string text, ref int i, out string title, out bool reachedEndOfText)
    {
        title = string.Empty;
        reachedEndOfText = false;
        if (i >= text.Length)
        {
            return false;
        }

        var open = text[i];
        if (open != '"' && open != '\'' && open != '(')
        {
            return false;
        }

        var close = open == '(' ? ')' : open;
        var sb = new StringBuilder();
        var j = i + 1;
        while (j < text.Length)
        {
            var c = text[j];
            if (c == '\\' && j + 1 < text.Length)
            {
                sb.Append(c).Append(text[j + 1]);
                j += 2;
                continue;
            }

            if (open == '(' && c == '(')
            {
                return false; // an unescaped nested '(' makes a (…) title invalid
            }

            if (c == close)
            {
                title = DecodeString(sb.ToString());
                i = j + 1;
                return true;
            }

            if (c == '\n' && j + 1 < text.Length && text[j + 1] == '\n')
            {
                return false; // a blank line ends a title's allowed span
            }

            sb.Append(c);
            j++;
        }

        reachedEndOfText = true;
        return false;
    }

    /// <summary>Decodes backslash escapes (of ASCII punctuation) and entity references — the CommonMark destination/title rule.</summary>
    public static string DecodeString(string text)
    {
        if (!text.Contains('\\', StringComparison.Ordinal) && !text.Contains('&', StringComparison.Ordinal))
        {
            return text;
        }

        var sb = new StringBuilder(text.Length);
        for (var i = 0; i < text.Length; i++)
        {
            var c = text[i];
            if (c == '\\' && i + 1 < text.Length && InlineParser.IsAsciiPunctuation(text[i + 1]))
            {
                sb.Append(text[i + 1]);
                i++;
                continue;
            }

            if (c == '&' && InlineParser.TryReadEntity(text, i, out var value, out var after))
            {
                sb.Append(value);
                i = after - 1;
                continue;
            }

            sb.Append(c);
        }

        return sb.ToString();
    }
}
