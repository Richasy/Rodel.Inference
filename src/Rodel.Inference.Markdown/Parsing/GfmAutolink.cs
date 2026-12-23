// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// Recognizes GFM extended autolinks (extension 6.9) — bare URLs and emails written without the <c>&lt;...&gt;</c>
/// delimiters: <c>www.</c> / <c>http://</c> / <c>https://</c> / <c>ftp://</c> domains and <c>local@domain</c> emails.
/// An extended autolink may only begin at the start of a line, after whitespace, or after one of <c>* _ ~ (</c>. After
/// a valid domain, non-space non-<c>&lt;</c> characters extend the link, then "path validation" trims trailing
/// punctuation, balances a trailing <c>)</c>, and strips a trailing entity-like <c>&amp;name;</c>.
/// </summary>
internal static class GfmAutolink
{
    /// <summary>Whether <paramref name="c"/> is a valid character before an extended autolink (the boundary set).</summary>
    internal static bool IsBoundary(char c) => c == '\0' || char.IsWhiteSpace(c) || c is '*' or '_' or '~' or '(';

    /// <summary>
    /// Tries to match an extended URL autolink (<c>www.</c> / <c>http://</c> / <c>https://</c> / <c>ftp://</c>) at
    /// <paramref name="start"/>. On success returns the matched length and the href (the scheme <c>http://</c> is
    /// prepended for a <c>www.</c> link).
    /// </summary>
    internal static bool TryMatchUrl(string text, int start, out int length, out string href)
    {
        length = 0;
        href = string.Empty;

        int domainStart;
        string scheme;
        if (MatchCi(text, start, "http://"))
        {
            domainStart = start + 7;
            scheme = string.Empty;
        }
        else if (MatchCi(text, start, "https://"))
        {
            domainStart = start + 8;
            scheme = string.Empty;
        }
        else if (MatchCi(text, start, "ftp://"))
        {
            domainStart = start + 6;
            scheme = string.Empty;
        }
        else if (MatchCi(text, start, "www."))
        {
            domainStart = start;
            scheme = "http://";
        }
        else
        {
            return false;
        }

        if (!TryValidateDomain(text, domainStart, out var domainEnd))
        {
            return false;
        }

        // After the domain, zero or more non-space non-'<' characters extend the link.
        var end = domainEnd;
        while (end < text.Length && !char.IsWhiteSpace(text[end]) && text[end] != '<')
        {
            end++;
        }

        end = TrimTrailing(text, start, end);
        if (end <= domainStart)
        {
            return false;
        }

        length = end - start;
        href = string.Concat(scheme, text.AsSpan(start, length));
        return true;
    }

    /// <summary>
    /// Tries to match an extended email autolink around the '@' at <paramref name="at"/> (the local part is scanned
    /// backwards, the domain forwards). On success returns the half-open source range [<paramref name="from"/>,
    /// <paramref name="to"/>).
    /// </summary>
    internal static bool TryMatchEmail(string text, int at, out int from, out int to)
    {
        from = at;
        to = at;

        var localStart = at;
        while (localStart > 0 && IsEmailLocalChar(text[localStart - 1]))
        {
            localStart--;
        }

        if (localStart == at)
        {
            return false;
        }

        if (!IsBoundary(localStart == 0 ? '\0' : text[localStart - 1]))
        {
            return false;
        }

        var i = at + 1;
        var domainStart = i;
        var hasDot = false;
        while (i < text.Length && (char.IsAsciiLetterOrDigit(text[i]) || text[i] is '-' or '_' or '.'))
        {
            if (text[i] == '.')
            {
                hasDot = true;
            }

            i++;
        }

        if (i == domainStart || !hasDot)
        {
            return false;
        }

        // A trailing '.' is excluded; the last character may not then be '-' or '_'.
        var end = i;
        while (end > domainStart && text[end - 1] == '.')
        {
            end--;
        }

        if (end == domainStart || text[end - 1] is '-' or '_')
        {
            return false;
        }

        from = localStart;
        to = end;
        return true;
    }

    private static bool TryValidateDomain(string text, int start, out int end)
    {
        end = start;
        var segments = 0;
        var i = start;
        var lastSegmentEnd = start;
        while (true)
        {
            var segStart = i;
            while (i < text.Length && (char.IsAsciiLetterOrDigit(text[i]) || text[i] is '_' or '-'))
            {
                i++;
            }

            if (i == segStart)
            {
                break;
            }

            segments++;
            lastSegmentEnd = i;

            if (i < text.Length && text[i] == '.')
            {
                i++;
                continue;
            }

            break;
        }

        // A valid domain has at least one period (>= 2 segments) and no underscore in its last two segments.
        if (segments < 2 || LastTwoSegmentsHaveUnderscore(text, start, lastSegmentEnd))
        {
            return false;
        }

        end = lastSegmentEnd;
        return true;
    }

    private static bool SegmentHasUnderscore(string text, int from, int to)
    {
        for (var k = from; k < to; k++)
        {
            if (text[k] == '_')
            {
                return true;
            }
        }

        return false;
    }

    // Re-scans the domain [start, end) and checks the last two dot-separated segments for an underscore.
    private static bool LastTwoSegmentsHaveUnderscore(string text, int start, int end)
    {
        var lastDot = -1;
        var secondLastDot = -1;
        for (var k = start; k < end; k++)
        {
            if (text[k] == '.')
            {
                secondLastDot = lastDot;
                lastDot = k;
            }
        }

        var from = secondLastDot >= 0 ? secondLastDot + 1 : start;
        return SegmentHasUnderscore(text, from, end);
    }

    private static int TrimTrailing(string text, int start, int end)
    {
        var parensCounted = false;
        var open = 0;
        var close = 0;

        while (end > start)
        {
            var c = text[end - 1];
            if (c is '?' or '!' or '.' or ',' or ':' or '*' or '_' or '~')
            {
                end--;
                continue;
            }

            if (c == ')')
            {
                if (!parensCounted)
                {
                    for (var k = start; k < end; k++)
                    {
                        if (text[k] == '(')
                        {
                            open++;
                        }
                        else if (text[k] == ')')
                        {
                            close++;
                        }
                    }

                    parensCounted = true;
                }

                if (close > open)
                {
                    close--;
                    end--;
                    continue;
                }
            }

            if (c == ';')
            {
                var k = end - 2;
                while (k >= start && char.IsAsciiLetterOrDigit(text[k]))
                {
                    k--;
                }

                if (k >= start && text[k] == '&' && k < end - 2)
                {
                    end = k;
                    continue;
                }
            }

            break;
        }

        return end;
    }

    private static bool IsEmailLocalChar(char c) => char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or '_' or '+';

    private static bool MatchCi(string text, int start, string prefix)
    {
        if (start + prefix.Length > text.Length)
        {
            return false;
        }

        return text.AsSpan(start, prefix.Length).Equals(prefix, StringComparison.OrdinalIgnoreCase);
    }
}
