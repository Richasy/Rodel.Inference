// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// Detects a GitHub-flavored alert marker on the first line of a block quote. The strict GitHub rule (and the rule
/// VS Code / GitHub's own renderer follow) is that the line — after the block-quote <c>&gt;</c> marker is stripped — is
/// <em>only</em> <c>[!TYPE]</c>, where <c>TYPE</c> is one of <c>NOTE</c> / <c>TIP</c> / <c>IMPORTANT</c> / <c>WARNING</c>
/// / <c>CAUTION</c> (case-insensitive), with at most leading/trailing whitespace. A line with text after the marker
/// (<c>[!NOTE] hi</c>), an unknown type (<c>[!FOO]</c>), or a non-first-line marker is <b>not</b> an alert — the quote
/// stays a plain block quote. (comrak / markdown-it-github-alerts allow an inline title after the marker; GitHub does
/// not, so this parser follows the strict GitHub boundary.)
/// </summary>
internal static class AlertMarker
{
    /// <summary>
    /// Tries to read a strict GitHub alert marker from a single (block-quote-stripped) line.
    /// </summary>
    /// <param name="line">The line, already stripped of the block-quote <c>&gt;</c> marker.</param>
    /// <param name="severity">The matched alert severity when this returns <see langword="true"/>.</param>
    /// <returns><see langword="true"/> if the whole line is exactly a known <c>[!TYPE]</c> marker.</returns>
    public static bool TryParse(string line, out MarkdownAlertSeverity severity)
    {
        severity = default;

        var i = 0;
        var n = line.Length;

        // Optional leading whitespace (the marker may be indented inside the quote).
        while (i < n && (line[i] == ' ' || line[i] == '\t'))
        {
            i++;
        }

        // The literal "[!".
        if (i + 1 >= n || line[i] != '[' || line[i + 1] != '!')
        {
            return false;
        }

        i += 2;

        // The type name: ASCII letters only (GitHub's five markers are all-letter).
        var nameStart = i;
        while (i < n && IsAsciiLetter(line[i]))
        {
            i++;
        }

        var nameLength = i - nameStart;
        if (nameLength == 0 || i >= n || line[i] != ']')
        {
            return false;
        }

        i++; // the ']'

        // After the marker only trailing whitespace is allowed (a strict, marker-only line). Any other content
        // (an inline title, body text) means this is a plain block quote, not an alert.
        while (i < n)
        {
            if (line[i] != ' ' && line[i] != '\t')
            {
                return false;
            }

            i++;
        }

        return TryMatchType(line.AsSpan(nameStart, nameLength), out severity);
    }

    private static bool TryMatchType(ReadOnlySpan<char> name, out MarkdownAlertSeverity severity)
    {
        // Case-insensitive match against the five known types (ASCII ordinal — the names are all ASCII letters).
        if (name.Equals("NOTE", StringComparison.OrdinalIgnoreCase))
        {
            severity = MarkdownAlertSeverity.Note;
            return true;
        }

        if (name.Equals("TIP", StringComparison.OrdinalIgnoreCase))
        {
            severity = MarkdownAlertSeverity.Tip;
            return true;
        }

        if (name.Equals("IMPORTANT", StringComparison.OrdinalIgnoreCase))
        {
            severity = MarkdownAlertSeverity.Important;
            return true;
        }

        if (name.Equals("WARNING", StringComparison.OrdinalIgnoreCase))
        {
            severity = MarkdownAlertSeverity.Warning;
            return true;
        }

        if (name.Equals("CAUTION", StringComparison.OrdinalIgnoreCase))
        {
            severity = MarkdownAlertSeverity.Caution;
            return true;
        }

        severity = default;
        return false;
    }

    private static bool IsAsciiLetter(char c) => (uint)((c | 0x20) - 'a') <= 'z' - 'a';
}
