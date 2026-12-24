// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Collections.Frozen;

namespace Rodel.Inference.Markdown;

/// <summary>
/// Recognizes raw HTML — inline tags/comments (CommonMark 6.6) and the seven HTML-block start conditions
/// (CommonMark 4.6). A terminal cannot render HTML, so raw HTML is recognized <em>only</em> so it
/// does not corrupt the surrounding Markdown parse; the source is carried verbatim and shown as literal text.
/// </summary>
internal static class HtmlScanner
{
    // The block tag names that begin an HTML block of type 6 (CommonMark 4.6, spec 0.31.2 — includes "search").
    private static readonly FrozenSet<string> Type6Tags = new[]
    {
        "address", "article", "aside", "base", "basefont", "blockquote", "body", "caption", "center", "col",
        "colgroup", "dd", "details", "dialog", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure",
        "footer", "form", "frame", "frameset", "h1", "h2", "h3", "h4", "h5", "h6", "head", "header", "hr", "html",
        "iframe", "legend", "li", "link", "main", "menu", "menuitem", "nav", "noframes", "ol", "optgroup", "option",
        "p", "param", "search", "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead", "title", "tr",
        "track", "ul",
    }.ToFrozenSet(StringComparer.Ordinal);

    // ---- Inline raw HTML (CommonMark 6.6) -----------------------------------------------------------------------

    /// <summary>
    /// If <paramref name="text"/> at <paramref name="start"/> (which must be a '&lt;') begins a valid inline HTML
    /// construct — an open or closing tag, a comment, a processing instruction, a declaration, or a CDATA section —
    /// returns its length in characters; otherwise 0.
    /// </summary>
    internal static int MatchInlineHtml(string text, int start, ref byte eofMask)
    {
        if (start >= text.Length || text[start] != '<')
        {
            return 0;
        }

        if (TryMatchComment(text, start, ref eofMask, out var len)
            || TryMatchProcessingInstruction(text, start, ref eofMask, out len)
            || TryMatchCData(text, start, ref eofMask, out len)
            || TryMatchDeclaration(text, start, ref eofMask, out len)
            || TryMatchOpenTag(text, start, ref eofMask, out len)
            || TryMatchCloseTag(text, start, out len))
        {
            return len;
        }

        return 0;
    }

    // ---- HTML blocks (CommonMark 4.6) ---------------------------------------------------------------------------

    /// <summary>
    /// Returns the HTML-block type (1..7) the line starts, or 0 if it starts none. A type-7 block (a bare complete tag)
    /// cannot interrupt a paragraph, so callers testing a paragraph-interrupting start pass
    /// <paramref name="interruptingParagraph"/> = true to exclude it.
    /// </summary>
    internal static int MatchBlockStart(string line, bool interruptingParagraph)
    {
        // Up to three leading spaces are allowed before the '<'; a fourth column makes the line indented code.
        var i = 0;
        var col = 0;
        while (i < line.Length && col < 4)
        {
            if (line[i] == ' ')
            {
                col++;
                i++;
            }
            else if (line[i] == '\t')
            {
                col += 4;
                i++;
            }
            else
            {
                break;
            }
        }

        if (col >= 4)
        {
            return 0;
        }

        var s = line.AsSpan(i);
        if (s.Length < 1 || s[0] != '<')
        {
            return 0;
        }

        if (StartsWithRawTag(s, "script") || StartsWithRawTag(s, "pre") || StartsWithRawTag(s, "style") || StartsWithRawTag(s, "textarea"))
        {
            return 1;
        }

        if (s.StartsWith("<!--", StringComparison.Ordinal))
        {
            return 2;
        }

        if (s.StartsWith("<?", StringComparison.Ordinal))
        {
            return 3;
        }

        if (s.StartsWith("<![CDATA[", StringComparison.Ordinal))
        {
            return 5;
        }

        if (s.Length >= 3 && s[1] == '!' && char.IsAsciiLetter(s[2]))
        {
            return 4;
        }

        if (MatchType6(s))
        {
            return 6;
        }

        if (!interruptingParagraph && MatchType7(s))
        {
            return 7;
        }

        return 0;
    }

    /// <summary>Whether a content line closes an HTML block of type 1..5 (types 6 and 7 end at a blank line instead).</summary>
    internal static bool ClosesBlock(int type, string line) => type switch
    {
        1 => ContainsAnyOrdinalCi(line, "</script>", "</pre>", "</style>", "</textarea>"),
        2 => line.Contains("-->", StringComparison.Ordinal),
        3 => line.Contains("?>", StringComparison.Ordinal),
        4 => line.Contains('>', StringComparison.Ordinal),
        5 => line.Contains("]]>", StringComparison.Ordinal),
        _ => false,
    };

    // ---- Tag matchers (shared by inline HTML and block type 7) --------------------------------------------------

    private const byte NoCommentCloseBit = 1;
    private const byte NoPiCloseBit = 2;
    private const byte NoCDataCloseBit = 4;
    private const byte NoAngleCloseBit = 8;
    private const byte NoDoubleQuoteBit = 16;
    private const byte NoSingleQuoteBit = 32;

    private static bool TryMatchComment(string s, int i, ref byte eofMask, out int len)
    {
        len = 0;
        if (i + 4 > s.Length || s[i] != '<' || s[i + 1] != '!' || s[i + 2] != '-' || s[i + 3] != '-')
        {
            return false;
        }

        var p = i + 4;

        // The 0.31.2 short comment forms "<!-->" and "<!--->".
        if (p < s.Length && s[p] == '>')
        {
            len = p + 1 - i;
            return true;
        }

        if (p + 1 < s.Length && s[p] == '-' && s[p + 1] == '>')
        {
            len = p + 2 - i;
            return true;
        }

        if ((eofMask & NoCommentCloseBit) != 0)
        {
            return false;
        }

        var close = s.IndexOf("-->", p, StringComparison.Ordinal);
        if (close < 0)
        {
            eofMask |= NoCommentCloseBit;
            return false;
        }

        // The comment text must not contain the string "--".
        if (s.AsSpan(p, close - p).Contains("--", StringComparison.Ordinal))
        {
            return false;
        }

        len = close + 3 - i;
        return true;
    }

    private static bool TryMatchProcessingInstruction(string s, int i, ref byte eofMask, out int len)
    {
        len = 0;
        if ((eofMask & NoPiCloseBit) != 0 || i + 2 > s.Length || s[i] != '<' || s[i + 1] != '?')
        {
            return false;
        }

        var close = s.IndexOf("?>", i + 2, StringComparison.Ordinal);
        if (close < 0)
        {
            eofMask |= NoPiCloseBit;
            return false;
        }

        len = close + 2 - i;
        return true;
    }

    private static bool TryMatchCData(string s, int i, ref byte eofMask, out int len)
    {
        len = 0;
        const string open = "<![CDATA[";
        if ((eofMask & NoCDataCloseBit) != 0 || i + open.Length > s.Length || !s.AsSpan(i, open.Length).SequenceEqual(open))
        {
            return false;
        }

        var close = s.IndexOf("]]>", i + open.Length, StringComparison.Ordinal);
        if (close < 0)
        {
            eofMask |= NoCDataCloseBit;
            return false;
        }

        len = close + 3 - i;
        return true;
    }

    private static bool TryMatchDeclaration(string s, int i, ref byte eofMask, out int len)
    {
        len = 0;
        if ((eofMask & NoAngleCloseBit) != 0 || i + 3 > s.Length || s[i] != '<' || s[i + 1] != '!' || !char.IsAsciiLetter(s[i + 2]))
        {
            return false;
        }

        var close = s.IndexOf('>', i + 2);
        if (close < 0)
        {
            eofMask |= NoAngleCloseBit;
            return false;
        }

        len = close + 1 - i;
        return true;
    }

    private static bool TryMatchOpenTag(string s, int i, ref byte eofMask, out int len)
    {
        len = 0;
        if (i + 1 >= s.Length || s[i] != '<' || !char.IsAsciiLetter(s[i + 1]))
        {
            return false;
        }

        var p = i + 1;
        while (p < s.Length && IsTagNameChar(s[p]))
        {
            p++;
        }

        // Attributes: each is preceded by required whitespace.
        while (true)
        {
            var ws = SkipWhitespace(s, p);
            if (ws == p)
            {
                break;
            }

            if (ws >= s.Length || !(char.IsAsciiLetter(s[ws]) || s[ws] is '_' or ':'))
            {
                p = ws;
                break;
            }

            var a = ws + 1;
            while (a < s.Length && (char.IsAsciiLetterOrDigit(s[a]) || s[a] is '_' or '.' or ':' or '-'))
            {
                a++;
            }

            var eq = SkipWhitespace(s, a);
            if (eq < s.Length && s[eq] == '=')
            {
                var valStart = SkipWhitespace(s, eq + 1);
                if (valStart >= s.Length)
                {
                    return false;
                }

                var quote = s[valStart];
                if (quote is '"' or '\'')
                {
                    var quoteBit = quote == '"' ? NoDoubleQuoteBit : NoSingleQuoteBit;
                    if ((eofMask & quoteBit) != 0)
                    {
                        return false;
                    }

                    var vEnd = s.IndexOf(quote, valStart + 1);
                    if (vEnd < 0)
                    {
                        eofMask |= quoteBit;
                        return false;
                    }

                    p = vEnd + 1;
                }
                else
                {
                    var v = valStart;
                    while (v < s.Length && !char.IsWhiteSpace(s[v]) && s[v] is not ('"' or '\'' or '=' or '<' or '>' or '`'))
                    {
                        v++;
                    }

                    if (v == valStart)
                    {
                        return false;
                    }

                    p = v;
                }
            }
            else
            {
                p = a;
            }
        }

        var q = SkipWhitespace(s, p);
        if (q < s.Length && s[q] == '/')
        {
            q++;
        }

        if (q < s.Length && s[q] == '>')
        {
            len = q + 1 - i;
            return true;
        }

        return false;
    }

    private static bool TryMatchCloseTag(string s, int i, out int len)
    {
        len = 0;
        if (i + 2 >= s.Length || s[i] != '<' || s[i + 1] != '/' || !char.IsAsciiLetter(s[i + 2]))
        {
            return false;
        }

        var p = i + 2;
        while (p < s.Length && IsTagNameChar(s[p]))
        {
            p++;
        }

        var q = SkipWhitespace(s, p);
        if (q < s.Length && s[q] == '>')
        {
            len = q + 1 - i;
            return true;
        }

        return false;
    }

    private static bool MatchType6(ReadOnlySpan<char> s)
    {
        var p = 1;
        if (p < s.Length && s[p] == '/')
        {
            p++;
        }

        var nameStart = p;
        while (p < s.Length && IsTagNameChar(s[p]))
        {
            p++;
        }

        if (p == nameStart)
        {
            return false;
        }

        if (!Type6Tags.Contains(s[nameStart..p].ToString().ToLowerInvariant()))
        {
            return false;
        }

        if (p >= s.Length || char.IsWhiteSpace(s[p]) || s[p] == '>')
        {
            return true;
        }

        return s[p] == '/' && p + 1 < s.Length && s[p + 1] == '>';
    }

    private static bool MatchType7(ReadOnlySpan<char> s)
    {
        var str = s.ToString();
        byte eofMask = 0;
        if (!TryMatchOpenTag(str, 0, ref eofMask, out var len) && !TryMatchCloseTag(str, 0, out len))
        {
            return false;
        }

        for (var k = len; k < str.Length; k++)
        {
            if (!char.IsWhiteSpace(str[k]))
            {
                return false;
            }
        }

        return true;
    }

    private static bool StartsWithRawTag(ReadOnlySpan<char> s, string name)
    {
        // "<" + name (case-insensitive), then whitespace, ">", or end of line (CommonMark 4.6 type 1).
        if (s.Length < name.Length + 1 || s[0] != '<')
        {
            return false;
        }

        if (!s.Slice(1, name.Length).Equals(name, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        var after = 1 + name.Length;
        return after >= s.Length || char.IsWhiteSpace(s[after]) || s[after] == '>';
    }

    private static bool ContainsAnyOrdinalCi(string line, params string[] needles)
    {
        foreach (var needle in needles)
        {
            if (line.Contains(needle, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsTagNameChar(char c) => char.IsAsciiLetterOrDigit(c) || c == '-';

    private static int SkipWhitespace(string s, int p)
    {
        while (p < s.Length && char.IsWhiteSpace(s[p]))
        {
            p++;
        }

        return p;
    }
}
