namespace Rodel.Inference.Server;

/// <summary>What a run of characters in a code block is.</summary>
internal enum CodeTokenKind
{
    /// <summary>Anything not recognised as one of the categories below.</summary>
    Plain,

    /// <summary>A word from the language's reserved list.</summary>
    Keyword,

    /// <summary>A quoted literal, including its delimiters.</summary>
    String,

    /// <summary>A numeric literal.</summary>
    Number,

    /// <summary>A line or block comment, including its markers.</summary>
    Comment,
}

/// <summary>One run of characters, as an offset into the source rather than a copy of it.</summary>
/// <param name="Start">Offset of the first character.</param>
/// <param name="Length">Number of characters.</param>
/// <param name="Kind">What the run is.</param>
internal readonly record struct CodeToken(int Start, int Length, CodeTokenKind Kind);

/// <summary>How one language spells its comments, strings and reserved words.</summary>
/// <param name="Keywords">The reserved words, matched whole.</param>
/// <param name="LineComments">Markers that comment out the rest of the line.</param>
/// <param name="BlockComments">Delimiter pairs that comment out everything between them.</param>
/// <param name="Strings">
/// Delimiter pairs for literals, longest first — a triple quote has to be tried before a single one
/// or a Python docstring is read as an empty string followed by code.
/// </param>
/// <param name="EscapeWithBackslash">Whether a backslash escapes the next character inside a literal.</param>
internal sealed record CodeSyntax(
    IReadOnlySet<string> Keywords,
    IReadOnlyList<string> LineComments,
    IReadOnlyList<(string Open, string Close)> BlockComments,
    IReadOnlyList<(string Open, string Close)> Strings,
    bool EscapeWithBackslash);

/// <summary>
/// Splits source code into comments, strings, numbers and keywords.
/// </summary>
/// <remarks>
/// <para>
/// Hand-written because nothing off the shelf fits. Measured against the constraint that this
/// executable publishes with NativeAOT: TextMateSharp needs a native Onigwrap library beside it,
/// Roslyn is not AOT-safe and costs about 13 MB for one language, a tree-sitter binding needs
/// native grammars, and ColorCode emits HTML with no token API. Spectre.Console has no highlighting
/// of its own.
/// </para>
/// <para>
/// Four categories, not a grammar. Comments, strings, numbers and reserved words carry nearly all
/// of the legibility; operators, type names and call sites cost a real parser per language and add
/// little on a terminal. An unrecognised language is left uncoloured rather than guessed at, which
/// is what <c>rich</c> does when Pygments has no lexer.
/// </para>
/// </remarks>
internal static class CodeSyntaxScanner
{
    /// <summary>
    /// Splits code into contiguous runs covering every character exactly once.
    /// </summary>
    /// <param name="code">The source.</param>
    /// <param name="syntax">The language's spelling.</param>
    /// <returns>Runs in order, together covering the whole input.</returns>
    /// <remarks>
    /// The runs are offsets rather than substrings, and they are contiguous by construction. That
    /// is what makes "the code survives verbatim" a property of the shape rather than of care:
    /// concatenating every run reproduces the input, whatever the scanner decided about it.
    /// </remarks>
    public static List<CodeToken> Scan(string code, CodeSyntax syntax)
    {
        ArgumentNullException.ThrowIfNull(code);
        ArgumentNullException.ThrowIfNull(syntax);

        var tokens = new List<CodeToken>();
        var index = 0;
        var plainFrom = 0;

        while (index < code.Length)
        {
            var start = index;
            var kind = CodeTokenKind.Plain;

            if (TryComment(code, index, syntax, out var length))
            {
                kind = CodeTokenKind.Comment;
                index += length;
            }
            else if (TryString(code, index, syntax, out length))
            {
                kind = CodeTokenKind.String;
                index += length;
            }
            else if (TryNumber(code, index, out length))
            {
                kind = CodeTokenKind.Number;
                index += length;
            }
            else if (TryWord(code, index, out length))
            {
                index += length;
                if (syntax.Keywords.Contains(code.AsSpan(start, length).ToString()))
                {
                    kind = CodeTokenKind.Keyword;
                }
            }
            else
            {
                index++;
                continue;
            }

            if (kind == CodeTokenKind.Plain)
            {
                continue;
            }

            if (start > plainFrom)
            {
                tokens.Add(new CodeToken(plainFrom, start - plainFrom, CodeTokenKind.Plain));
            }

            tokens.Add(new CodeToken(start, index - start, kind));
            plainFrom = index;
        }

        if (plainFrom < code.Length)
        {
            tokens.Add(new CodeToken(plainFrom, code.Length - plainFrom, CodeTokenKind.Plain));
        }

        return tokens;
    }

    private static bool TryComment(string code, int index, CodeSyntax syntax, out int length)
    {
        foreach (var (open, close) in syntax.BlockComments)
        {
            if (!Matches(code, index, open))
            {
                continue;
            }

            var end = code.IndexOf(close, index + open.Length, StringComparison.Ordinal);

            // An unterminated block comment runs to the end rather than being abandoned. A model's
            // answer is routinely truncated mid-block, and losing the rest of it to a failed match
            // would be worse than colouring slightly too much.
            length = end < 0 ? code.Length - index : end + close.Length - index;
            return true;
        }

        foreach (var marker in syntax.LineComments)
        {
            if (!Matches(code, index, marker))
            {
                continue;
            }

            var end = code.IndexOfAny(['\n', '\r'], index);
            length = (end < 0 ? code.Length : end) - index;
            return true;
        }

        length = 0;
        return false;
    }

    private static bool TryString(string code, int index, CodeSyntax syntax, out int length)
    {
        foreach (var (open, close) in syntax.Strings)
        {
            if (!Matches(code, index, open))
            {
                continue;
            }

            var scan = index + open.Length;
            while (scan < code.Length)
            {
                if (syntax.EscapeWithBackslash && code[scan] == '\\' && scan + 1 < code.Length)
                {
                    scan += 2;
                    continue;
                }

                if (Matches(code, scan, close))
                {
                    length = scan + close.Length - index;
                    return true;
                }

                // A single-character literal does not survive a line break. Without this a stray
                // apostrophe in a comment-free line would colour the rest of the file.
                if (close.Length == 1 && code[scan] == '\n')
                {
                    break;
                }

                scan++;
            }

            length = Math.Min(scan, code.Length) - index;
            return true;
        }

        length = 0;
        return false;
    }

    /// <summary>
    /// Matches a numeric literal, loosely.
    /// </summary>
    /// <remarks>
    /// Deliberately not a grammar: it accepts the letters and separators that appear inside
    /// <c>0xFF</c>, <c>1_000</c>, <c>1e-9</c> and <c>3.14f</c> without deciding whether any
    /// particular language allows them. Over-accepting inside a literal colours the same run; the
    /// only rule that matters is that a number may not start in the middle of an identifier.
    /// </remarks>
    private static bool TryNumber(string code, int index, out int length)
    {
        length = 0;
        if (!char.IsAsciiDigit(code[index]))
        {
            return false;
        }

        if (index > 0 && (char.IsLetterOrDigit(code[index - 1]) || code[index - 1] == '_'))
        {
            return false;
        }

        var scan = index;
        while (scan < code.Length)
        {
            var character = code[scan];
            if (char.IsAsciiLetterOrDigit(character) || character == '_')
            {
                scan++;
                continue;
            }

            // A dot continues a number only when a digit follows, so `1.ToString()` colours the
            // literal and leaves the call alone.
            if (character == '.' && scan + 1 < code.Length && char.IsAsciiDigit(code[scan + 1]))
            {
                scan += 2;
                continue;
            }

            if ((character is '+' or '-') && scan > index && (code[scan - 1] is 'e' or 'E'))
            {
                scan++;
                continue;
            }

            break;
        }

        length = scan - index;
        return true;
    }

    private static bool TryWord(string code, int index, out int length)
    {
        length = 0;
        if (!char.IsLetter(code[index]) && code[index] is not ('_' or '$'))
        {
            return false;
        }

        var scan = index;
        while (scan < code.Length &&
            (char.IsLetterOrDigit(code[scan]) || code[scan] is '_' or '$'))
        {
            scan++;
        }

        length = scan - index;
        return true;
    }

    private static bool Matches(string code, int index, string token) =>
        index + token.Length <= code.Length &&
        code.AsSpan(index, token.Length).SequenceEqual(token);
}
