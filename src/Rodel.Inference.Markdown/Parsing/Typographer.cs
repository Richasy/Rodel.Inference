// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.RegularExpressions;

namespace Rodel.Inference.Markdown;

/// <summary>
/// The opt-in smart-punctuation pass (markdown-it core <c>typographer</c>), run on a leaf block's inline AST after the
/// inline parse and before the renderer flattens it to one rich-text widget. It rewrites only <see
/// cref="MarkdownInlineKind.Text"/> runs in two stages: <b>replacements</b> ((c)→©, (r)→®, (tm)→™, +-→±, an ellipsis,
/// the en/em dash, repeated-punctuation collapse) applied per text node, then <b>smart quotes</b> (a stateful
/// quote-pairing scan that turns straight <c>"</c>/<c>'</c> into the configured curly quotes and a mid-word <c>'</c>
/// into an apostrophe). It NEVER touches a code span, raw HTML, inline math, an image, or a link subtree — so a URL, a
/// shell snippet, or a LaTeX formula is left byte-for-byte intact. Producing one transformed inline tree keeps the
/// single-<c>TextWidget</c>-per-leaf-block invariant (so cross-block selection still works).
/// </summary>
internal static partial class Typographer
{
    /// <summary>The default curly-quote set — left/right double + left/right single (the markdown-it default).</summary>
    public const string DefaultQuotes = "\u201C\u201D\u2018\u2019"; // “ ” ‘ ’

    // markdown-it hardcodes the apostrophe replacement to U+2019 regardless of the quotes option.
    private const char Apostrophe = '\u2019';

    // (c)/(C) -> ©, (r)/(R) -> ®, (tm)/(TM) -> ™ — the scoped abbreviations.
    private static readonly Regex ScopedAbbrRe = MyRegex();

    // The "rare" replacement chain is derived from markdown-it lib/rules_core/replacements.mjs.
    // Copyright (c) 2014 Vitaly Puzrin, Alex Kocharin. MIT; full terms in THIRD-PARTY-NOTICES.txt.
    private static readonly Regex PlusMinusRe = new(@"\+-", RegexOptions.CultureInvariant);
    private static readonly Regex EllipsisRe = new(@"\.{2,}", RegexOptions.CultureInvariant);
    private static readonly Regex EllipsisAfterPunctRe = new(@"([?!])\u2026", RegexOptions.CultureInvariant);
    private static readonly Regex RepeatPunctRe = new(@"([?!]){4,}", RegexOptions.CultureInvariant);
    private static readonly Regex RepeatCommaRe = new(@",{2,}", RegexOptions.CultureInvariant);
    private static readonly Regex EmDashRe = new(@"(^|[^-])---(?=[^-]|$)", RegexOptions.Multiline | RegexOptions.CultureInvariant);
    private static readonly Regex EnDashSpacedRe = new(@"(^|\s)--(?=\s|$)", RegexOptions.Multiline | RegexOptions.CultureInvariant);
    private static readonly Regex EnDashTightRe = new(@"(^|[^-\s])--(?=[^-\s]|$)", RegexOptions.Multiline | RegexOptions.CultureInvariant);

    /// <summary>
    /// Applies the typographer pass to a leaf block's inline tree and returns the transformed tree. The input is never
    /// mutated; text nodes are rebuilt with rewritten content, while non-text and link nodes pass through unchanged.
    /// </summary>
    public static IReadOnlyList<MarkdownInline> Apply(IReadOnlyList<MarkdownInline> inlines, string? quotes)
    {
        IReadOnlyList<MarkdownInline> replaced = ApplyReplacements(inlines);
        var q = NormalizeQuotes(quotes);
        var edits = new Dictionary<MarkdownInline, List<(int Pos, char Char)>>();
        CollectQuoteReplacements(replaced, q, edits);
        return edits.Count == 0 ? replaced : ApplyQuoteEdits(replaced, edits);
    }

    private static string NormalizeQuotes(string? quotes) =>
        quotes is { Length: >= 4 } ? quotes : DefaultQuotes;

    // ---- Stage 1: text replacements -----------------------------------------------------------------------------

    private static List<MarkdownInline> ApplyReplacements(IReadOnlyList<MarkdownInline> inlines)
    {
        var result = new List<MarkdownInline>(inlines.Count);
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text:
                    result.Add(MarkdownInline.TextRun(ReplaceText(inline.Text ?? string.Empty)));
                    break;

                // Emphasis / strong / strikethrough are transparent: recurse into their text children.
                case MarkdownInlineKind.Emphasis:
                case MarkdownInlineKind.Strong:
                case MarkdownInlineKind.Strikethrough:
                    result.Add(MarkdownInline.Group(inline.Kind, ApplyReplacements(inline.Children)));
                    break;

                // A link subtree is skipped wholesale (an autolink's visible text is a URL — see the class remarks).
                // Code spans, inline math, images, raw HTML, breaks, and footnote refs are opaque — pass through.
                default:
                    result.Add(inline);
                    break;
            }
        }

        return result;
    }

    private static string ReplaceText(string text)
    {
        if (text.Length == 0)
        {
            return text;
        }

        var s = ScopedAbbrRe.Replace(text, ScopedAbbrEval);
        s = PlusMinusRe.Replace(s, "\u00B1");
        s = EllipsisRe.Replace(s, "\u2026");
        s = EllipsisAfterPunctRe.Replace(s, "$1..");
        s = RepeatPunctRe.Replace(s, "$1$1$1");
        s = RepeatCommaRe.Replace(s, ",");
        s = EmDashRe.Replace(s, "$1\u2014");
        s = EnDashSpacedRe.Replace(s, "$1\u2013");
        s = EnDashTightRe.Replace(s, "$1\u2013");
        return s;
    }

    private static string ScopedAbbrEval(Match m) => m.Groups[1].Value.ToLowerInvariant() switch
    {
        "c" => "\u00A9",  // ©
        "r" => "\u00AE",  // ®
        "tm" => "\u2122", // ™
        _ => m.Value,
    };

    // ---- Stage 2: smart quotes ----------------------------------------------------------------------------------

    private enum QKind
    {
        Text,
        Space,
        Opaque,
    }

    private readonly record struct QToken(QKind Kind, MarkdownInline? Node, string Content, int Level);

    private readonly record struct QStackItem(MarkdownInline Node, int Pos, bool Single, int Level);

    private static void CollectQuoteReplacements(
        IReadOnlyList<MarkdownInline> inlines,
        string quotes,
        Dictionary<MarkdownInline, List<(int Pos, char Char)>> edits)
    {
        var tokens = new List<QToken>();
        Flatten(inlines, 0, tokens);

        // Cheap guard: nothing to do if no straight quote appears in any text token.
        var hasQuote = false;
        foreach (var t in tokens)
        {
            if (t.Kind == QKind.Text && (t.Content.Contains('"') || t.Content.Contains('\'')))
            {
                hasQuote = true;
                break;
            }
        }

        if (!hasQuote)
        {
            return;
        }

        var stack = new List<QStackItem>();

        for (var i = 0; i < tokens.Count; i++)
        {
            var token = tokens[i];

            // Drop any unmatched openers nested DEEPER than this token before scanning it (markdown-it smartquotes runs
            // this stack cleanup for EVERY token — text and non-text alike — so a `"` opened inside one emphasis can
            // never pair with a `"` inside a sibling emphasis: `*foo "bar* *baz" quux*` stays unsmartened). The level-0
            // token between two emphases (the separating text/space, or the group boundary) pops the level-1 opener.
            while (stack.Count > 0 && stack[^1].Level > token.Level)
            {
                stack.RemoveAt(stack.Count - 1);
            }

            if (token.Kind != QKind.Text)
            {
                continue;
            }

            var content = token.Content;
            var thisLevel = token.Level;

            for (var pos = 0; pos < content.Length; pos++)
            {
                var ch = content[pos];
                var isSingle = ch == '\'';
                if (!isSingle && ch != '"')
                {
                    continue;
                }

                var lastChar = LastCharBefore(tokens, i, content, pos);
                var nextChar = NextCharAfter(tokens, i, content, pos);

                var isLastPunct = IsPunct(lastChar);
                var isNextPunct = IsPunct(nextChar);
                var isLastSpace = char.IsWhiteSpace(lastChar);
                var isNextSpace = char.IsWhiteSpace(nextChar);

                var canOpen = true;
                var canClose = true;

                if (isNextSpace)
                {
                    canOpen = false;
                }
                else if (isNextPunct && !(isLastSpace || isLastPunct))
                {
                    canOpen = false;
                }

                if (isLastSpace)
                {
                    canClose = false;
                }
                else if (isLastPunct && !(isNextSpace || isNextPunct))
                {
                    canClose = false;
                }

                // Special case: 1"" — count the first quote after a digit as an inch mark, not a quote.
                if (nextChar == '"' && ch == '"' && lastChar >= '0' && lastChar <= '9')
                {
                    canClose = canOpen = false;
                }

                if (canOpen && canClose)
                {
                    // Treat as an apostrophe / quote based on the punctuation context.
                    canOpen = isLastPunct;
                    canClose = isNextPunct;
                }

                if (!canOpen && !canClose)
                {
                    if (isSingle)
                    {
                        Record(edits, token.Node!, pos, Apostrophe);
                    }

                    continue;
                }

                var matched = false;
                if (canClose)
                {
                    for (var j = stack.Count - 1; j >= 0; j--)
                    {
                        if (stack[j].Level < thisLevel)
                        {
                            break;
                        }

                        if (stack[j].Single == isSingle && stack[j].Level == thisLevel)
                        {
                            var openQuote = isSingle ? quotes[2] : quotes[0];
                            var closeQuote = isSingle ? quotes[3] : quotes[1];
                            Record(edits, token.Node!, pos, closeQuote);
                            Record(edits, stack[j].Node, stack[j].Pos, openQuote);
                            stack.RemoveRange(j, stack.Count - j);
                            matched = true;
                            break;
                        }
                    }
                }

                if (matched)
                {
                    continue;
                }

                if (canOpen)
                {
                    stack.Add(new QStackItem(token.Node!, pos, isSingle, thisLevel));
                }
                else if (canClose && isSingle)
                {
                    Record(edits, token.Node!, pos, Apostrophe);
                }
            }
        }
    }

    private static void Flatten(IReadOnlyList<MarkdownInline> inlines, int level, List<QToken> tokens)
    {
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text:
                    tokens.Add(new QToken(QKind.Text, inline, inline.Text ?? string.Empty, level));
                    break;

                case MarkdownInlineKind.Emphasis:
                case MarkdownInlineKind.Strong:
                case MarkdownInlineKind.Strikethrough:
                    Flatten(inline.Children, level + 1, tokens);
                    break;

                case MarkdownInlineKind.SoftBreak:
                case MarkdownInlineKind.HardBreak:
                    tokens.Add(new QToken(QKind.Space, null, string.Empty, level));
                    break;

                // Opaque content (a code span / inline math / image / raw HTML) contributes its edge char for the
                // surrounding quote context but is never scanned or rewritten. A link / footnote ref is fully opaque.
                case MarkdownInlineKind.CodeSpan:
                case MarkdownInlineKind.InlineMath:
                case MarkdownInlineKind.Image:
                case MarkdownInlineKind.RawHtml:
                    tokens.Add(new QToken(QKind.Opaque, null, inline.Text ?? string.Empty, level));
                    break;

                default:
                    tokens.Add(new QToken(QKind.Opaque, null, string.Empty, level));
                    break;
            }
        }
    }

    private static char LastCharBefore(List<QToken> tokens, int tokenIndex, string content, int pos)
    {
        if (pos > 0)
        {
            return content[pos - 1];
        }

        for (var j = tokenIndex - 1; j >= 0; j--)
        {
            var t = tokens[j];
            if (t.Kind == QKind.Space)
            {
                return ' ';
            }

            if (t.Kind == QKind.Text)
            {
                if (t.Content.Length > 0)
                {
                    return t.Content[^1];
                }

                continue;
            }

            // Opaque: its trailing edge char, or a letter sentinel when it has no visible content (a link).
            return t.Content.Length > 0 ? t.Content[^1] : 'x';
        }

        return ' ';
    }

    private static char NextCharAfter(List<QToken> tokens, int tokenIndex, string content, int pos)
    {
        if (pos + 1 < content.Length)
        {
            return content[pos + 1];
        }

        for (var j = tokenIndex + 1; j < tokens.Count; j++)
        {
            var t = tokens[j];
            if (t.Kind == QKind.Space)
            {
                return ' ';
            }

            if (t.Kind == QKind.Text)
            {
                if (t.Content.Length > 0)
                {
                    return t.Content[0];
                }

                continue;
            }

            return t.Content.Length > 0 ? t.Content[0] : 'x';
        }

        return ' ';
    }

    private static bool IsPunct(char c) => char.IsPunctuation(c) || char.IsSymbol(c);

    private static void Record(
        Dictionary<MarkdownInline, List<(int Pos, char Char)>> edits,
        MarkdownInline node,
        int pos,
        char ch)
    {
        if (!edits.TryGetValue(node, out var list))
        {
            list = [];
            edits[node] = list;
        }

        list.Add((pos, ch));
    }

    private static List<MarkdownInline> ApplyQuoteEdits(
        IReadOnlyList<MarkdownInline> inlines,
        Dictionary<MarkdownInline, List<(int Pos, char Char)>> edits)
    {
        var result = new List<MarkdownInline>(inlines.Count);
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text when edits.TryGetValue(inline, out var list):
                    var sb = new StringBuilder(inline.Text ?? string.Empty);
                    foreach ((var charPos, var ch) in list)
                    {
                        sb[charPos] = ch;
                    }

                    result.Add(MarkdownInline.TextRun(sb.ToString()));
                    break;

                case MarkdownInlineKind.Emphasis:
                case MarkdownInlineKind.Strong:
                case MarkdownInlineKind.Strikethrough:
                    result.Add(MarkdownInline.Group(inline.Kind, ApplyQuoteEdits(inline.Children, edits)));
                    break;

                default:
                    result.Add(inline);
                    break;
            }
        }

        return result;
    }

    [GeneratedRegex(@"\((c|tm|r)\)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MyRegex();
}
