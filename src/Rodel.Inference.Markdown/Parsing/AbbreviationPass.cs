// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// markdown-it-abbr's text postprocess: after the inline parse, every whole-word, case-sensitive occurrence of a
/// registered abbreviation label in a plain-text run is wrapped in an <see cref="MarkdownInlineKind.Abbreviation"/>
/// (a dotted-underline + title). It recurses into emphasis-class wrappers and link text but never enters a code span,
/// image, inline math, or another abbreviation, so an abbreviation never fires inside code/URL/math. Longer labels win
/// at an overlap; a label must sit on word boundaries (start/end or a non-alphanumeric neighbour).
/// </summary>
internal static class AbbreviationPass
{
    public static IReadOnlyList<MarkdownInline> Apply(IReadOnlyList<MarkdownInline> inlines, IReadOnlyDictionary<string, string> defs)
    {
        // Match longest-first so an overlapping pair (e.g. "Foo Bar" over "Foo") prefers the longer label.
        var labels = new List<string>(defs.Keys);
        labels.Sort((a, b) => b.Length.CompareTo(a.Length));
        return Walk(inlines, defs, labels);
    }

    private static List<MarkdownInline> Walk(IReadOnlyList<MarkdownInline> inlines, IReadOnlyDictionary<string, string> defs, List<string> labels)
    {
        List<MarkdownInline> result = [];
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text:
                    SplitText(inline.Text ?? string.Empty, defs, labels, result);
                    break;
                case MarkdownInlineKind.Link:
                    result.Add(MarkdownInline.LinkTo(inline.Destination!, inline.Title, Walk(inline.Children, defs, labels)));
                    break;
                case MarkdownInlineKind.Emphasis or MarkdownInlineKind.Strong or MarkdownInlineKind.Strikethrough
                    or MarkdownInlineKind.Insertion or MarkdownInlineKind.Highlight:
                    result.Add(MarkdownInline.Group(inline.Kind, Walk(inline.Children, defs, labels)));
                    break;
                default:
                    // Code span, image, inline math, sub/sup (single raw run), abbreviation, breaks: never matched.
                    result.Add(inline);
                    break;
            }
        }

        return result;
    }

    private static void SplitText(string text, IReadOnlyDictionary<string, string> defs, List<string> labels, List<MarkdownInline> result)
    {
        var i = 0;
        var pending = new System.Text.StringBuilder();
        while (i < text.Length)
        {
            string? hit = null;
            foreach (var label in labels)
            {
                if (i + label.Length <= text.Length
                    && string.CompareOrdinal(text, i, label, 0, label.Length) == 0
                    && IsBoundary(i == 0 ? ' ' : text[i - 1])
                    && IsBoundary(i + label.Length >= text.Length ? ' ' : text[i + label.Length]))
                {
                    hit = label;
                    break;
                }
            }

            if (hit is null)
            {
                pending.Append(text[i]);
                i++;
                continue;
            }

            if (pending.Length > 0)
            {
                result.Add(MarkdownInline.TextRun(pending.ToString()));
                pending.Clear();
            }

            result.Add(MarkdownInline.Abbr(hit, defs[hit]));
            i += hit.Length;
        }

        if (pending.Length > 0)
        {
            result.Add(MarkdownInline.TextRun(pending.ToString()));
        }
    }

    private static bool IsBoundary(char c) => !char.IsLetterOrDigit(c);
}
