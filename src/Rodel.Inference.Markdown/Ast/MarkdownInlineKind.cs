// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>The kind of an inline-level Markdown AST node — the runs that make up a leaf block's text.</summary>
public enum MarkdownInlineKind
{
    /// <summary>Plain text (the literal is <see cref="MarkdownInline.Text"/>).</summary>
    Text,

    /// <summary>Emphasis (<c>*…*</c> / <c>_…_</c>) — rendered italic; has inline children.</summary>
    Emphasis,

    /// <summary>Strong emphasis (<c>**…**</c> / <c>__…__</c>) — rendered bold; has inline children.</summary>
    Strong,

    /// <summary>Strikethrough (GFM <c>~~…~~</c>); has inline children.</summary>
    Strikethrough,

    /// <summary>An inline code span (<c>`code`</c>) — rendered monospace; the literal is <see cref="MarkdownInline.Text"/>.</summary>
    CodeSpan,

    /// <summary>A link (<c>[text](dest "title")</c>); inline children are the link text, <see cref="MarkdownInline.Destination"/> the URL.</summary>
    Link,

    /// <summary>An image (<c>![alt](dest "title")</c>); <see cref="MarkdownInline.Text"/> is the alt text, <see cref="MarkdownInline.Destination"/> the URL.</summary>
    Image,

    /// <summary>A soft line break (a newline within a paragraph) — rendered as a space.</summary>
    SoftBreak,

    /// <summary>A hard line break (two trailing spaces, or a trailing backslash) — rendered as a forced newline.</summary>
    HardBreak,

    /// <summary>A raw inline HTML tag/comment (CommonMark 6.6); the verbatim source is <see cref="MarkdownInline.Text"/>. The self-drawn renderer shows it as literal text.</summary>
    RawHtml,

    /// <summary>A footnote reference (GitHub footnotes, <c>[^label]</c>); <see cref="MarkdownInline.Text"/> is the label and <see cref="MarkdownInline.FootnoteNumber"/> its rendered number. Renders as a superscript link.</summary>
    FootnoteRef,

    /// <summary>An inline math span (<c>$…$</c>, behind <see cref="MarkdownParseOptions.MathExtensions"/>); <see cref="MarkdownInline.Text"/> is the raw LaTeX source. An inline-math extension renderer typesets it into an inline atomic object; with none registered it degrades to its literal <c>$source$</c> text.</summary>
    InlineMath,

    /// <summary>Subscript (markdown-it-sub <c>~x~</c>, behind <see cref="MarkdownParseOptions.ExtendedInline"/>) — rendered in a smaller font; has inline children (a single text run, no nesting).</summary>
    Subscript,

    /// <summary>Superscript (markdown-it-sup <c>^x^</c>) — rendered in a smaller font; has inline children (a single text run, no nesting).</summary>
    Superscript,

    /// <summary>Inserted text (markdown-it-ins <c>++…++</c>) — rendered underlined; has inline children.</summary>
    Insertion,

    /// <summary>Highlighted text (markdown-it-mark <c>==…==</c>) — rendered in a highlight foreground (no per-run background); has inline children.</summary>
    Highlight,

    /// <summary>An abbreviation (markdown-it-abbr) — <see cref="MarkdownInline.Text"/> is the matched word, <see cref="MarkdownInline.Title"/> the full text; rendered with a dotted underline.</summary>
    Abbreviation,
}
