// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// Options controlling how <see cref="MarkdownDocument.Parse(string?, MarkdownParseOptions)"/> interprets the source.
/// The default (<see cref="Default"/>) is <b>GitHub-flavored</b> — CommonMark core plus the GFM extensions (tables,
/// task lists, strikethrough, footnotes, extended autolinks), which is what a model's answer is written in.
/// <see cref="CommonMark"/> turns the extensions off for strict CommonMark behavior (a bare URL stays literal text,
/// <c>~~x~~</c> is not struck through, a pipe table is an ordinary paragraph).
/// </summary>
public sealed record MarkdownParseOptions
{
    /// <summary>
    /// Whether the GFM extensions are recognized: tables, task-list items, strikethrough, footnotes, and the extended
    /// (angle-bracket-free) autolinks. <see langword="true"/> by default. When <see langword="false"/> the parser is
    /// strict CommonMark — those constructs fall through to their plain-CommonMark interpretation. Raw-HTML recognition
    /// is CommonMark core and is unaffected by this flag.
    /// </summary>
    public bool GfmExtensions { get; init; } = true;

    /// <summary>
    /// Whether <c>$$…$$</c> display-math blocks are recognized as math (surfaced as a code block whose info string is
    /// <c>math</c>). <see langword="false"/> by default — an opt-in, so a bare <c>$$</c> stays literal text in an
    /// ordinary document (CommonMark behavior). A ```` ```math ```` fenced block needs no flag, being an ordinary
    /// fenced code block. Inline <c>$x$</c> math is not recognized.
    /// </summary>
    public bool MathExtensions { get; init; }

    /// <summary>
    /// Whether the smart-punctuation pass (markdown-it core <c>typographer</c>) runs: straight <c>"</c>/<c>'</c> become
    /// the curly quotes from <see cref="Quotes"/> (a mid-word <c>'</c> becomes an apostrophe), and the text
    /// replacements <c>(c)→©</c>, <c>(r)→®</c>, <c>(tm)→™</c>, <c>+-→±</c>, an ellipsis, the en/em dash, and
    /// repeated-punctuation collapse apply. <see langword="false"/> by default — an opt-in, so a document is left
    /// byte-for-byte CommonMark unless it is turned on. The pass rewrites only prose text runs; a code span, raw HTML,
    /// inline math, an image, or a link's text is never altered (so a URL or a code snippet stays intact).
    /// </summary>
    public bool Typographer { get; init; }

    /// <summary>
    /// The four curly-quote characters the <see cref="Typographer"/> pass substitutes, in the markdown-it order:
    /// left-double, right-double, left-single, right-single. The default is <c>“”‘’</c> (English). Pass a locale's
    /// four quotes (e.g. <c>„“‚‘</c> for German) to localize. Ignored when <see cref="Typographer"/> is off; a value
    /// shorter than four characters falls back to the default.
    /// </summary>
    public string Quotes { get; init; } = global::Rodel.Inference.Markdown.Typographer.DefaultQuotes;

    /// <summary>
    /// The registered generic-container names — the types a <c>::: name … :::</c> block (markdown-it-container) is
    /// parsed for. Empty by default, so a <c>:::</c> line stays literal text (zero registration = zero behavior); a
    /// <c>:::name</c> whose first word is NOT in this set also stays literal (the markdown-it "validate claims it"
    /// fallback).
    /// </summary>
    public IReadOnlyList<string> Containers { get; init; } = [];

    /// <summary>
    /// Whether the four extended emphasis-class inline marks are recognized (markdown-it-sub/sup/ins/mark): subscript
    /// <c>~x~</c>, superscript <c>^x^</c>, inserted <c>++x++</c>, and highlighted <c>==x==</c>. <see langword="false"/>
    /// by default — an opt-in, so <c>^</c>, single <c>~</c>, <c>++</c> and <c>==</c> stay literal in a plain document.
    /// Sub/sup are single-delimiter raw spans (one run, no nesting, no unescaped spaces); <c>++</c>/<c>==</c> use the
    /// emphasis delimiter-stack like strong. None fire inside a code span, inline math, URL, autolink, or raw HTML.
    /// </summary>
    public bool ExtendedInline { get; init; }

    /// <summary>
    /// Whether Pandoc-style definition lists are recognized (markdown-it-deflist): a term line followed by one or more
    /// <c>: definition</c> lines becomes a <c>&lt;dl&gt;</c> (term / detail). <see langword="false"/> by default — an
    /// opt-in, so a <c>: line</c> stays an ordinary paragraph otherwise.
    /// </summary>
    public bool DefinitionLists { get; init; }

    /// <summary>
    /// Whether abbreviation definitions are recognized (markdown-it-abbr): a block line <c>*[ABBR]: full text</c> is
    /// removed and every later case-sensitive occurrence of <c>ABBR</c> in prose is marked (dotted underline + a help
    /// title). <see langword="false"/> by default. Definitions never fire inside a code span / URL / math; the first
    /// definition of a label wins; longer overlapping abbreviations are preferred.
    /// </summary>
    public bool Abbreviations { get; init; }

    /// <summary>
    /// Whether a single newline inside a paragraph becomes a hard line break (markdown-it core <c>breaks</c>).
    /// <see langword="false"/> by default — a soft line break renders as a space (CommonMark); turning it on makes every
    /// in-paragraph newline a forced break.
    /// </summary>
    public bool Breaks { get; init; }

    /// <summary>
    /// Whether each heading is assigned a stable GitHub-style slug anchor (markdown-it-anchor): the heading's plain
    /// text lowercased, punctuation/symbols stripped, spaces hyphenated, duplicates deduplicated <c>foo</c> /
    /// <c>foo-1</c> / <c>foo-2</c>. <see langword="false"/> by default — a heading carries no anchor otherwise.
    /// Enabled automatically when <see cref="Toc"/> is on (the table of contents links to the heading slugs).
    /// </summary>
    public bool HeadingAnchors { get; init; }

    /// <summary>
    /// Whether a <c>[[toc]]</c> line on its own (markdown-it-table-of-contents) expands to a nested table of contents —
    /// one indented, clickable <c>#slug</c> link per heading. <see langword="false"/> by default — <c>[[toc]]</c> stays
    /// literal text otherwise. Implies <see cref="HeadingAnchors"/> (the entries target the heading slugs). A click on a
    /// ToC entry brings the matching heading into view in the hosting scroll viewer.
    /// </summary>
    public bool Toc { get; init; }

    /// <summary>The default options — GitHub-flavored Markdown (GFM extensions enabled).</summary>
    public static MarkdownParseOptions Default { get; } = new();

    /// <summary>Strict CommonMark options — the GFM extensions disabled.</summary>
    public static MarkdownParseOptions CommonMark { get; } = new() { GfmExtensions = false };
}
