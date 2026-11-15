// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// A block-level node of the Markdown AST — a heading, paragraph, list, block quote, code block, thematic break, or the
/// document root. Container blocks (<see cref="MarkdownBlockKind.Document"/>, <see cref="MarkdownBlockKind.BlockQuote"/>,
/// <see cref="MarkdownBlockKind.List"/>, <see cref="MarkdownBlockKind.ListItem"/>) carry <see cref="Children"/>; leaf
/// blocks with inline text (<see cref="MarkdownBlockKind.Heading"/>, <see cref="MarkdownBlockKind.Paragraph"/>) carry
/// <see cref="Inlines"/>; a code block carries its verbatim <see cref="Literal"/>. The node is immutable once parsing
/// finishes (the parser fills it through internal setters).
/// </summary>
public sealed class MarkdownBlock
{
    private readonly List<MarkdownBlock> _children = [];

    internal MarkdownBlock(MarkdownBlockKind kind) => Kind = kind;

    /// <summary>Gets the kind of block.</summary>
    public MarkdownBlockKind Kind { get; }

    /// <summary>Gets the heading level (1..6) for a <see cref="MarkdownBlockKind.Heading"/>; otherwise zero.</summary>
    public int HeadingLevel { get; internal set; }

    /// <summary>Gets whether a <see cref="MarkdownBlockKind.List"/> is ordered (a numbered list).</summary>
    public bool Ordered { get; internal set; }

    /// <summary>Gets the starting number of an ordered <see cref="MarkdownBlockKind.List"/> (defaults to 1).</summary>
    public int ListStart { get; internal set; } = 1;

    /// <summary>
    /// Gets whether a <see cref="MarkdownBlockKind.List"/> is loose — its items are separated by blank lines, or an item
    /// holds blank-separated blocks (CommonMark §5.3). A loose list spaces its items as paragraphs; a tight list does
    /// not. False for a tight list and for any non-list block.
    /// </summary>
    public bool IsLoose { get; internal set; }

    /// <summary>Gets the info string (the fence language, e.g. <c>csharp</c>) of a <see cref="MarkdownBlockKind.CodeBlock"/>, or null.</summary>
    public string? Info { get; internal set; }

    /// <summary>Gets the column alignment of a <see cref="MarkdownBlockKind.TableCell"/> (GFM extension 4.10); <see cref="MarkdownTableAlignment.None"/> otherwise.</summary>
    public MarkdownTableAlignment Alignment { get; internal set; }

    /// <summary>Gets whether a <see cref="MarkdownBlockKind.TableRow"/> (or its cells) is the table's header row.</summary>
    public bool IsTableHeader { get; internal set; }

    /// <summary>Gets whether a <see cref="MarkdownBlockKind.ListItem"/> is a GFM task-list item (it began with <c>[ ]</c> / <c>[x]</c>).</summary>
    public bool IsTaskItem { get; internal set; }

    /// <summary>Gets whether a GFM task-list item (<see cref="IsTaskItem"/>) is checked (it began with <c>[x]</c> / <c>[X]</c>).</summary>
    public bool IsChecked { get; internal set; }

    /// <summary>Gets the rendered 1-based number of a <see cref="MarkdownBlockKind.FootnoteDefinition"/> (first-reference order); zero otherwise.</summary>
    public int FootnoteNumber { get; internal set; }

    /// <summary>
    /// Gets the GitHub alert severity of a <see cref="MarkdownBlockKind.BlockQuote"/> whose first line is a
    /// <c>[!NOTE]</c> / <c>[!TIP]</c> / <c>[!IMPORTANT]</c> / <c>[!WARNING]</c> / <c>[!CAUTION]</c> marker (GFM
    /// extension); <see langword="null"/> for a plain block quote (or for any non-quote block). When set, the marker
    /// line is dropped and the remaining quoted blocks are the alert body; the renderer draws a coloured callout card.
    /// </summary>
    public MarkdownAlertSeverity? Alert { get; internal set; }

    /// <summary>
    /// Gets the registered name of a <see cref="MarkdownBlockKind.Container"/> — the first word after the opening
    /// <c>:::</c> fence (e.g. <c>tip</c> in <c>::: tip</c>). Empty for any non-container block. Only a name an app has
    /// registered (via <c>MarkdownTextBlock.AddContainer</c>) is parsed into a container; an unregistered <c>:::foo</c>
    /// stays literal text.
    /// </summary>
    public string ContainerName { get; internal set; } = string.Empty;

    /// <summary>
    /// Gets the custom title of a <see cref="MarkdownBlockKind.Container"/> — the text after the name on the opening
    /// fence (e.g. <c>Custom Title</c> in <c>::: tip Custom Title</c>), or <see langword="null"/> when none was given
    /// (the container then uses the registered definition's default title). Null for any non-container block.
    /// </summary>
    public string? ContainerTitle { get; internal set; }

    /// <summary>
    /// Gets the GitHub-style slug anchor of a <see cref="MarkdownBlockKind.Heading"/> when heading anchors are enabled
    /// (<see cref="MarkdownParseOptions.HeadingAnchors"/> / <see cref="MarkdownParseOptions.Toc"/>): the heading's plain
    /// text slugified and deduplicated across the document (<c>foo</c> / <c>foo-1</c>). Empty when anchors are off or for
    /// any non-heading block. A table of contents links to these slugs and a click brings the heading into view.
    /// </summary>
    public string HeadingSlug { get; internal set; } = string.Empty;

    /// <summary>Gets the verbatim text of a <see cref="MarkdownBlockKind.CodeBlock"/>, or null.</summary>
    public string? Literal { get; internal set; }

    /// <summary>Gets the source-text span this block came from (coarse, block-level in this release).</summary>
    public SourceSpan Span { get; internal set; }

    /// <summary>Gets the child blocks (for a container block); empty for a leaf block.</summary>
    public IReadOnlyList<MarkdownBlock> Children => _children;

    /// <summary>Gets the inline runs (for a heading or paragraph); empty for a container or code block.</summary>
    public IReadOnlyList<MarkdownInline> Inlines { get; private set; } = [];

    internal void Add(MarkdownBlock child) => _children.Add(child);

    internal void SetInlines(IReadOnlyList<MarkdownInline> inlines) => Inlines = inlines;
}
