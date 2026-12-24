// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>The kind of a block-level Markdown AST node — the structural pieces a document is a tree of.</summary>
public enum MarkdownBlockKind
{
    /// <summary>The root node; its children are the document's top-level blocks.</summary>
    Document,

    /// <summary>An ATX heading (<c># </c> .. <c>###### </c>); <see cref="MarkdownBlock.HeadingLevel"/> is 1..6, with inline content.</summary>
    Heading,

    /// <summary>A paragraph; a leaf block with inline content.</summary>
    Paragraph,

    /// <summary>A thematic break (a horizontal rule: <c>---</c> / <c>***</c> / <c>___</c>); no content.</summary>
    ThematicBreak,

    /// <summary>A block quote (<c>&gt; </c>); a container whose children are the quoted blocks.</summary>
    BlockQuote,

    /// <summary>A bullet or ordered list; a container whose children are <see cref="ListItem"/>s.</summary>
    List,

    /// <summary>A single list item; a container whose children are the item's blocks.</summary>
    ListItem,

    /// <summary>A fenced or indented code block; its verbatim text is <see cref="MarkdownBlock.Literal"/>, its language <see cref="MarkdownBlock.Info"/>.</summary>
    CodeBlock,

    /// <summary>A raw HTML block (CommonMark 4.6); its verbatim source lines are <see cref="MarkdownBlock.Literal"/>. The self-drawn renderer shows it as literal text.</summary>
    HtmlBlock,

    /// <summary>A GFM table (extension 4.10); a container whose children are <see cref="TableRow"/>s (the first is the header row).</summary>
    Table,

    /// <summary>A GFM table row; a container whose children are <see cref="TableCell"/>s. <see cref="MarkdownBlock.IsTableHeader"/> marks the header row.</summary>
    TableRow,

    /// <summary>A GFM table cell; a leaf with inline content. <see cref="MarkdownBlock.Alignment"/> is the column alignment.</summary>
    TableCell,

    /// <summary>The footnotes section rendered at the document end (GitHub footnotes); its children are <see cref="FootnoteDefinition"/>s in first-reference order.</summary>
    FootnoteGroup,

    /// <summary>A single footnote's content (GitHub footnotes); a container of the definition's blocks. <see cref="MarkdownBlock.FootnoteNumber"/> is its rendered number.</summary>
    FootnoteDefinition,

    /// <summary>
    /// A generic custom container (<c>::: name title … :::</c>, the markdown-it-container syntax); a container whose
    /// children are the body's blocks. <see cref="MarkdownBlock.ContainerName"/> is the registered type and
    /// <see cref="MarkdownBlock.ContainerTitle"/> the optional custom title. The renderer draws it as a callout card
    /// styled by the app-registered definition (it is the app-registrable generalization of a GitHub alert).
    /// </summary>
    Container,

    /// <summary>A Pandoc definition list (markdown-it-deflist, behind <see cref="MarkdownParseOptions.DefinitionLists"/>); a container whose children are alternating <see cref="DefinitionTerm"/> and <see cref="DefinitionDetail"/> blocks.</summary>
    DefinitionList,

    /// <summary>A definition-list term (<c>&lt;dt&gt;</c>); a leaf with inline content.</summary>
    DefinitionTerm,

    /// <summary>A definition-list detail (<c>&lt;dd&gt;</c>); a container whose children are the definition's blocks.</summary>
    DefinitionDetail,

    /// <summary>
    /// A <c>[[toc]]</c> placeholder (markdown-it-table-of-contents, behind <see cref="MarkdownParseOptions.Toc"/>); a
    /// leaf the renderer expands into a nested list of <c>#slug</c> links to the document's headings. Off by default,
    /// so <c>[[toc]]</c> is literal text otherwise.
    /// </summary>
    TableOfContents,
}
