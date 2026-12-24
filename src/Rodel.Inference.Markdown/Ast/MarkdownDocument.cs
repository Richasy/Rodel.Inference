// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// A parsed Markdown document — the entry point to this vendored Markdown parser. <see cref="Parse(string?)"/> turns a
/// Markdown string into an AST (<see cref="Root"/>, a tree of <see cref="MarkdownBlock"/> / <see cref="MarkdownInline"/>
/// nodes) which a terminal renderer maps to console output. The parser is pure-managed (no Markdig, no native
/// binding), so it is NativeAOT-clean; it covers CommonMark <em>core</em> plus GFM strikethrough in this release.
/// </summary>
public sealed class MarkdownDocument
{
    internal MarkdownDocument(string source, MarkdownBlock root, bool hasDocumentGlobalDependencies)
    {
        Source = source;
        Root = root;
        HasDocumentGlobalDependencies = hasDocumentGlobalDependencies;
    }

    /// <summary>Gets the original Markdown source text (the AST's <see cref="SourceSpan"/>s index into it).</summary>
    public string Source { get; }

    /// <summary>Gets the document root block (a <see cref="MarkdownBlockKind.Document"/> whose children are the top-level blocks).</summary>
    public MarkdownBlock Root { get; }

    internal bool HasDocumentGlobalDependencies { get; }

    /// <summary>Parses Markdown text into a document AST using the default (GitHub-flavored) options.</summary>
    /// <param name="markdown">The Markdown source (a null is treated as empty).</param>
    /// <returns>The parsed document.</returns>
    public static MarkdownDocument Parse(string? markdown) => MarkdownParser.Parse(markdown ?? string.Empty, MarkdownParseOptions.Default);

    /// <summary>Parses Markdown text into a document AST using the given options.</summary>
    /// <param name="markdown">The Markdown source (a null is treated as empty).</param>
    /// <param name="options">The parse options (GFM extensions on/off). A null is treated as <see cref="MarkdownParseOptions.Default"/>.</param>
    /// <returns>The parsed document.</returns>
    public static MarkdownDocument Parse(string? markdown, MarkdownParseOptions? options) => MarkdownParser.Parse(markdown ?? string.Empty, options ?? MarkdownParseOptions.Default);
}
