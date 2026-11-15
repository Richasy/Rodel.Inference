// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// An inline-level node of the Markdown AST — a run inside a leaf block's text: plain text, emphasis / strong /
/// strikethrough (with inline children), a code span, a link or image, or a line break. Inline nodes nest (e.g. a
/// <see cref="MarkdownInlineKind.Link"/> whose children are <see cref="MarkdownInlineKind.Strong"/> over
/// <see cref="MarkdownInlineKind.Text"/>); the renderer flattens a whole leaf block's inline tree into ONE rich-text
/// widget's run sequence, so the text selects and wraps as one surface.
/// </summary>
public sealed class MarkdownInline
{
    internal MarkdownInline(
        MarkdownInlineKind kind,
        string? text = null,
        string? destination = null,
        string? title = null,
        IReadOnlyList<MarkdownInline>? children = null)
    {
        Kind = kind;
        Text = text;
        Destination = destination;
        Title = title;
        Children = children ?? [];
    }

    /// <summary>Gets the kind of inline run.</summary>
    public MarkdownInlineKind Kind { get; }

    /// <summary>Gets the literal text of a <see cref="MarkdownInlineKind.Text"/> / <see cref="MarkdownInlineKind.CodeSpan"/>, or the alt text of an <see cref="MarkdownInlineKind.Image"/>.</summary>
    public string? Text { get; }

    /// <summary>Gets the URL of a <see cref="MarkdownInlineKind.Link"/> / <see cref="MarkdownInlineKind.Image"/>, or null.</summary>
    public string? Destination { get; }

    /// <summary>Gets the optional title of a <see cref="MarkdownInlineKind.Link"/> / <see cref="MarkdownInlineKind.Image"/>, or null.</summary>
    public string? Title { get; }

    /// <summary>Gets the nested inline runs (for emphasis / strong / strikethrough / link); empty otherwise.</summary>
    public IReadOnlyList<MarkdownInline> Children { get; }

    /// <summary>Gets the rendered 1-based number of a <see cref="MarkdownInlineKind.FootnoteRef"/> (first-reference order); zero otherwise.</summary>
    public int FootnoteNumber { get; internal init; }

    /// <summary>
    /// Gets the explicit display width (in effective pixels) requested for an <see cref="MarkdownInlineKind.Image"/>
    /// via the <c>![alt](url =WxH)</c> size suffix, or <see langword="null"/> when no width was given. When only a
    /// width is set the height follows the image's natural aspect ratio.
    /// </summary>
    public int? Width { get; internal init; }

    /// <summary>
    /// Gets the explicit display height (in effective pixels) requested for an <see cref="MarkdownInlineKind.Image"/>
    /// via the <c>![alt](url =WxH)</c> size suffix, or <see langword="null"/> when no height was given. When only a
    /// height is set the width follows the image's natural aspect ratio.
    /// </summary>
    public int? Height { get; internal init; }

    internal static MarkdownInline TextRun(string text) => new(MarkdownInlineKind.Text, text);

    internal static MarkdownInline Code(string text) => new(MarkdownInlineKind.CodeSpan, text);

    internal static MarkdownInline Break(bool hard) =>
        new(hard ? MarkdownInlineKind.HardBreak : MarkdownInlineKind.SoftBreak);

    internal static MarkdownInline Group(MarkdownInlineKind kind, IReadOnlyList<MarkdownInline> children) =>
        new(kind, children: children);

    internal static MarkdownInline LinkTo(string destination, string? title, IReadOnlyList<MarkdownInline> children) =>
        new(MarkdownInlineKind.Link, destination: destination, title: title, children: children);

    internal static MarkdownInline ImageTo(string destination, string? title, string alt, int? width = null, int? height = null) =>
        new(MarkdownInlineKind.Image, text: alt, destination: destination, title: title) { Width = width, Height = height };

    internal static MarkdownInline InlineMath(string latex) => new(MarkdownInlineKind.InlineMath, text: latex);

    internal static MarkdownInline RawHtml(string html) => new(MarkdownInlineKind.RawHtml, text: html);

    internal static MarkdownInline Footnote(string label, int number) =>
        new(MarkdownInlineKind.FootnoteRef, text: label) { FootnoteNumber = number };

    internal static MarkdownInline Abbr(string word, string title) =>
        new(MarkdownInlineKind.Abbreviation, text: word, title: title);
}
