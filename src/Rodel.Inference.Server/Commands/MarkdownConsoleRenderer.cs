// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Markdown;

using Spectre.Console;
using Spectre.Console.Rendering;

namespace Rodel.Inference.Server;

/// <summary>
/// Renders a parsed Markdown document as console output.
/// </summary>
/// <remarks>
/// This is the half of a Markdown stack that is <em>not</em> vendored. The parser and the AST come
/// from Sprout, which maps the same tree to a self-drawn widget tree; a terminal has different
/// primitives, so the mapping is written here and nowhere else.
/// <para>
/// Every literal that reaches the console is passed through <see cref="Markup.Escape(string)"/>.
/// A model writes square brackets constantly — array indices, citations, `[!NOTE]` — and Spectre's
/// markup language claims them, so an unescaped answer either loses text or throws mid-render.
/// </para>
/// </remarks>
internal static class MarkdownConsoleRenderer
{
    // Spectre.Console measures nested Grid columns exponentially (2^N), so cap nested Grid
    // wrappers for pathological block-quote / list nesting and flatten deeper levels into Rows.
    private const int MaxGridNestingDepth = 6;

    /// <summary>Renders one document to a sequence of console renderables.</summary>
    /// <param name="document">The parsed document.</param>
    /// <param name="supportsLinks">Whether the target console supports OSC 8 clickable hyperlinks.</param>
    /// <returns>One renderable per top-level block, in document order.</returns>
    public static IReadOnlyList<IRenderable> Render(MarkdownDocument document, bool supportsLinks)
    {
        ArgumentNullException.ThrowIfNull(document);
        return RenderBlocks(document.Root.Children, supportsLinks, gridDepth: 0);
    }

    private static List<IRenderable> RenderBlocks(IReadOnlyList<MarkdownBlock> blocks, bool supportsLinks, int gridDepth)
    {
        var rendered = new List<IRenderable>(blocks.Count);
        foreach (var block in blocks)
        {
            if (RenderBlock(block, supportsLinks, gridDepth) is { } renderable)
            {
                rendered.Add(renderable);
            }
        }

        return rendered;
    }

    private static IRenderable? RenderBlock(MarkdownBlock block, bool supportsLinks, int gridDepth) => block.Kind switch
    {
        MarkdownBlockKind.Heading => Heading(block, supportsLinks),
        MarkdownBlockKind.Paragraph => new Markup(Inlines(block.Inlines, supportsLinks)),
        MarkdownBlockKind.CodeBlock => CodeBlock(block),
        MarkdownBlockKind.List => List(block, supportsLinks, gridDepth),
        MarkdownBlockKind.BlockQuote => Quote(block, supportsLinks, gridDepth),
        MarkdownBlockKind.Table => Table(block, supportsLinks, gridDepth),
        MarkdownBlockKind.ThematicBreak => new Rule { Style = Style.Parse("grey") },
        MarkdownBlockKind.HtmlBlock => null,
        _ => Fallback(block, supportsLinks, gridDepth),
    };

    /// <summary>
    /// Renders a block whose kind has no dedicated shape.
    /// </summary>
    /// <remarks>
    /// A container, a definition list or a footnote group still carries the author's words, and
    /// dropping it silently would lose part of an answer. Its children are rendered in place.
    /// </remarks>
    private static IRenderable? Fallback(MarkdownBlock block, bool supportsLinks, int gridDepth)
    {
        if (block.Inlines.Count > 0)
        {
            return new Markup(Inlines(block.Inlines, supportsLinks));
        }

        var children = RenderBlocks(block.Children, supportsLinks, gridDepth);
        return children.Count == 0 ? null : new Rows(children);
    }

    /// <summary>
    /// Renders a heading as a left-justified rule.
    /// </summary>
    /// <remarks>
    /// A rule rather than large text, because a terminal has one font size. The line is what
    /// separates sections when an answer scrolls past.
    /// </remarks>
    private static IRenderable Heading(MarkdownBlock block, bool supportsLinks)
    {
        var text = Inlines(block.Inlines, supportsLinks);
        return block.HeadingLevel <= 2
            ? new Rule($"[bold]{text}[/]") { Justification = Justify.Left, Style = Style.Parse("grey") }
            : new Markup($"[bold]{text}[/]");
    }

    /// <summary>
    /// Renders a fenced or indented code block inside a panel headed by its language.
    /// </summary>
    /// <remarks>
    /// The body is written as raw <see cref="Text"/>, never as markup: code is exactly the place a
    /// stray bracket is most likely, and exactly the place it must survive verbatim.
    /// </remarks>
    private static Panel CodeBlock(MarkdownBlock block)
    {
        var body = (block.Literal ?? string.Empty).TrimEnd('\n', '\r');
        var panel = new Panel(new Text(body))
        {
            Border = BoxBorder.Rounded,
            BorderStyle = Style.Parse("grey"),
            Expand = true,
        };

        return string.IsNullOrWhiteSpace(block.Info)
            ? panel
            : panel.Header($"[grey]{Markup.Escape(block.Info)}[/]");
    }

    private static Rows List(MarkdownBlock block, bool supportsLinks, int gridDepth)
    {
        var rows = new List<IRenderable>(block.Children.Count);
        var number = block.ListStart;
        var useGrid = gridDepth < MaxGridNestingDepth;

        foreach (var item in block.Children)
        {
            var marker = item.IsTaskItem
                ? item.IsChecked ? "[green]x[/]" : "[grey]o[/]"
                : block.Ordered ? $"[grey]{number}.[/]" : "[grey]-[/]";

            var content = RenderBlocks(item.Children, supportsLinks, useGrid ? gridDepth + 1 : gridDepth);
            var body = content.Count switch
            {
                0 => new Markup(Inlines(item.Inlines, supportsLinks)),
                1 => content[0],
                _ => new Rows(content),
            };

            if (useGrid)
            {
                // A grid rather than string concatenation: it keeps a wrapped continuation line aligned
                // under the text instead of under the marker.
                var grid = new Grid();
                grid.AddColumn(new GridColumn().NoWrap().PadRight(1));
                grid.AddColumn();
                grid.AddRow(new Markup(marker), body);
                rows.Add(grid);
            }
            else
            {
                rows.Add(body);
            }

            number++;
        }

        return new Rows(rows);
    }

    /// <summary>
    /// Renders a block quote, and a GitHub alert as a coloured panel.
    /// </summary>
    private static IRenderable Quote(MarkdownBlock block, bool supportsLinks, int gridDepth)
    {
        var useGrid = block.Alert is null && gridDepth < MaxGridNestingDepth;
        var body = RenderBlocks(block.Children, supportsLinks, useGrid ? gridDepth + 1 : gridDepth);
        var content = body.Count == 1 ? body[0] : new Rows(body);

        if (block.Alert is not { } severity)
        {
            if (!useGrid)
            {
                return content;
            }

            var grid = new Grid();
            grid.AddColumn(new GridColumn().NoWrap().PadRight(1));
            grid.AddColumn();
            grid.AddRow(new Markup("[grey]|[/]"), content);
            return grid;
        }

        var (title, colour) = severity switch
        {
            MarkdownAlertSeverity.Note => ("NOTE", "blue"),
            MarkdownAlertSeverity.Tip => ("TIP", "green"),
            MarkdownAlertSeverity.Important => ("IMPORTANT", "magenta"),
            MarkdownAlertSeverity.Warning => ("WARNING", "yellow"),
            MarkdownAlertSeverity.Caution => ("CAUTION", "red"),
            _ => ("NOTE", "blue"),
        };

        return new Panel(content)
        {
            Header = new PanelHeader($"[{colour} bold]{title}[/]"),
            Border = BoxBorder.Rounded,
            BorderStyle = Style.Parse(colour),
            Expand = true,
        };
    }

    private static IRenderable Table(MarkdownBlock block, bool supportsLinks, int gridDepth)
    {
        var table = new Table { Border = TableBorder.Rounded, BorderStyle = Style.Parse("grey") };
        var header = block.Children.FirstOrDefault(r => r.IsTableHeader);

        if (header is null)
        {
            // A GFM table always has a header row; without one there is nothing to key columns on,
            // so the rows are better shown as text than dropped.
            return new Rows(RenderBlocks(block.Children, supportsLinks, gridDepth));
        }

        foreach (var cell in header.Children)
        {
            table.AddColumn(new TableColumn($"[bold]{Inlines(cell.Inlines, supportsLinks)}[/]")
            {
                Alignment = cell.Alignment switch
                {
                    MarkdownTableAlignment.Center => Justify.Center,
                    MarkdownTableAlignment.Right => Justify.Right,
                    _ => Justify.Left,
                },
            });
        }

        foreach (var row in block.Children.Where(r => !r.IsTableHeader))
        {
            // A short row is padded rather than rejected: Spectre throws when a row's width differs
            // from the column count, and a model does produce ragged tables.
            var cells = new List<IRenderable>(table.Columns.Count);
            foreach (var cell in row.Children.Take(table.Columns.Count))
            {
                cells.Add(new Markup(Inlines(cell.Inlines, supportsLinks)));
            }

            while (cells.Count < table.Columns.Count)
            {
                cells.Add(new Text(string.Empty));
            }

            table.AddRow(cells);
        }

        return table;
    }

    /// <summary>
    /// Flattens an inline tree into one Spectre markup string.
    /// </summary>
    /// <param name="inlines">The runs to flatten.</param>
    /// <param name="supportsLinks">Whether the target console supports OSC 8 hyperlinks.</param>
    /// <returns>Markup safe to hand to <see cref="Markup"/>.</returns>
    private static string Inlines(IReadOnlyList<MarkdownInline> inlines, bool supportsLinks)
    {
        var builder = new System.Text.StringBuilder();
        Append(builder, inlines, supportsLinks);
        return builder.ToString();
    }

    private static void Append(System.Text.StringBuilder builder, IReadOnlyList<MarkdownInline> inlines, bool supportsLinks)
    {
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text:
                    builder.Append(Markup.Escape(inline.Text ?? string.Empty));
                    break;

                case MarkdownInlineKind.CodeSpan:
                    builder.Append("[blue]").Append(Markup.Escape(inline.Text ?? string.Empty)).Append("[/]");
                    break;

                case MarkdownInlineKind.Strong:
                    Wrap(builder, "bold", inline.Children, supportsLinks);
                    break;

                case MarkdownInlineKind.Emphasis:
                    Wrap(builder, "italic", inline.Children, supportsLinks);
                    break;

                case MarkdownInlineKind.Strikethrough:
                    Wrap(builder, "strikethrough", inline.Children, supportsLinks);
                    break;

                case MarkdownInlineKind.Highlight:
                    Wrap(builder, "black on yellow", inline.Children, supportsLinks);
                    break;

                case MarkdownInlineKind.Insertion:
                    Wrap(builder, "underline", inline.Children, supportsLinks);
                    break;

                case MarkdownInlineKind.Link:
                    Link(builder, inline, supportsLinks);
                    break;

                case MarkdownInlineKind.Image:
                    // A terminal cannot show the image, so the alt text carries the meaning and the
                    // destination is kept: dropping it would hide that anything was there at all.
                    builder.Append("[grey](image: ").Append(Markup.Escape(inline.Text ?? "untitled")).Append(")[/]");
                    break;

                case MarkdownInlineKind.SoftBreak:
                    builder.Append(' ');
                    break;

                case MarkdownInlineKind.HardBreak:
                    builder.Append('\n');
                    break;

                case MarkdownInlineKind.InlineMath:
                    builder.Append("[blue]").Append(Markup.Escape(inline.Text ?? string.Empty)).Append("[/]");
                    break;

                case MarkdownInlineKind.RawHtml:
                    break;

                case MarkdownInlineKind.FootnoteRef:
                    builder.Append("[grey][[").Append(inline.FootnoteNumber).Append("]][/]");
                    break;

                default:
                    if (inline.Children.Count > 0)
                    {
                        Append(builder, inline.Children, supportsLinks);
                    }
                    else
                    {
                        builder.Append(Markup.Escape(inline.Text ?? string.Empty));
                    }

                    break;
            }
        }
    }

    private static void Wrap(
        System.Text.StringBuilder builder,
        string style,
        IReadOnlyList<MarkdownInline> children,
        bool supportsLinks)
    {
        builder.Append('[').Append(style).Append(']');
        Append(builder, children, supportsLinks);
        builder.Append("[/]");
    }

    /// <summary>
    /// Writes a link as an OSC 8 hyperlink where the terminal supports it, or appends the
    /// destination beside the label when the terminal cannot render clickable hyperlinks.
    /// </summary>
    private static void Link(System.Text.StringBuilder builder, MarkdownInline inline, bool supportsLinks)
    {
        var destination = inline.Destination ?? string.Empty;
        var text = new System.Text.StringBuilder();
        Append(text, inline.Children, supportsLinks);
        var label = text.ToString();

        if (destination.Length == 0)
        {
            builder.Append(label);
            return;
        }

        if (supportsLinks)
        {
            builder.Append("[link=").Append(Markup.Escape(destination)).Append(']')
                .Append(label.Length == 0 ? Markup.Escape(destination) : label)
                .Append("[/]");
            return;
        }

        if (label.Length == 0)
        {
            builder.Append(Markup.Escape(destination));
            return;
        }

        builder.Append(label);
        var plainLabel = PlainText(inline.Children);
        if (!string.Equals(plainLabel, destination, StringComparison.OrdinalIgnoreCase)
            && !string.Equals("mailto:" + plainLabel, destination, StringComparison.OrdinalIgnoreCase))
        {
            builder.Append(" [grey](").Append(Markup.Escape(destination)).Append(")[/]");
        }
    }

    private static string PlainText(IReadOnlyList<MarkdownInline> inlines)
    {
        var builder = new System.Text.StringBuilder();
        AppendPlainText(builder, inlines);
        return builder.ToString();
    }

    private static void AppendPlainText(System.Text.StringBuilder builder, IReadOnlyList<MarkdownInline> inlines)
    {
        foreach (var inline in inlines)
        {
            if (inline.Text is { Length: > 0 } text)
            {
                builder.Append(text);
            }

            if (inline.Children.Count > 0)
            {
                AppendPlainText(builder, inline.Children);
            }
        }
    }
}
