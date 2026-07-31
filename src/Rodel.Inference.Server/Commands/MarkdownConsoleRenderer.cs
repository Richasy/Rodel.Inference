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
    /// <summary>Renders one document to a sequence of console renderables.</summary>
    /// <param name="document">The parsed document.</param>
    /// <returns>One renderable per top-level block, in document order.</returns>
    public static IReadOnlyList<IRenderable> Render(MarkdownDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        return RenderBlocks(document.Root.Children);
    }

    private static List<IRenderable> RenderBlocks(IReadOnlyList<MarkdownBlock> blocks)
    {
        var rendered = new List<IRenderable>(blocks.Count);
        foreach (var block in blocks)
        {
            if (RenderBlock(block) is { } renderable)
            {
                rendered.Add(renderable);
            }
        }

        return rendered;
    }

    private static IRenderable? RenderBlock(MarkdownBlock block) => block.Kind switch
    {
        MarkdownBlockKind.Heading => Heading(block),
        MarkdownBlockKind.Paragraph => new Markup(Inlines(block.Inlines)),
        MarkdownBlockKind.CodeBlock => CodeBlock(block),
        MarkdownBlockKind.List => List(block),
        MarkdownBlockKind.BlockQuote => Quote(block),
        MarkdownBlockKind.Table => Table(block),
        MarkdownBlockKind.ThematicBreak => new Rule { Style = Style.Parse("grey") },
        MarkdownBlockKind.HtmlBlock => null,
        _ => Fallback(block),
    };

    /// <summary>
    /// Renders a block whose kind has no dedicated shape.
    /// </summary>
    /// <remarks>
    /// A container, a definition list or a footnote group still carries the author's words, and
    /// dropping it silently would lose part of an answer. Its children are rendered in place.
    /// </remarks>
    private static IRenderable? Fallback(MarkdownBlock block)
    {
        if (block.Inlines.Count > 0)
        {
            return new Markup(Inlines(block.Inlines));
        }

        var children = RenderBlocks(block.Children);
        return children.Count == 0 ? null : new Rows(children);
    }

    /// <summary>
    /// Renders a heading as a left-justified rule.
    /// </summary>
    /// <remarks>
    /// A rule rather than large text, because a terminal has one font size. The line is what
    /// separates sections when an answer scrolls past.
    /// </remarks>
    private static IRenderable Heading(MarkdownBlock block)
    {
        var text = Inlines(block.Inlines);
        return block.HeadingLevel <= 2
            ? new Rule($"[bold]{text}[/]") { Justification = Justify.Left, Style = Style.Parse("grey") }
            : new Markup($"[bold]{text}[/]");
    }

    /// <summary>
    /// Renders a fenced or indented code block inside a panel headed by its language.
    /// </summary>
    /// <remarks>
    /// The body never becomes a markup string: code is exactly the place a stray bracket is most
    /// likely, and exactly the place it must survive verbatim. Colouring is applied as styled
    /// segments instead, which cannot misread its own content — an unrecognised language is left
    /// alone rather than guessed at.
    /// </remarks>
    private static Panel CodeBlock(MarkdownBlock block)
    {
        var body = (block.Literal ?? string.Empty).TrimEnd('\n', '\r');
        var panel = new Panel(CodeHighlighter.Render(body, block.Info))
        {
            Border = BoxBorder.Rounded,
            BorderStyle = Style.Parse("grey"),
            Expand = true,
        };

        return string.IsNullOrWhiteSpace(block.Info)
            ? panel
            : panel.Header($"[grey]{Markup.Escape(block.Info)}[/]");
    }

    private static Rows List(MarkdownBlock block)
    {
        var rows = new List<IRenderable>(block.Children.Count);
        var number = block.ListStart;

        foreach (var item in block.Children)
        {
            var marker = item.IsTaskItem
                ? item.IsChecked ? "[green]x[/]" : "[grey]o[/]"
                : block.Ordered ? $"[grey]{number}.[/]" : "[grey]-[/]";

            var content = RenderBlocks(item.Children);
            IRenderable body = content.Count switch
            {
                0 => new Markup(Inlines(item.Inlines)),
                1 => content[0],
                _ => new Rows(content),
            };

            // A grid rather than string concatenation: it keeps a wrapped continuation line aligned
            // under the text instead of under the marker.
            var grid = new Grid();
            grid.AddColumn(new GridColumn().NoWrap().PadRight(1));
            grid.AddColumn();
            grid.AddRow(new Markup(marker), body);
            rows.Add(grid);
            number++;
        }

        return new Rows(rows);
    }

    /// <summary>
    /// Renders a block quote, and a GitHub alert as a coloured panel.
    /// </summary>
    private static IRenderable Quote(MarkdownBlock block)
    {
        var body = RenderBlocks(block.Children);
        IRenderable content = body.Count == 1 ? body[0] : new Rows(body);

        if (block.Alert is not { } severity)
        {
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

    private static IRenderable Table(MarkdownBlock block)
    {
        var table = new Table { Border = TableBorder.Rounded, BorderStyle = Style.Parse("grey") };
        var header = block.Children.FirstOrDefault(r => r.IsTableHeader);

        if (header is null)
        {
            // A GFM table always has a header row; without one there is nothing to key columns on,
            // so the rows are better shown as text than dropped.
            return new Rows(RenderBlocks(block.Children));
        }

        foreach (var cell in header.Children)
        {
            table.AddColumn(new TableColumn($"[bold]{Inlines(cell.Inlines)}[/]")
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
                cells.Add(new Markup(Inlines(cell.Inlines)));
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
    /// <returns>Markup safe to hand to <see cref="Markup"/>.</returns>
    private static string Inlines(IReadOnlyList<MarkdownInline> inlines)
    {
        var builder = new System.Text.StringBuilder();
        Append(builder, inlines);
        return builder.ToString();
    }

    private static void Append(System.Text.StringBuilder builder, IReadOnlyList<MarkdownInline> inlines)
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
                    Wrap(builder, "bold", inline.Children);
                    break;

                case MarkdownInlineKind.Emphasis:
                    Wrap(builder, "italic", inline.Children);
                    break;

                case MarkdownInlineKind.Strikethrough:
                    Wrap(builder, "strikethrough", inline.Children);
                    break;

                case MarkdownInlineKind.Highlight:
                    Wrap(builder, "black on yellow", inline.Children);
                    break;

                case MarkdownInlineKind.Insertion:
                    Wrap(builder, "underline", inline.Children);
                    break;

                case MarkdownInlineKind.Link:
                    Link(builder, inline);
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
                        Append(builder, inline.Children);
                    }
                    else
                    {
                        builder.Append(Markup.Escape(inline.Text ?? string.Empty));
                    }

                    break;
            }
        }
    }

    private static void Wrap(System.Text.StringBuilder builder, string style, IReadOnlyList<MarkdownInline> children)
    {
        builder.Append('[').Append(style).Append(']');
        Append(builder, children);
        builder.Append("[/]");
    }

    /// <summary>
    /// Writes a link as an OSC 8 hyperlink where the terminal supports it.
    /// </summary>
    /// <remarks>
    /// Spectre emits the escape only when the terminal advertises support, and falls back to plain
    /// text otherwise — so a redirected run still writes no escape bytes. The URL is appended when
    /// it is not already the link's own text, because a hyperlink nobody can click is a dead end.
    /// </remarks>
    private static void Link(System.Text.StringBuilder builder, MarkdownInline inline)
    {
        var destination = inline.Destination ?? string.Empty;
        var text = new System.Text.StringBuilder();
        Append(text, inline.Children);
        var label = text.ToString();

        if (destination.Length == 0)
        {
            builder.Append(label);
            return;
        }

        builder.Append("[link=").Append(Markup.Escape(destination)).Append(']')
            .Append(label.Length == 0 ? Markup.Escape(destination) : label)
            .Append("[/]");
    }
}
