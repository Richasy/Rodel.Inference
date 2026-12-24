// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Spectre.Console;
using Spectre.Console.Rendering;
using System.Text;

namespace Rodel.Inference.Server;

/// <summary>
/// The vocabulary this CLI draws with.
/// </summary>
/// <remarks>
/// One place, so every command looks like the same program. Two rules shape all of it.
/// <para>
/// <b>Shape carries the meaning; colour only reinforces it.</b> A bar's segments are told apart by
/// their glyph and a verdict by its mark, so the output survives a monochrome terminal, a redirected
/// file and the roughly eight percent of men who cannot separate red from green. This repository
/// already learned that once, on the tray icon, where a state living in a coloured corner badge was
/// indistinguishable at 16 pixels.
/// </para>
/// <para>
/// <b>No line ends in whitespace.</b> Padding a cell out to its column width is what a table layout
/// does, and it puts invisible spaces into every redirected file. Columns are laid out here instead,
/// against <see cref="StringExtensions.GetCellWidth"/> so a wide character counts as two, and every
/// line is trimmed before it is written.
/// </para>
/// </remarks>
internal static partial class ConsoleLayout
{
    /// <summary>The content width the right-hand metadata of a heading aligns to.</summary>
    private const int MaxContent = 78;

    /// <summary>Gets the glyphs for a console, falling back to ASCII when it cannot draw them.</summary>
    /// <param name="console">The console that will render them.</param>
    /// <returns>The glyph set to use.</returns>
    public static ConsoleGlyphs GlyphsFor(IAnsiConsole console)
    {
        ArgumentNullException.ThrowIfNull(console);
        return console.Profile.Capabilities.Unicode ? ConsoleGlyphs.Unicode : ConsoleGlyphs.Ascii;
    }

    /// <summary>
    /// Builds a section heading: a title, and optionally metadata pushed to the right.
    /// </summary>
    /// <remarks>
    /// The gap is computed from the rendered width of both sides rather than a fixed column, so a
    /// long model name pushes its metadata along instead of colliding with it. When the two cannot
    /// share a line the metadata moves to its own, indented under the title: letting the console
    /// break the line instead puts the break wherever the width happens to fall, which is usually
    /// through the middle of the name.
    /// </remarks>
    /// <param name="title">The heading, already marked up.</param>
    /// <param name="metadata">Dimmed metadata for the right-hand side, or null.</param>
    /// <param name="width">The console width to align within.</param>
    /// <returns>The heading, with no trailing whitespace on any line.</returns>
    public static IRenderable Heading(string title, string? metadata, int width)
    {
        if (string.IsNullOrEmpty(metadata))
        {
            return Line($"  [bold]{title}[/]");
        }

        var content = Math.Min(width, MaxContent);
        var used = 2 + Width(title) + Width(metadata);

        // One space is the least that still reads as two columns rather than one run-on phrase.
        if (used + 1 > content)
        {
            return new Rows(
                Line($"  [bold]{title}[/]"),
                Line($"    [grey]{metadata}[/]"));
        }

        return Line($"  [bold]{title}[/]{new string(' ', content - used)}[grey]{metadata}[/]");
    }

    /// <summary>
    /// Lays out rows of cells as aligned columns.
    /// </summary>
    /// <remarks>
    /// Written rather than delegated to <see cref="Grid"/> for one reason: a grid pads its last
    /// column out to the column width, so every short row ends in spaces that are invisible on a
    /// terminal and permanent in a file.
    /// </remarks>
    /// <param name="rows">The rows; every row should carry the same number of cells.</param>
    /// <param name="indent">Spaces before the first column.</param>
    /// <param name="gap">Spaces between columns.</param>
    /// <param name="width">The console width to wrap the final column within, or null not to wrap.</param>
    /// <returns>One renderable per row.</returns>
    public static IRenderable Columns(
        IReadOnlyList<ConsoleRow> rows, int indent = 4, int gap = 2, int? width = null)
    {
        ArgumentNullException.ThrowIfNull(rows);

        if (rows.Count == 0)
        {
            return new Rows();
        }

        var count = rows.Max(r => r.Cells.Count);
        var widths = new int[count];
        foreach (var row in rows)
        {
            for (var i = 0; i < row.Cells.Count; i++)
            {
                // The last cell is excluded from the measurement when it may wrap: its natural
                // width is whatever is left, not whatever the longest one happens to be.
                if (width is not null && i == count - 1 && row.Cells.Count == count)
                {
                    continue;
                }

                widths[i] = Math.Max(widths[i], Width(row.Cells[i].Text));
            }
        }

        // Where the final column starts, so a wrapped continuation lines up under its own text
        // rather than under the row's first character.
        var hanging = indent;
        for (var i = 0; i < count - 1; i++)
        {
            hanging += widths[i] + gap;
        }

        var available = width is { } w ? Math.Max(16, w - hanging - 1) : int.MaxValue;

        var lines = new List<IRenderable>(rows.Count);
        foreach (var row in rows)
        {
            var builder = new System.Text.StringBuilder(new string(' ', indent));
            for (var i = 0; i < row.Cells.Count; i++)
            {
                var cell = row.Cells[i];
                var last = i == row.Cells.Count - 1;
                var pad = widths[i] - Width(cell.Text);

                if (cell.RightAligned)
                {
                    builder.Append(' ', Math.Max(0, pad)).Append(cell.Text);
                }
                else if (last && width is not null)
                {
                    builder.Append(Wrap(cell.Text, available, hanging));
                }
                else
                {
                    builder.Append(cell.Text);

                    // The final column is never padded: that padding is only ever trailing space.
                    if (!last)
                    {
                        builder.Append(' ', Math.Max(0, pad));
                    }
                }

                if (!last)
                {
                    builder.Append(' ', gap);
                }
            }

            lines.Add(Line(builder.ToString()));
        }

        return new Rows(lines);
    }

    /// <summary>
    /// Breaks marked-up text at word boundaries, indenting each continuation line.
    /// </summary>
    /// <remarks>
    /// Left to the console, a long final column wraps to column zero and the row stops looking like
    /// a row — the phrase "much slower" ends up under the flag it was explaining. Breaking it here
    /// keeps the continuation under the text it continues.
    /// <para>
    /// Markup tags are carried by whole words, so a word is never split through a tag; a tag opened
    /// on one line therefore closes on the same one only if the caller wrote it that way, which is
    /// why every style in a wrapped cell is applied per phrase rather than across the whole cell.
    /// </para>
    /// </remarks>
    private static string Wrap(string markup, int available, int hanging)
    {
        if (Width(markup) <= available)
        {
            return markup;
        }

        var builder = new System.Text.StringBuilder();
        var lineWidth = 0;

        foreach (var word in Units(markup, available))
        {
            var wordWidth = Width(word);

            if (lineWidth > 0 && lineWidth + 1 + wordWidth > available)
            {
                builder.Append('\n').Append(' ', hanging);
                lineWidth = 0;
            }
            else if (lineWidth > 0)
            {
                builder.Append(' ');
                lineWidth++;
            }

            builder.Append(word);
            lineWidth += wordWidth;
        }

        return builder.ToString();
    }

    /// <summary>
    /// Splits marked-up text into the units a line break may fall between.
    /// </summary>
    /// <remarks>
    /// A styled span is kept whole where it can be, so <c>[blue]rin serve[/]</c> never breaks across
    /// two lines — the styled spans in this CLI's output are overwhelmingly commands the reader is
    /// being told to type, and a command split over a line break cannot be copied.
    /// <para>
    /// A span too long to fit a line is broken at its spaces instead, with its style re-applied to
    /// each piece. Keeping it whole regardless would push a long styled sentence past the edge and
    /// then let the console break it anywhere, which is worse than breaking it deliberately.
    /// </para>
    /// </remarks>
    private static IEnumerable<string> Units(string markup, int available)
    {
        var builder = new System.Text.StringBuilder();
        var depth = 0;
        var openedAt = -1;
        string? tag = null;

        for (var i = 0; i < markup.Length; i++)
        {
            var c = markup[i];

            if (c == '[')
            {
                // An escaped bracket is content, not a tag.
                if (i + 1 < markup.Length && markup[i + 1] == '[')
                {
                    builder.Append("[[");
                    i++;
                    continue;
                }

                var close = markup.IndexOf(']', i);
                if (close < 0)
                {
                    builder.Append(c);
                    continue;
                }

                var name = markup[(i + 1)..close];
                if (name == "/")
                {
                    depth--;
                }
                else
                {
                    if (depth == 0)
                    {
                        tag = name;
                        openedAt = builder.Length;
                    }

                    depth++;
                }

                builder.Append(markup, i, close - i + 1);
                i = close;

                if (depth == 0 && tag is not null)
                {
                    var span = builder.ToString(openedAt, builder.Length - openedAt);
                    if (Width(span) > available)
                    {
                        // Too long to keep whole: hand back the prefix, then the span's own words
                        // each carrying the style, so the break falls at a space rather than
                        // wherever the console's edge happens to land.
                        var prefix = builder.ToString(0, openedAt);
                        if (prefix.Length > 0)
                        {
                            yield return prefix;
                        }

                        foreach (var piece in span.RemoveMarkup().Split(' ', StringSplitOptions.RemoveEmptyEntries))
                        {
                            yield return $"[{tag}]{piece}[/]";
                        }

                        builder.Clear();
                    }

                    tag = null;
                    openedAt = -1;
                }

                continue;
            }

            if (c == ' ' && depth == 0)
            {
                if (builder.Length > 0)
                {
                    yield return builder.ToString();
                    builder.Clear();
                }

                continue;
            }

            builder.Append(c);
        }

        if (builder.Length > 0)
        {
            yield return builder.ToString();
        }
    }

    /// <summary>
    /// Draws a proportional bar.
    /// </summary>
    /// <remarks>
    /// A value that is present at all occupies at least one cell, so a component too small to
    /// measure still shows that it exists; a value beyond the capacity fills the bar rather than
    /// overflowing it, and the number beside it is what states the excess.
    /// </remarks>
    /// <param name="value">The amount to show.</param>
    /// <param name="capacity">The amount the bar represents when full.</param>
    /// <param name="fill">The glyph for the filled part.</param>
    /// <param name="empty">The glyph for the remainder.</param>
    /// <param name="width">The bar's width in cells.</param>
    /// <returns>The bar text.</returns>
    public static string Bar(double value, double capacity, char fill, char empty, int width = 30)
    {
        if (width <= 0)
        {
            return string.Empty;
        }

        var cells = capacity <= 0 ? 0 : (int)Math.Round(value / capacity * width);
        cells = Math.Clamp(cells, value > 0 ? 1 : 0, width);
        return new string(fill, cells) + new string(empty, width - cells);
    }

    /// <summary>Writes one line, trimmed of any trailing whitespace.</summary>
    /// <param name="markup">The marked-up text.</param>
    /// <returns>A renderable that terminates its own line.</returns>
    public static IRenderable Line(string markup) =>
        // Wrapped in Rows because a bare Markup does not terminate its line, so the next block would
        // continue on the same one.
        new Rows(new Markup(markup.TrimEnd()));

    /// <summary>
    /// Writes a sentence, breaking it at words so its continuation keeps the indent.
    /// </summary>
    /// <remarks>
    /// Left to the console a long line wraps to column zero, which reads as a new paragraph rather
    /// than a continuation — and it will happily put the break inside the command it is telling the
    /// reader to type.
    /// <para>
    /// The style is applied to each resulting line rather than around the whole sentence, because a
    /// span is treated as unbreakable: one wrapped around everything would make the whole sentence
    /// a single unit and defeat the wrapping entirely.
    /// </para>
    /// </remarks>
    /// <param name="markup">The marked-up text.</param>
    /// <param name="indent">Spaces before the first line, and before every continuation.</param>
    /// <param name="width">The console width to break within.</param>
    /// <param name="style">A style to apply to each line, or null for none.</param>
    /// <returns>The wrapped text, with no trailing whitespace on any line.</returns>
    public static IRenderable Wrapped(string markup, int indent, int width, string? style = null)
    {
        // One column short of the width: a line that exactly fills the console still costs a wrap,
        // because the cursor has already moved on by the time the next character is written.
        var available = Math.Max(16, width - indent - 1);
        var wrapped = Wrap(markup, available, indent);

        if (style is null)
        {
            return Line(new string(' ', indent) + wrapped);
        }

        var padding = new string(' ', indent);
        var lines = wrapped.Split('\n')
            .Select(line => padding + $"[{style}]{line.TrimStart()}[/]");

        return new Rows(lines.Select(Line));
    }

    /// <summary>
    /// Marks up any command the text tells the reader to type.
    /// </summary>
    /// <remarks>
    /// Two things at once, and they are the same thing: the command becomes visible as something to
    /// act on, and because a styled span is never broken across a line, it stays copyable. The
    /// alternative was every call site marking its own commands, which is the sort of rule that gets
    /// followed for a while.
    /// </remarks>
    /// <param name="text">Plain text, already escaped.</param>
    /// <returns>The text with each command styled.</returns>
    public static string Commands(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return CommandPattern().Replace(text, match => $"[blue]{match.Value}[/]");
    }

    /// <summary>
    /// Matches this CLI's own commands where they are quoted in prose.
    /// </summary>
    /// <remarks>
    /// Deliberately narrow: the executable's name followed by a subcommand and its arguments, up to
    /// the end of the sentence. Anything looser starts styling ordinary words that happen to follow
    /// the word "rin".
    /// </remarks>
    [System.Text.RegularExpressions.GeneratedRegex(@"\brin(?: [a-z][\w-]*)+(?: [^\s.,;]+)*")]
    private static partial System.Text.RegularExpressions.Regex CommandPattern();

    /// <summary>The rendered width of marked-up text, counting a wide character as two cells.</summary>
    /// <param name="markup">The text, which may contain markup tags.</param>
    /// <returns>The number of terminal cells it occupies.</returns>
    public static int Width(string markup) => markup.RemoveMarkup().GetCellWidth();

    /// <summary>
    /// Builds the chat prompt's markup, one colour per mark.
    /// </summary>
    /// <param name="glyphs">The glyph set in use.</param>
    /// <param name="colour">Whether the terminal can show colour at all.</param>
    /// <returns>Markup for the prompt, with no trailing space.</returns>
    /// <remarks>
    /// <para>
    /// A pure function because the alternative is a format string built inline in the chat loop,
    /// where the one thing worth asserting — that the marks survive when the colour does not — can
    /// only be checked by running a conversation.
    /// </para>
    /// <para>
    /// The colours are applied per mark rather than to the whole run, which is what makes it a
    /// gradient rather than three marks in one colour. Fewer colours than marks would leave the
    /// tail undrawn, so the sequence is cycled rather than indexed past its end.
    /// </para>
    /// </remarks>
    public static string PromptMarkup(ConsoleGlyphs glyphs, bool colour)
    {
        ArgumentNullException.ThrowIfNull(glyphs);

        if (!colour)
        {
            return Markup.Escape(glyphs.Prompt);
        }

        var colours = ConsoleGlyphs.PromptColours;
        var builder = new StringBuilder(glyphs.Prompt.Length * 16);

        // Enumerated by text element rather than by char: the marks are single-scalar today, and
        // indexing a string by char is how a glyph set that later carries a surrogate pair or a
        // combining mark comes to be drawn in half.
        var enumerator = System.Globalization.StringInfo.GetTextElementEnumerator(glyphs.Prompt);
        var index = 0;

        while (enumerator.MoveNext())
        {
            builder
                .Append('[')
                .Append(colours[index % colours.Count])
                .Append(']')
                .Append(Markup.Escape((string)enumerator.Current))
                .Append("[/]");

            index++;
        }

        return builder.ToString();
    }

    /// <summary>
    /// Shortens a long path or URL through the middle.
    /// </summary>
    /// <remarks>
    /// A value with no spaces in it cannot be wrapped at a word, so a console breaks it wherever the
    /// line ends — and when it does not even fit after the indent, it emits the indent, a line break
    /// and then the broken value, leaving a blank-looking line above it. Both ends carry the meaning
    /// here: the host or drive says where it is, the last segment says what it is.
    /// </remarks>
    /// <param name="value">The path or URL.</param>
    /// <param name="max">The widest it may be.</param>
    /// <returns>The value, or a shortened form of it.</returns>
    public static string Ellipsis(string value, int max)
    {
        ArgumentNullException.ThrowIfNull(value);

        if (max < 8 || value.GetCellWidth() <= max)
        {
            return value;
        }

        // Measure and slice by Unicode text element and terminal cell width rather than UTF-16 char
        // index so CJK paths, emoji surrogate pairs and combining marks never split or throw.
        var elements = new List<(string Text, int Width)>();
        var enumerator = System.Globalization.StringInfo.GetTextElementEnumerator(value);
        while (enumerator.MoveNext())
        {
            var element = (string)enumerator.Current;
            elements.Add((element, element.GetCellWidth()));
        }

        const int ellipsisWidth = 3;
        var budget = max - ellipsisWidth;

        // Two thirds to the tail: the file name is what identifies the thing, and the host or drive
        // only has to be recognisable.
        var tailBudget = budget * 2 / 3;
        var headBudget = budget - tailBudget;

        var headCount = 0;
        var headWidth = 0;
        while (headCount < elements.Count && headWidth + elements[headCount].Width <= headBudget)
        {
            headWidth += elements[headCount].Width;
            headCount++;
        }

        var tailLimit = budget - headWidth;
        var tailStart = elements.Count;
        var tailWidth = 0;
        while (tailStart > headCount && tailWidth + elements[tailStart - 1].Width <= tailLimit)
        {
            tailStart--;
            tailWidth += elements[tailStart].Width;
        }

        var result = new StringBuilder(value.Length);
        for (var i = 0; i < headCount; i++)
        {
            result.Append(elements[i].Text);
        }

        result.Append("...");

        for (var i = tailStart; i < elements.Count; i++)
        {
            result.Append(elements[i].Text);
        }

        return result.ToString();
    }
}

/// <summary>One row of laid-out cells.</summary>
/// <param name="Cells">The row's cells, left to right.</param>
internal sealed record ConsoleRow(IReadOnlyList<ConsoleCell> Cells)
{
    /// <summary>Builds a row from cells.</summary>
    /// <param name="cells">The cells.</param>
    /// <returns>The row.</returns>
    public static ConsoleRow Of(params ConsoleCell[] cells) => new(cells);
}

/// <summary>One laid-out cell.</summary>
/// <param name="Text">The marked-up text.</param>
/// <param name="RightAligned">Whether the cell is padded on the left instead of the right.</param>
internal readonly record struct ConsoleCell(string Text, bool RightAligned = false)
{
    /// <summary>A left-aligned cell.</summary>
    /// <param name="text">The marked-up text.</param>
    /// <returns>The cell.</returns>
    public static ConsoleCell Left(string text) => new(text);

    /// <summary>A right-aligned cell, for a number or a size.</summary>
    /// <param name="text">The marked-up text.</param>
    /// <returns>The cell.</returns>
    public static ConsoleCell Right(string text) => new(text, RightAligned: true);
}

/// <summary>
/// The marks and bar glyphs, in a form the terminal can actually draw.
/// </summary>
/// <param name="Ok">A satisfied condition.</param>
/// <param name="Warn">A condition that works but costs something.</param>
/// <param name="Bad">A failed condition.</param>
/// <param name="Primary">The first band of a bar.</param>
/// <param name="Secondary">The second band of a bar.</param>
/// <param name="Tertiary">The third band of a bar.</param>
/// <param name="Empty">The unused remainder of a bar.</param>
/// <param name="Separator">The mark between items on one line.</param>
/// <param name="Prompt">The mark that invites the next chat turn.</param>
internal sealed record ConsoleGlyphs(
    string Ok,
    string Warn,
    string Bad,
    char Primary,
    char Secondary,
    char Tertiary,
    char Empty,
    string Separator,
    string Prompt)
{
    /// <summary>The glyphs for a terminal that can draw them.</summary>
    public static ConsoleGlyphs Unicode { get; } = new("✓", "!", "✗", '█', '▓', '▒', '·', "·", "❯❯❯");

    /// <summary>
    /// The fallback for a terminal that cannot.
    /// </summary>
    /// <remarks>
    /// The bands stay distinguishable without colour here too — <c>#</c>, <c>=</c> and <c>-</c> are
    /// three different shapes, not three shades.
    /// </remarks>
    public static ConsoleGlyphs Ascii { get; } = new("+", "!", "x", '#', '=', '-', '.', "-", ">>>");

    /// <summary>
    /// The colours the prompt's marks are drawn in, darkest first.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Cool tones on purpose. This CLI already spends red, amber and green on meaning — a failed
    /// condition, one that costs something, and a satisfied one — so a prompt drawn in those would
    /// put the failure colour where a user types. Blue through cyan is the one range left unspoken
    /// for, and it is what the command hints are already written in.
    /// </para>
    /// <para>
    /// One colour per mark, so the sequence has to be as long as the prompt. A terminal with a
    /// small palette collapses them toward each other and a terminal with none drops them
    /// entirely; both leave three marks that still read as a prompt, which is the point of the
    /// glyph carrying the shape and the colour carrying nothing but emphasis.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<string> PromptColours { get; } = ["#4b8bff", "#3fc7ff", "#3ff0d0"];
}
