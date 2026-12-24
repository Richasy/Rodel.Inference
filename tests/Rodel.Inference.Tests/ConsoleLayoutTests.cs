// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

using Spectre.Console;
using Spectre.Console.Testing;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins how this CLI draws.
/// </summary>
/// <remarks>
/// Two properties hold for every command, and neither is visible on a terminal — which is exactly
/// why they need asserting. Nothing may end a line in whitespace, because that is what reaches a
/// redirected file; and the output has to remain readable with no colour at all, because a pipe, a
/// plain terminal and a reader who cannot separate red from green all get the same bytes.
/// </remarks>
[TestClass]
public sealed class ConsoleLayoutTests
{
    private static string Render(IEnumerable<Spectre.Console.Rendering.IRenderable> renderables, int width = 80)
    {
        var console = new TestConsole().Width(width);
        foreach (var renderable in renderables)
        {
            console.Write(renderable);
        }

        return console.Output;
    }

    private static IEnumerable<string> LinesOf(string output) =>
        output.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');

    // ---- No line ends in whitespace ------------------------------------------------------------

    [TestMethod]
    public void Columns_NeverEndsALineInWhitespace()
    {
        // A grid pads its final column out to the column width, which is invisible on a terminal and
        // permanent in a file. This is why the columns are laid out by hand.
        var rows = new[]
        {
            ConsoleRow.Of(ConsoleCell.Left("short"), ConsoleCell.Right("1 GB"), ConsoleCell.Left("a")),
            ConsoleRow.Of(ConsoleCell.Left("much longer name"), ConsoleCell.Right("22 GB"), ConsoleCell.Left("a much longer note")),
        };

        var output = Render([ConsoleLayout.Columns(rows)]);

        foreach (var line in LinesOf(output).Where(l => l.Length > 0))
        {
            Assert.AreEqual(line.TrimEnd(), line, $"line ended in whitespace: '{line}'");
        }
    }

    [TestMethod]
    public void Columns_AlignsEveryRowToTheWidestCell()
    {
        var rows = new[]
        {
            ConsoleRow.Of(ConsoleCell.Left("a"), ConsoleCell.Left("first")),
            ConsoleRow.Of(ConsoleCell.Left("much-longer"), ConsoleCell.Left("second")),
        };

        var lines = LinesOf(Render([ConsoleLayout.Columns(rows)])).Where(l => l.Length > 0).ToArray();

        Assert.AreEqual(2, lines.Length);
        Assert.AreEqual(lines[0].IndexOf("first", StringComparison.Ordinal), lines[1].IndexOf("second", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Heading_NeverEndsALineInWhitespace()
    {
        var output = Render([ConsoleLayout.Heading("Memory", "ctx 40960", 80)]);

        foreach (var line in LinesOf(output).Where(l => l.Length > 0))
        {
            Assert.AreEqual(line.TrimEnd(), line, $"line ended in whitespace: '{line}'");
        }
    }

    [TestMethod]
    public void Heading_MovesTheMetadataToItsOwnLine_WhenTheyCannotShareOne()
    {
        // Letting the console break the line instead puts the break wherever the width happens to
        // fall, which for a model reference is usually through the middle of the name.
        var title = new string('m', 60);
        var lines = LinesOf(Render([ConsoleLayout.Heading(title, "some rather long metadata", 80)]))
            .Where(l => l.Trim().Length > 0)
            .ToArray();

        Assert.AreEqual(2, lines.Length, string.Join(" | ", lines));
        StringAssert.Contains(lines[0], title);
        StringAssert.Contains(lines[1], "some rather long metadata");
    }

    // ---- Wrapping ------------------------------------------------------------------------------

    [TestMethod]
    public void Columns_IndentsAWrappedFinalColumnUnderItself()
    {
        // Left to the console, a long final column wraps to column zero and the row stops looking
        // like a row: the continuation ends up under the flag it was explaining.
        var rows = new[]
        {
            ConsoleRow.Of(
                ConsoleCell.Left("--ctx 65536"),
                ConsoleCell.Right("14.3 GB"),
                ConsoleCell.Left("fits but remembers far fewer tokens than the model was trained for, which matters")),
        };

        var lines = LinesOf(Render([ConsoleLayout.Columns(rows, width: 80)]))
            .Where(l => l.Trim().Length > 0)
            .ToArray();

        Assert.IsTrue(lines.Length > 1, "the note should have wrapped");

        var start = lines[0].IndexOf("fits", StringComparison.Ordinal);
        Assert.IsTrue(start > 0);
        Assert.AreEqual(start, lines[1].Length - lines[1].TrimStart().Length, $"continuation not aligned: '{lines[1]}'");
    }

    [TestMethod]
    public void Wrapped_NeverBreaksACommandAcrossLines()
    {
        // A styled span is one unit, and the styled spans in this CLI are overwhelmingly commands
        // the reader is being told to type. Split over a line break, one cannot be copied.
        var text = ConsoleLayout.Commands(
            "running in a private worker: no service is running. Start one with: rin serve");

        var lines = LinesOf(Render([ConsoleLayout.Wrapped(text, indent: 4, width: 80, style: "grey")]))
            .Where(l => l.Trim().Length > 0)
            .ToArray();

        Assert.IsTrue(lines.Length > 1, "the sentence should have wrapped");
        Assert.IsTrue(
            lines.Any(l => l.Contains("rin serve", StringComparison.Ordinal)),
            string.Join(" | ", lines));
    }

    [TestMethod]
    public void Wrapped_IndentsEveryContinuationLine()
    {
        var text = string.Join(' ', Enumerable.Repeat("word", 40));

        var lines = LinesOf(Render([ConsoleLayout.Wrapped(text, indent: 4, width: 40, style: "grey")]))
            .Where(l => l.Trim().Length > 0)
            .ToArray();

        Assert.IsTrue(lines.Length > 1);
        foreach (var line in lines)
        {
            Assert.AreEqual(4, line.Length - line.TrimStart().Length, $"lost the indent: '{line}'");
            Assert.AreEqual(line.TrimEnd(), line, $"line ended in whitespace: '{line}'");
        }
    }

    [TestMethod]
    public void Wrapped_BreaksASpanTooLongToKeepWhole()
    {
        // Keeping a styled span whole regardless of length would push it past the edge and let the
        // console break it anywhere. Too long to fit means it is broken deliberately, at a space,
        // with its style re-applied to each piece.
        var text = "[grey]" + string.Join(' ', Enumerable.Repeat("word", 40)) + "[/]";

        var lines = LinesOf(Render([ConsoleLayout.Wrapped(text, indent: 4, width: 40)]))
            .Where(l => l.Trim().Length > 0)
            .ToArray();

        Assert.IsTrue(lines.Length > 1, "the span should have been broken");
        foreach (var line in lines)
        {
            Assert.IsTrue(line.Length <= 40, $"line exceeded the width: '{line}'");
        }
    }

    [TestMethod]
    public void Commands_StylesThisCliSOwnCommands()
    {
        var marked = ConsoleLayout.Commands("start one with: rin serve --port 11922");

        StringAssert.Contains(marked, "[blue]rin serve --port 11922[/]");
    }

    [TestMethod]
    public void Commands_LeavesOrdinaryProseAlone()
    {
        const string Prose = "the model was already in the store";

        Assert.AreEqual(Prose, ConsoleLayout.Commands(Prose));
    }

    // ---- Long values ---------------------------------------------------------------------------

    [TestMethod]
    public void Ellipsis_KeepsBothEnds_OfAPathThatCannotFit()
    {
        const string Path = @"C:\Users\someone\AppData\Local\Rodel.Inference\runtimes\llama\b10180-win-cuda-13.3-x64";

        var shortened = ConsoleLayout.Ellipsis(Path, 50);

        Assert.AreEqual(50, shortened.Length);
        StringAssert.StartsWith(shortened, @"C:\Users");
        StringAssert.EndsWith(shortened, "cuda-13.3-x64");
    }

    [TestMethod]
    public void Ellipsis_LeavesAValueThatAlreadyFits()
    {
        Assert.AreEqual("short", ConsoleLayout.Ellipsis("short", 50));
    }

    [TestMethod]
    public void Ellipsis_HandlesCjkPaths_ByTerminalCellWidthWithoutThrowing()
    {
        // Previously sliced by UTF-16 char count while measuring cell width: for 12 CJK chars
        // (24 cells) at max=23, tail=(23-3)*2/3=13 > Length=12 threw ArgumentOutOfRangeException.
        const string Cjk = "一二三四五六七八九十十一";

        var shortened = ConsoleLayout.Ellipsis(Cjk, 23);

        Assert.IsLessThanOrEqualTo(23, shortened.GetCellWidth(), shortened);
        StringAssert.Contains(shortened, "...");
        StringAssert.StartsWith(shortened, "一");
        StringAssert.EndsWith(shortened, "十一");
    }

    [TestMethod]
    public void Ellipsis_HandlesEmojiSurrogatePairs_WithoutSplitting()
    {
        const string Emojis = @"C:\模型\🚀🔥✨🌟💫🎉\weights-😀😁😂🤣😃😄.gguf";

        for (var max = 8; max <= Emojis.GetCellWidth() + 2; max++)
        {
            var shortened = ConsoleLayout.Ellipsis(Emojis, max);

            Assert.IsLessThanOrEqualTo(max, shortened.GetCellWidth(), $"width={max}: '{shortened}'");
            for (var i = 0; i < shortened.Length; i++)
            {
                if (char.IsHighSurrogate(shortened[i]))
                {
                    Assert.IsTrue(
                        i + 1 < shortened.Length && char.IsLowSurrogate(shortened[i + 1]),
                        $"unpaired high surrogate at {i} for width={max}: '{shortened}'");
                    i++;
                }
                else
                {
                    Assert.IsFalse(
                        char.IsLowSurrogate(shortened[i]),
                        $"unpaired low surrogate at {i} for width={max}: '{shortened}'");
                }
            }
        }
    }

    [TestMethod]
    public void Ellipsis_HandlesCombiningMarks_WithoutDetachingFromBase()
    {
        // Decomposed e + combining acute accent must stay together as one text element.
        var combined = string.Concat(Enumerable.Repeat("e\u0301", 20));

        for (var max = 8; max <= 22; max++)
        {
            var shortened = ConsoleLayout.Ellipsis(combined, max);

            Assert.IsLessThanOrEqualTo(max, shortened.GetCellWidth(), $"width={max}: '{shortened}'");
            Assert.IsFalse(shortened.StartsWith('\u0301'), $"detached leading combining mark for width={max}");
            Assert.IsFalse(shortened.Contains("...\u0301", StringComparison.Ordinal), $"detached post-ellipsis combining mark for width={max}");
        }
    }

    [TestMethod]
    public void Ellipsis_HandlesMixedAsciiCjkAndEmojiAcrossEveryWidth()
    {
        const string Mixed = @"C:\Users\中文目录\🚀模型\Qwen3-推理模型-Q4_K_M.gguf";

        for (var max = 8; max <= Mixed.GetCellWidth(); max++)
        {
            var shortened = ConsoleLayout.Ellipsis(Mixed, max);
            Assert.IsLessThanOrEqualTo(max, shortened.GetCellWidth(), $"width={max}: '{shortened}'");
            if (max < Mixed.GetCellWidth())
            {
                StringAssert.Contains(shortened, "...");
            }
        }
    }

    // ---- Monochrome ----------------------------------------------------------------------------

    [TestMethod]
    public void Glyphs_DistinguishTheThreeStatesWithoutColour()
    {
        // Roughly eight percent of men cannot separate red from green, and a redirected file has no
        // colour at all. The mark has to differ, not just its colour.
        foreach (var glyphs in new[] { ConsoleGlyphs.Unicode, ConsoleGlyphs.Ascii })
        {
            var marks = new[] { glyphs.Ok, glyphs.Warn, glyphs.Bad };
            Assert.AreEqual(3, marks.Distinct(StringComparer.Ordinal).Count(), "the three marks must differ");
        }
    }

    [TestMethod]
    public void Glyphs_DistinguishTheBarBandsWithoutColour()
    {
        foreach (var glyphs in new[] { ConsoleGlyphs.Unicode, ConsoleGlyphs.Ascii })
        {
            var bands = new[] { glyphs.Primary, glyphs.Secondary, glyphs.Tertiary, glyphs.Empty };
            Assert.AreEqual(4, bands.Distinct().Count(), "the bands must differ by shape, not by colour");
        }
    }

    [TestMethod]
    public void GlyphsFor_FallsBackToAscii_WhenTheConsoleCannotDrawUnicode()
    {
        var console = new TestConsole();
        console.Profile.Capabilities.Unicode = false;

        Assert.AreEqual(ConsoleGlyphs.Ascii, ConsoleLayout.GlyphsFor(console));
    }

    [TestMethod]
    public void Glyphs_HaveAChatPromptInBothSets()
    {
        // The chat prompt goes through the same fallback as everything else, so a terminal that
        // cannot draw `❯` is not left with a replacement character where its input goes — which is
        // the one glyph a user has to look at on every single turn.
        Assert.AreEqual("❯❯❯", ConsoleGlyphs.Unicode.Prompt);
        Assert.AreEqual(">>>", ConsoleGlyphs.Ascii.Prompt);
        Assert.IsTrue(ConsoleGlyphs.Ascii.Prompt.All(char.IsAscii));
    }

    [TestMethod]
    public void PromptMarkup_ColoursEachMarkSeparately()
    {
        // One colour per mark is what makes it a gradient rather than three marks in one colour.
        var markup = ConsoleLayout.PromptMarkup(ConsoleGlyphs.Unicode, colour: true);

        foreach (var colour in ConsoleGlyphs.PromptColours)
        {
            StringAssert.Contains(markup, $"[{colour}]");
        }

        Assert.AreEqual(3, markup.Split("[/]").Length - 1);
    }

    [TestMethod]
    public void PromptMarkup_KeepsEveryMarkWhenThereIsNoColour()
    {
        // Colour is emphasis and the glyph is the meaning: a terminal with no palette, and a
        // redirected transcript, still get a prompt. This is the same rule the status marks follow.
        foreach (var glyphs in new[] { ConsoleGlyphs.Unicode, ConsoleGlyphs.Ascii })
        {
            var plain = ConsoleLayout.PromptMarkup(glyphs, colour: false);

            Assert.AreEqual(glyphs.Prompt, plain);
            Assert.IsFalse(plain.Contains('[', StringComparison.Ordinal));
        }
    }

    [TestMethod]
    public void PromptMarkup_HasAColourForEveryMark()
    {
        // Fewer colours than marks would leave the tail undrawn. Asserted rather than assumed,
        // because the two are declared separately and nothing else would notice them diverging.
        Assert.IsGreaterThanOrEqualTo(
            ConsoleGlyphs.Unicode.Prompt.Length,
            ConsoleGlyphs.PromptColours.Count);
    }

    [TestMethod]
    public void PromptMarkup_RendersThreeDistinctColoursToATerminal()
    {
        // The markup having three colour tags is not the same as a terminal receiving three
        // colours; Spectre is what turns one into the other, and a palette it cannot honour would
        // collapse them silently. Rendered here with truecolor and counted from the escape bytes.
        var writer = new StringWriter();
        var console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(writer),
            Ansi = AnsiSupport.Yes,
            ColorSystem = ColorSystemSupport.TrueColor,
        });

        console.Markup(ConsoleLayout.PromptMarkup(ConsoleGlyphs.Unicode, colour: true));

        var foregrounds = System.Text.RegularExpressions.Regex
            .Matches(writer.ToString(), @"\x1b\[38;2;(\d+;\d+;\d+)m")
            .Select(match => match.Groups[1].Value)
            .ToList();

        Assert.HasCount(3, foregrounds);
        Assert.AreEqual(3, foregrounds.Distinct(StringComparer.Ordinal).Count());
    }

    [TestMethod]
    public void PromptColours_AvoidTheOnesThatAlreadyMeanSomething()
    {
        // Red, amber and green are spent on a failed condition, one that costs something, and a
        // satisfied one. A prompt drawn in those would put the failure colour where a user types.
        foreach (var colour in ConsoleGlyphs.PromptColours)
        {
            var value = Convert.ToInt32(colour.TrimStart('#'), 16);
            var red = (value >> 16) & 0xFF;
            var green = (value >> 8) & 0xFF;
            var blue = value & 0xFF;

            Assert.IsGreaterThan(red, blue, $"{colour} should be a cool tone");
            Assert.IsGreaterThanOrEqualTo(red, green, $"{colour} should not read as amber or red");
        }
    }

    // ---- Bars ----------------------------------------------------------------------------------

    [TestMethod]
    public void Bar_ShowsAtLeastOneCell_ForAValueTooSmallToMeasure()
    {
        // A component that exists but rounds to nothing should still say that it exists.
        var bar = ConsoleLayout.Bar(1, 100000, '#', '.', width: 10);

        StringAssert.StartsWith(bar, "#");
        Assert.AreEqual(10, bar.Length);
    }

    [TestMethod]
    public void Bar_ShowsNothing_ForZero()
    {
        Assert.AreEqual(new string('.', 10), ConsoleLayout.Bar(0, 100, '#', '.', width: 10));
    }

    [TestMethod]
    public void Bar_FillsButNeverExceeds_WhenTheValueIsOverCapacity()
    {
        var bar = ConsoleLayout.Bar(500, 100, '#', '.', width: 10);

        Assert.AreEqual(new string('#', 10), bar);
    }

    [TestMethod]
    public void Width_CountsAWideCharacterAsTwoCells()
    {
        // A model or device name can be non-ASCII, and a column measured in char counts would put
        // every later column out of line on exactly those rows.
        Assert.AreEqual(4, ConsoleLayout.Width("显卡"));
        Assert.AreEqual(4, ConsoleLayout.Width("[bold]显卡[/]"));
    }
}
