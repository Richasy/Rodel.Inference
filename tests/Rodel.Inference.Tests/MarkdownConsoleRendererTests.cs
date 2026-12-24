// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Markdown;
using Rodel.Inference.Server;

using Spectre.Console;
using Spectre.Console.Testing;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins what a rendered Markdown answer actually puts on the console.
/// </summary>
/// <remarks>
/// Rendering is asserted through a real Spectre console rather than by inspecting renderables, so
/// the assertions are about characters a user would see. The escaping tests matter most: a model
/// writes square brackets constantly, and Spectre's markup language claims them.
/// </remarks>
[TestClass]
public sealed class MarkdownConsoleRendererTests
{
    private static string Render(string markdown, int width = 80)
    {
        var console = new TestConsole().Width(width).EmitAnsiSequences();
        console.Profile.Capabilities.Unicode = true;

        var document = MarkdownDocument.Parse(markdown);
        foreach (var renderable in MarkdownConsoleRenderer.Render(document, supportsLinks: true))
        {
            console.Write(renderable);
        }

        return console.Output;
    }

    private static string Plain(string markdown, int width = 80)
    {
        var console = new TestConsole().Width(width);
        var document = MarkdownDocument.Parse(markdown);
        foreach (var renderable in MarkdownConsoleRenderer.Render(document, supportsLinks: false))
        {
            console.Write(renderable);
        }

        return console.Output;
    }

    // ---- Escaping ------------------------------------------------------------------------------

    [TestMethod]
    public void Render_KeepsSquareBrackets_ThatSpectreMarkupWouldOtherwiseClaim()
    {
        // `[0]`, `[1]` and `[!NOTE]` are ordinary things for a model to write. Unescaped they are
        // markup tags: the text is either swallowed or the render throws.
        var output = Plain("Index [0] then [red] then [[literal]].");

        StringAssert.Contains(output, "[0]");
        StringAssert.Contains(output, "[red]");
    }

    [TestMethod]
    public void Render_KeepsBracketsInsideACodeSpan()
    {
        var output = Plain("Call `items[0]` first.");

        StringAssert.Contains(output, "items[0]");
    }

    [TestMethod]
    public void Render_KeepsBracketsInsideAFencedBlock()
    {
        var output = Plain("```csharp\nvar x = list[0];\n```");

        StringAssert.Contains(output, "list[0]");
    }

    // ---- Blocks --------------------------------------------------------------------------------

    [TestMethod]
    public void Render_ShowsAParagraphsText()
    {
        StringAssert.Contains(Plain("Just some prose."), "Just some prose.");
    }

    [TestMethod]
    public void Render_ShowsAHeadingsText()
    {
        StringAssert.Contains(Plain("# The Heading"), "The Heading");
    }

    [TestMethod]
    public void Render_ShowsEveryListItem()
    {
        var output = Plain("- first\n- second\n- third");

        StringAssert.Contains(output, "first");
        StringAssert.Contains(output, "second");
        StringAssert.Contains(output, "third");
    }

    [TestMethod]
    public void Render_NumbersAnOrderedList()
    {
        var output = Plain("1. alpha\n2. beta");

        StringAssert.Contains(output, "1.");
        StringAssert.Contains(output, "2.");
    }

    [TestMethod]
    public void Render_ShowsATablesHeaderAndCells()
    {
        var output = Plain("| device | holds |\n| --- | --- |\n| CUDA0 | 6.1 GB |");

        StringAssert.Contains(output, "device");
        StringAssert.Contains(output, "holds");
        StringAssert.Contains(output, "CUDA0");
        StringAssert.Contains(output, "6.1 GB");
    }

    [TestMethod]
    public void Render_ShowsARaggedTableRow_RatherThanThrowing()
    {
        // A model does produce short rows, and Spectre throws when a row's width differs from the
        // column count. The missing cell is padded.
        var output = Plain("| a | b | c |\n| --- | --- | --- |\n| only |");

        StringAssert.Contains(output, "only");
    }

    [TestMethod]
    public void Render_ShowsACodeBlocksLanguage()
    {
        StringAssert.Contains(Plain("```python\nx = 1\n```"), "python");
    }

    [TestMethod]
    public void Render_ShowsAGitHubAlertsSeverityAndBody()
    {
        var output = Plain("> [!WARNING]\n> Mind the gap.");

        StringAssert.Contains(output, "WARNING");
        StringAssert.Contains(output, "Mind the gap.");
    }

    [TestMethod]
    public void Render_ShowsATaskListsState()
    {
        var output = Plain("- [x] done\n- [ ] todo");

        StringAssert.Contains(output, "done");
        StringAssert.Contains(output, "todo");
    }

    // ---- Inline styling ------------------------------------------------------------------------

    [TestMethod]
    public void Render_EmitsAnsi_ForBoldText_WhenTheConsoleSupportsIt()
    {
        var output = Render("Some **bold** text.");

        StringAssert.Contains(output, "\u001b[");
        StringAssert.Contains(output, "bold");
    }

    [TestMethod]
    public void Render_DropsTheMarkers_AroundEmphasis()
    {
        var output = Plain("Some **bold** and *italic* text.");

        Assert.IsFalse(output.Contains("**", StringComparison.Ordinal), output);
        StringAssert.Contains(output, "bold");
        StringAssert.Contains(output, "italic");
    }

    [TestMethod]
    public void Render_ShowsALinksText()
    {
        var output = Plain("See [the docs](https://example.com) for more.");

        StringAssert.Contains(output, "the docs");
        StringAssert.Contains(output, "https://example.com");
    }

    [TestMethod]
    public void Render_DoesNotDuplicateAutolinkDestination_WhenLinksAreUnsupported()
    {
        var output = Plain("Visit <https://example.com> now.");

        var first = output.IndexOf("https://example.com", StringComparison.Ordinal);
        Assert.IsTrue(first >= 0, output);
        Assert.AreEqual(-1, output.IndexOf("https://example.com", first + 1, StringComparison.Ordinal), output);
    }

    [TestMethod]
    public void Render_ShowsAnImagesAltText_BecauseATerminalCannotShowTheImage()
    {
        StringAssert.Contains(Plain("![a diagram](https://example.com/x.png)"), "a diagram");
    }

    // ---- Redirected output ---------------------------------------------------------------------

    [TestMethod]
    public void Render_WritesNoEscapeSequences_WhenTheConsoleHasNoAnsi()
    {
        // `rin run model "prompt" > out.txt` must not leave cursor codes in the file. That is
        // ollama #16785 / #16840, still open: `\x1b[<n>D` and `\x1b[K` written into a redirected
        // run's output.
        var output = Plain("""
            # Heading

            Some **bold** text and a [link](https://example.com).

            | a | b |
            | --- | --- |
            | 1 | 2 |

            ```csharp
            var x = 1;
            ```

            > [!NOTE]
            > A note.
            """);

        Assert.IsFalse(output.Contains('\u001b'), "no escape byte may reach a non-terminal");
    }

    // ---- Nothing is dropped --------------------------------------------------------------------

    [TestMethod]
    public void Render_ShowsTheContent_OfABlockKindWithNoDedicatedShape()
    {
        // A definition list has no console shape of its own; its words are still part of the answer.
        var output = Plain("Term\n\n: The definition.");

        StringAssert.Contains(output, "Term");
    }

    [TestMethod]
    public void Render_ProducesNothing_ForAnEmptyAnswer()
    {
        Assert.AreEqual(0, MarkdownConsoleRenderer.Render(MarkdownDocument.Parse(string.Empty), supportsLinks: false).Count);
    }

    // ---- Wrapping ------------------------------------------------------------------------------

    [TestMethod]
    public void Render_WrapsALongParagraph_ToTheConsoleWidth()
    {
        // Wordwrap is the first thing ollama#6374 reported broken by styling tokens as they stream.
        // Rendering a finished block hands the whole paragraph to the layout engine, which is what
        // makes wrapping work at all.
        var text = string.Join(' ', Enumerable.Repeat("word", 60));

        var output = Plain(text, width: 40);

        var lines = output.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.IsTrue(lines.Length > 1, "a 60-word paragraph must not be one line at width 40");
        foreach (var line in lines)
        {
            Assert.IsTrue(line.TrimEnd().Length <= 40, $"line exceeded the width: '{line}'");
        }
    }

    [TestMethod]
    public void Render_DoesNotSplitAWordAcrossLines()
    {
        var text = string.Join(' ', Enumerable.Repeat("indivisible", 20));

        var output = Plain(text, width: 40);

        foreach (var line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            foreach (var word in line.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                Assert.AreEqual("indivisible", word.Trim(), output);
            }
        }
    }
}
