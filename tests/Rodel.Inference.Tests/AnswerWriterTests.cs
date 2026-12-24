// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins what a streamed answer puts on the console, and what it puts in a file.
/// </summary>
/// <remarks>
/// The two are deliberately different. A terminal gets the answer rendered; anything else gets the
/// model's Markdown through untouched, because <c>rin run model "prompt" &gt; answer.md</c> wants
/// the answer rather than a drawing of it.
/// </remarks>
[TestClass]
public sealed class AnswerWriterTests
{
    private static (AnswerWriter Writer, StringWriter Output) Create(bool render)
    {
        var output = new StringWriter();
        return (new AnswerWriter(output, render, showThinking: false, spinnerLabel: "generating"), output);
    }

    private static (AnswerWriter Writer, StringWriter Output) Create(
        bool render, ThinkingDisplay mode, string spinnerLabel = "generating")
    {
        var output = new StringWriter();
        return (
            new AnswerWriter(
                output,
                render,
                ThinkingDisplayPolicy.ShouldShow(mode, render),
                spinnerLabel),
            output);
    }

    // ---- Redirected ----------------------------------------------------------------------------

    [TestMethod]
    public void Text_PassesMarkdownThroughUnchanged_WhenNotRendering()
    {
        const string Answer = "# Heading\n\nSome **bold** text.\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n";
        var (writer, output) = Create(render: false);

        foreach (var character in Answer)
        {
            writer.Text(character.ToString());
        }

        writer.Complete();

        StringAssert.StartsWith(output.ToString(), Answer);
    }

    [TestMethod]
    public void Text_WritesNoEscapeSequences_WhenNotRendering()
    {
        // ollama #16785 / #16840: a redirected run ends up holding `\x1b[<n>D` and `\x1b[K`.
        var (writer, output) = Create(render: false);

        writer.Text("# Heading\n\n**bold** and `code`\n\n> [!NOTE]\n> A note.\n");
        writer.Complete();

        Assert.IsFalse(output.ToString().Contains('\u001b'), output.ToString());
    }

    [TestMethod]
    public void Reasoning_WritesNothingIntoARedirectedStream_ByDefault()
    {
        // `rin run model "p" > answer.md` is asking for the answer. Auto is the only mode that
        // reads the destination, and this is the destination it reads.
        var (writer, output) = Create(render: false, ThinkingDisplay.Auto);

        writer.Begin();
        writer.Reasoning("Let me work through this carefully.");
        writer.Text("42\n\n");
        writer.Complete();

        Assert.IsFalse(output.ToString().Contains("carefully", StringComparison.Ordinal), output.ToString());
        Assert.IsFalse(output.ToString().Contains("thinking", StringComparison.Ordinal), output.ToString());
    }

    [TestMethod]
    public void Reasoning_WritesIntoARedirectedStream_WhenAlwaysWasAsked()
    {
        // The escape hatch for archiving a model's reasoning. It is the mode that ignores the
        // destination, which is the whole reason it is a mode and not the default.
        var (writer, output) = Create(render: false, ThinkingDisplay.Always);

        writer.Begin();
        writer.Reasoning("Let me work through this carefully.");
        writer.Text("42\n\n");
        writer.Complete();

        var text = output.ToString();
        Assert.IsTrue(text.Contains("carefully", StringComparison.Ordinal), text);

        // Still the model's own words rather than a rendering, and still no terminal bytes.
        Assert.IsFalse(text.Contains('\u001b'), text);
    }

    [TestMethod]
    public void Reasoning_WritesNothing_WhenNever()
    {
        var (writer, output) = Create(render: true, ThinkingDisplay.Never);

        writer.Begin();
        writer.Reasoning("Let me work through this carefully.");
        writer.Complete();

        Assert.IsFalse(output.ToString().Contains("carefully", StringComparison.Ordinal), output.ToString());
    }

    [TestMethod]
    public void Spinner_WritesNothingIntoARedirectedStream()
    {
        // A spinner in a file is ollama#4686, where the frames and a console-mode error land in the
        // user's output. Asserted even under `always`, because forcing the reasoning into a file is
        // not a request for the animation that accompanied it.
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();
        using var writer = new AnswerWriter(
            output,
            render: false,
            ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Always, rendering: false),
            "generating",
            clock);

        writer.Begin();
        Assert.AreEqual(0, clock.CreatedTimerCount);
        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds * 3));
        writer.Complete();

        Assert.AreEqual(string.Empty, output.ToString());
    }

    [TestMethod]
    public void Complete_WritesNothing_ForAnAnswerThatProducedNoText()
    {
        var (writer, output) = Create(render: false);

        writer.Complete();

        Assert.AreEqual(string.Empty, output.ToString());
    }

    // ---- Rendered ------------------------------------------------------------------------------

    [TestMethod]
    public void Text_RendersABlock_OnceItIsComplete()
    {
        var (writer, output) = Create(render: true);

        writer.Text("A finished paragraph.\n\n");

        StringAssert.Contains(output.ToString(), "A finished paragraph.");
    }

    [TestMethod]
    public void Text_RendersNothing_WhileTheBlockIsStillOpen()
    {
        var (writer, output) = Create(render: true);

        writer.Text("A partial senten");

        Assert.AreEqual(string.Empty, output.ToString());
    }

    [TestMethod]
    public void Complete_RendersTheTail_WhenTheAnswerEndedMidBlock()
    {
        var (writer, output) = Create(render: true);
        writer.Text("The last words with no trailing blank line.");

        writer.Complete();

        StringAssert.Contains(output.ToString(), "The last words");
    }

    [TestMethod]
    public void Complete_RendersAnUnclosedFence_RatherThanLosingIt()
    {
        var (writer, output) = Create(render: true);
        writer.Text("```csharp\nvar truncated = 1;");

        writer.Complete();

        StringAssert.Contains(output.ToString(), "var truncated = 1;");
    }

    [TestMethod]
    public void Text_RendersATable_ThatArrivedOneCharacterAtATime()
    {
        // The whole point of holding a block: a table streamed token by token is only a table once
        // its delimiter row has arrived, and a console cannot go back and redraw the header.
        const string Answer = "| device | holds |\n| --- | --- |\n| CUDA0 | 6.1 GB |\n\n";
        var (writer, output) = Create(render: true);

        foreach (var character in Answer)
        {
            writer.Text(character.ToString());
        }

        writer.Complete();

        var text = output.ToString();
        StringAssert.Contains(text, "device");
        StringAssert.Contains(text, "CUDA0");

        // A rendered table is drawn; a paragraph of pipes would not be.
        StringAssert.Contains(text, "│");
    }

    [TestMethod]
    public void Text_KeepsSquareBrackets_ThatMarkupWouldOtherwiseClaim()
    {
        var (writer, output) = Create(render: true);

        writer.Text("Index [0] and list[1] survive.\n\n");

        var text = output.ToString();
        StringAssert.Contains(text, "[0]");
        StringAssert.Contains(text, "list[1]");
    }

    [TestMethod]
    public void Tool_NamesTheToolThatWasCalled()
    {
        var (writer, output) = Create(render: true);

        writer.Tool("get_weather");

        StringAssert.Contains(output.ToString(), "get_weather");
    }

    // ---- Channel ordering ----------------------------------------------------------------------

    [TestMethod]
    public void Tool_FlushesPendingRenderedText_BeforeWritingToolNotice()
    {
        var (writer, output) = Create(render: true);

        writer.Text("Let me check the forecast.");
        writer.Tool("get_weather");
        writer.Text("It is sunny.\n\n");
        writer.Complete();

        var text = output.ToString();
        var beforeIndex = text.IndexOf("Let me check the forecast.", StringComparison.Ordinal);
        var toolIndex = text.IndexOf("[tool: get_weather]", StringComparison.Ordinal);
        var afterIndex = text.IndexOf("It is sunny.", StringComparison.Ordinal);

        Assert.IsTrue(beforeIndex >= 0, text);
        Assert.IsTrue(toolIndex > beforeIndex, $"Tool notice appeared before pending text:\n{text}");
        Assert.IsTrue(afterIndex > toolIndex, $"Follow-up text appeared before tool notice:\n{text}");
    }

    [TestMethod]
    public void Reasoning_FlushesPendingRenderedText_BeforeSwitchingToThinkingChannel()
    {
        var (writer, output) = Create(render: true, ThinkingDisplay.Always);

        writer.Text("First answer segment.");
        writer.Reasoning("Re-checking the calculation.");
        writer.Text("Confirmed.\n\n");
        writer.Complete();

        var text = output.ToString();
        var firstIndex = text.IndexOf("First answer segment.", StringComparison.Ordinal);
        var thinkingIndex = text.IndexOf("Re-checking the calculation.", StringComparison.Ordinal);
        var secondIndex = text.IndexOf("Confirmed.", StringComparison.Ordinal);

        Assert.IsTrue(firstIndex >= 0, text);
        Assert.IsTrue(thinkingIndex > firstIndex, $"Reasoning appeared before pending text:\n{text}");
        Assert.IsTrue(secondIndex > thinkingIndex, $"Final text appeared before reasoning:\n{text}");
    }

    [TestMethod]
    public void HiddenReasoning_DoesNotFlushOrSplitPendingFence()
    {
        var (writer, output) = Create(render: true, ThinkingDisplay.Never);

        writer.Text("```csharp\nvar a = 1;\n");
        writer.Reasoning("hidden thought");
        writer.Text("var b = 2;\n```\n");
        writer.Complete();

        var text = output.ToString();
        StringAssert.Contains(text, "csharp");
        StringAssert.Contains(text, "var a = 1;");
        StringAssert.Contains(text, "var b = 2;");
        Assert.IsFalse(text.Contains("hidden thought", StringComparison.Ordinal), text);
    }

    [TestMethod]
    public void Tool_StartsOnNewLine_AfterUnterminatedRawTextWhenNotRendering()
    {
        var (writer, output) = Create(render: false);

        writer.Text("Checking");
        writer.Tool("lookup");
        writer.Text("Done");
        writer.Complete();

        var text = output.ToString();
        Assert.IsFalse(text.Contains("Checking[tool:", StringComparison.Ordinal), text);
        var beforeIndex = text.IndexOf("Checking", StringComparison.Ordinal);
        var toolIndex = text.IndexOf("[tool: lookup]", StringComparison.Ordinal);
        var afterIndex = text.IndexOf("Done", StringComparison.Ordinal);
        Assert.IsTrue(beforeIndex >= 0 && toolIndex > beforeIndex && afterIndex > toolIndex, text);
    }

    // ---- Cancellation / idempotent disposal flush ----------------------------------------------

    [TestMethod]
    public void Dispose_FlushesPendingPartialText_WhenCancelledWithoutComplete()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();

        using (var writer = new AnswerWriter(output, render: true, showThinking: false, "generating", clock))
        {
            writer.Begin();
            writer.Text("Partial paragraph still open");
        }

        StringAssert.Contains(output.ToString(), "Partial paragraph still open");
        Assert.AreEqual(0, clock.ActiveTimerCount);
    }

    [TestMethod]
    public void Dispose_FlushesUnclosedFence_WhenCancelledWithoutComplete()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();

        using (var writer = new AnswerWriter(output, render: true, showThinking: false, "generating", clock))
        {
            writer.Text("```python\nx = 42");
        }

        var text = output.ToString();
        StringAssert.Contains(text, "python");
        StringAssert.Contains(text, "x = 42");
    }

    [TestMethod]
    public void CompleteAndDispose_AreIdempotent()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();
        var writer = new AnswerWriter(output, render: true, showThinking: false, "generating", clock);

        writer.Text("One paragraph.");
        writer.Complete();
        var afterComplete = output.ToString();

        writer.Complete();
        writer.Dispose();
        writer.Dispose();

        Assert.AreEqual(afterComplete, output.ToString());
    }

    [TestMethod]
    public void Dispose_TerminatesRawOutputOnce_WhenNotRendering()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();
        var writer = new AnswerWriter(output, render: false, showThinking: false, "generating", clock);

        writer.Text("raw tail");
        writer.Dispose();
        var afterFirstDispose = output.ToString();

        writer.Complete();
        writer.Dispose();

        Assert.AreEqual("raw tail" + Environment.NewLine, afterFirstDispose);
        Assert.AreEqual(afterFirstDispose, output.ToString());
    }

    [TestMethod]
    public void Dispose_ErasesSpinnerAndWritesNoTrailingContent_WhenCancelledBeforeFirstToken()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();

        using (var writer = new AnswerWriter(output, render: true, showThinking: false, "thinking", clock))
        {
            writer.Begin();
            clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds * 2));
        }

        Assert.AreEqual(0, clock.ActiveTimerCount);
        Assert.IsFalse(output.ToString().Contains('\n'), output.ToString());
    }

    // ---- Cross-block link reference definitions ------------------------------------------------

    [TestMethod]
    public void Text_ResolvesReferenceLink_DefinedInAnEarlierBlock()
    {
        var (writer, output) = Create(render: true);

        writer.Text("[docs]: https://example.com/docs\n\n");
        writer.Text("See [the docs][docs] for details.\n\n");
        writer.Complete();

        var text = output.ToString();
        StringAssert.Contains(text, "the docs");
        StringAssert.Contains(text, "https://example.com/docs");
        Assert.IsFalse(text.Contains("[the docs][docs]", StringComparison.Ordinal), text);
    }

    [TestMethod]
    public void Text_PreservesLateReferenceDefinition_VisiblyInDocumentOrder()
    {
        var (writer, output) = Create(render: true);

        writer.Text("See [the guide][1] first.\n\n");
        writer.Text("[1]: https://example.com/guide \"User Guide\"\n\n");
        writer.Text("Closing paragraph.\n\n");
        writer.Complete();

        var text = output.ToString();
        var refIndex = text.IndexOf("See [the guide][1] first.", StringComparison.Ordinal);
        var defIndex = text.IndexOf("https://example.com/guide", StringComparison.Ordinal);
        var closingIndex = text.IndexOf("Closing paragraph.", StringComparison.Ordinal);

        Assert.IsTrue(refIndex >= 0, text);
        Assert.IsTrue(defIndex > refIndex, $"Late definition should appear after referencing block:\n{text}");
        Assert.IsTrue(closingIndex > defIndex, $"Late definition should appear in document order:\n{text}");
        StringAssert.Contains(text, "[1]:");
        StringAssert.Contains(text, "User Guide");
    }

    [TestMethod]
    public void Complete_PreservesUnreferencedLinkDefinition_RatherThanSilentlyDroppingIt()
    {
        var (writer, output) = Create(render: true);

        writer.Text("[ref]: https://example.com/ref\n\n");
        writer.Text("No link in this block.\n\n");
        writer.Complete();

        var text = output.ToString();
        StringAssert.Contains(text, "[ref]:");
        StringAssert.Contains(text, "https://example.com/ref");
    }

    [TestMethod]
    public void Dispose_PreservesPendingLinkDefinition_WhenCancelledMidStream()
    {
        var output = new StringWriter();
        var clock = new ConsoleSpinnerTests.SpinnerTimeProvider();

        using (var writer = new AnswerWriter(output, render: true, showThinking: false, "generating", clock))
        {
            writer.Text("[ref]: https://example.com/cancelled\n\n");
        }

        var text = output.ToString();
        StringAssert.Contains(text, "[ref]:");
        StringAssert.Contains(text, "https://example.com/cancelled");
    }
}
