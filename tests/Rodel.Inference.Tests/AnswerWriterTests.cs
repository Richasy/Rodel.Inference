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
        var (writer, output) = Create(render: false, ThinkingDisplay.Always);

        writer.Begin();
        Thread.Sleep(ConsoleSpinner.TickMilliseconds * 3);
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
}
