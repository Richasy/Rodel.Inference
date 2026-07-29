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
        return (new AnswerWriter(output, render), output);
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
    public void Reasoning_PrintsNothing_WhenNotRendering()
    {
        // The indicator is a terminal affordance; in a file it is noise that is never erased,
        // because the carriage return that removes it does nothing there.
        var (writer, output) = Create(render: false);

        writer.Reasoning();
        writer.Complete();

        Assert.IsFalse(output.ToString().Contains("thinking", StringComparison.Ordinal), output.ToString());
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
