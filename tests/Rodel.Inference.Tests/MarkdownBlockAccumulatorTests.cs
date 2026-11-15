// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins where a streaming Markdown answer may be cut.
/// </summary>
/// <remarks>
/// A console cannot revise a line it already printed, so a block is released only once it is
/// provably finished. ollama's own attempt at CLI Markdown was withdrawn by its author for exactly
/// the failures these tests forbid — <see href="https://github.com/ollama/ollama/pull/6374">#6374</see>,
/// "breaks wordwrap, and doesn't render multi-line things at all - e.g. tables".
/// </remarks>
[TestClass]
public sealed class MarkdownBlockAccumulatorTests
{
    // ---- Boundaries ----------------------------------------------------------------------------

    [TestMethod]
    public void Add_ReleasesNothing_WhileTheParagraphIsStillOpen()
    {
        var accumulator = new MarkdownBlockAccumulator();

        Assert.AreEqual(0, accumulator.Add("A partial ").Count);
        Assert.AreEqual(0, accumulator.Add("sentence that keeps ").Count);
        Assert.AreEqual(0, accumulator.Add("going.").Count);
    }

    [TestMethod]
    public void Add_ReleasesTheParagraph_OnTheBlankLine()
    {
        var accumulator = new MarkdownBlockAccumulator();
        accumulator.Add("First paragraph.");

        var released = accumulator.Add("\n\nSecond");

        Assert.AreEqual(1, released.Count);
        Assert.AreEqual("First paragraph.", released[0]);
    }

    [TestMethod]
    public void Add_ReleasesEveryCompleteBlock_WhenOneDeltaCarriesSeveral()
    {
        var accumulator = new MarkdownBlockAccumulator();

        var released = accumulator.Add("One.\n\nTwo.\n\nThree.\n\n");

        CollectionAssert.AreEqual(new[] { "One.", "Two.", "Three." }, released.ToArray());
    }

    // ---- Fenced code ---------------------------------------------------------------------------

    [TestMethod]
    public void Add_HoldsTheFence_AcrossTheBlankLinesInsideIt()
    {
        var accumulator = new MarkdownBlockAccumulator();

        // A blank line ends a block everywhere except inside a fence, where it is content. Cutting
        // here would split one code block into two and lose the language on the second half.
        var released = accumulator.Add("```csharp\nvar a = 1;\n\nvar b = 2;\n");

        Assert.AreEqual(0, released.Count);
    }

    [TestMethod]
    public void Add_ReleasesTheFence_OnItsClosingLine()
    {
        var accumulator = new MarkdownBlockAccumulator();
        accumulator.Add("```csharp\nvar a = 1;\n\nvar b = 2;\n");

        var released = accumulator.Add("```\n");

        Assert.AreEqual(1, released.Count);
        StringAssert.Contains(released[0], "var b = 2;");
        StringAssert.StartsWith(released[0], "```csharp");
    }

    [TestMethod]
    public void Add_DoesNotCloseAFence_OnAShorterRunOfBackticks()
    {
        var accumulator = new MarkdownBlockAccumulator();

        // CommonMark 4.5: the closing fence is at least as long as the opening one, so the inner
        // three backticks are content of a four-backtick block.
        var released = accumulator.Add("````\n```\nstill inside\n");

        Assert.AreEqual(0, released.Count);
    }

    [TestMethod]
    public void Add_ClosesATildeFence_WithTildes()
    {
        var accumulator = new MarkdownBlockAccumulator();

        var released = accumulator.Add("~~~\ncode\n~~~\n");

        Assert.AreEqual(1, released.Count);
        StringAssert.StartsWith(released[0], "~~~");
    }

    // ---- Tables --------------------------------------------------------------------------------

    [TestMethod]
    public void Add_HoldsTheWholeTable_UntilTheBlankLineAfterIt()
    {
        var accumulator = new MarkdownBlockAccumulator();

        // A table is only a table once its delimiter row has arrived, so releasing the header on
        // its own newline would render it as a paragraph of pipes.
        Assert.AreEqual(0, accumulator.Add("| device | holds |\n").Count);
        Assert.AreEqual(0, accumulator.Add("| ------ | ----- |\n").Count);
        Assert.AreEqual(0, accumulator.Add("| CUDA0  | 6.1 GB |\n").Count);

        var released = accumulator.Add("\n");

        Assert.AreEqual(1, released.Count);
        StringAssert.Contains(released[0], "| ------ | ----- |");
        StringAssert.Contains(released[0], "CUDA0");
    }

    // ---- The tail ------------------------------------------------------------------------------

    [TestMethod]
    public void Flush_ReturnsTheTail_WhenGenerationEndedWithoutABlankLine()
    {
        var accumulator = new MarkdownBlockAccumulator();
        accumulator.Add("A final answer with no trailing newline.");

        Assert.AreEqual("A final answer with no trailing newline.", accumulator.Flush());
    }

    [TestMethod]
    public void Flush_ReturnsTheUnclosedFence_RatherThanLosingIt()
    {
        var accumulator = new MarkdownBlockAccumulator();
        accumulator.Add("```csharp\nvar truncated = ");

        // The model stopped mid-block. Withholding it to protect the formatting would drop the
        // answer entirely, which is the worse failure.
        var tail = accumulator.Flush();

        Assert.IsNotNull(tail);
        StringAssert.Contains(tail, "var truncated =");
    }

    [TestMethod]
    public void Flush_ReturnsNull_WhenNothingIsHeld()
    {
        var accumulator = new MarkdownBlockAccumulator();

        Assert.IsNull(accumulator.Flush());
    }

    [TestMethod]
    public void HasPending_IsFalse_OnceEveryBlockHasBeenReleased()
    {
        var accumulator = new MarkdownBlockAccumulator();
        accumulator.Add("Done.\n\n");

        Assert.IsFalse(accumulator.HasPending);
    }

    // ---- Nothing is lost -----------------------------------------------------------------------

    [TestMethod]
    public void Add_PreservesEveryCharacter_AcrossArbitraryDeltaBoundaries()
    {
        const string Answer = "# Title\n\nA paragraph.\n\n```py\nx = 1\n```\n\n- a\n- b\n\nEnd.";
        var accumulator = new MarkdownBlockAccumulator();
        var blocks = new List<string>();

        // A model streams token by token, and a boundary can fall anywhere — including between the
        // two newlines that end a block.
        foreach (var character in Answer)
        {
            blocks.AddRange(accumulator.Add(character.ToString()));
        }

        if (accumulator.Flush() is { } tail)
        {
            blocks.Add(tail);
        }

        var reassembled = string.Join("\n\n", blocks);
        Assert.AreEqual(Answer.Replace("\r\n", "\n", StringComparison.Ordinal), reassembled);
    }
}
