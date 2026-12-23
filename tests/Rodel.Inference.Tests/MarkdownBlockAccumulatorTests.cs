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

    // ---- Chunk invariance & CommonMark §4.5 fence rules ----------------------------------------

    [TestMethod]
    public void Add_DoesNotPrematurelyCloseBareFence_WhenSplitAcrossDeltas()
    {
        // Regression: rescanning from buffer start while _inFence was true caused a split bare
        // opening fence ("~~~\n" followed by "abc\n") to treat its own opening line as the closer.
        var accumulator = new MarkdownBlockAccumulator();

        Assert.AreEqual(0, accumulator.Add("~~~\n").Count);
        Assert.AreEqual(0, accumulator.Add("abc\n").Count);

        var released = accumulator.Add("~~~\n");

        Assert.AreEqual(1, released.Count);
        Assert.AreEqual("~~~\nabc\n~~~", released[0]);
        Assert.IsFalse(accumulator.HasPending);
    }

    [TestMethod]
    [DataRow("~~~\nabc\n~~~\n", DisplayName = "bare tilde fence")]
    [DataRow("```\nabc\n```\n", DisplayName = "bare backtick fence")]
    [DataRow("```csharp\nvar a = 1;\n\nvar b = 2;\n```\n", DisplayName = "labelled fence with inner blank")]
    [DataRow("````\n```\nstill inside\n\n````\n", DisplayName = "longer backtick fence")]
    [DataRow("~~~~~\n~~~~\n\n~~~~~\n", DisplayName = "longer tilde fence")]
    [DataRow("First.\r\n\r\n~~~\r\nabc\r\n\r\ndef\r\n~~~\r\n\r\nLast.\r\n", DisplayName = "CRLF with fence and inner blank")]
    [DataRow("   ~~~\ncode\n   ~~~\n\nAfter.\n\n", DisplayName = "3-space indented fence")]
    public void Add_IsChunkInvariant_AcrossEveryTwoWaySplitAndSingleCharStream(string input)
    {
        var expected = CollectWhole(input);

        // Single-character streaming.
        var charByChar = new MarkdownBlockAccumulator();
        var charBlocks = new List<string>();
        foreach (var ch in input)
        {
            charBlocks.AddRange(charByChar.Add(ch.ToString()));
        }

        if (charByChar.Flush() is { } charTail)
        {
            charBlocks.Add(charTail);
        }

        CollectionAssert.AreEqual(expected, charBlocks, "1-char stream diverged from whole-input parse");

        // Every single 2-way split point (including between '\r' and '\n', and after opening fence).
        for (var split = 1; split < input.Length; split++)
        {
            var acc = new MarkdownBlockAccumulator();
            var blocks = new List<string>();
            blocks.AddRange(acc.Add(input[..split]));
            blocks.AddRange(acc.Add(input[split..]));
            if (acc.Flush() is { } tail)
            {
                blocks.Add(tail);
            }

            CollectionAssert.AreEqual(expected, blocks, $"2-way split at index {split} diverged");
        }
    }

    [TestMethod]
    public void Add_FollowsCommonMarkFenceRules_MatchingParser()
    {
        // 4 leading spaces is indented code, NOT a fence -> blank line ends the block.
        var indented = new MarkdownBlockAccumulator();
        var indentedReleased = indented.Add("    ~~~\n\nAfter.\n\n");
        CollectionAssert.AreEqual(new[] { "    ~~~", "After." }, indentedReleased.ToArray());

        // Backtick info string containing a backtick is NOT a fence -> blank line ends the block.
        var backtickInfo = new MarkdownBlockAccumulator();
        var backtickReleased = backtickInfo.Add("```foo`bar\n\nAfter.\n\n");
        CollectionAssert.AreEqual(new[] { "```foo`bar", "After." }, backtickReleased.ToArray());

        // Tilde info string MAY contain backticks/tildes -> blank line stays inside the fence.
        var tildeInfo = new MarkdownBlockAccumulator();
        Assert.AreEqual(0, tildeInfo.Add("~~~foo`bar\n\n").Count);
        var tildeReleased = tildeInfo.Add("~~~\n");
        CollectionAssert.AreEqual(new[] { "~~~foo`bar\n\n~~~" }, tildeReleased.ToArray());

        // A closing fence with trailing non-whitespace text does NOT close the fence.
        var trailingText = new MarkdownBlockAccumulator();
        Assert.AreEqual(0, trailingText.Add("```\ncode\n``` end\nstill\n").Count);
        var closedReleased = trailingText.Add("```\n");
        CollectionAssert.AreEqual(new[] { "```\ncode\n``` end\nstill\n```" }, closedReleased.ToArray());
    }

    [TestMethod]
    public void Add_ReturnsCachedEmptyArray_WhenNoBlockIsReady()
    {
        var accumulator = new MarkdownBlockAccumulator();

        var first = accumulator.Add("still ");
        var second = accumulator.Add("open");

        Assert.AreEqual(0, first.Count);
        Assert.AreSame(first, second);
    }

    // ---- Allocation scaling --------------------------------------------------------------------

    [TestMethod]
    public void Add_ScalesLinearlyWithLowAllocation_OnLongOpenParagraph()
    {
        // Preallocate deltas so the measurement isolates MarkdownBlockAccumulator itself.
        var smallTokens = Enumerable.Range(0, 8192).Select(i => ((char)('a' + (i % 26))).ToString()).ToArray();
        var largeTokens = Enumerable.Range(0, 32768).Select(i => ((char)('a' + (i % 26))).ToString()).ToArray();

        // Warm up JIT and static state.
        _ = MeasureOpenParagraphAllocation(smallTokens.AsSpan(0, 128));

        var smallBytes = MeasureOpenParagraphAllocation(smallTokens);
        var largeBytes = MeasureOpenParagraphAllocation(largeTokens);

        Assert.IsLessThan(
            1024 * 1024,
            largeBytes,
            $"32,768-char open paragraph allocated {largeBytes:N0} bytes (expected < 1 MiB).");

        // 4x input should stay linear (well below quadratic 16x; allow generous 6x margin for geometric buffer growth).
        Assert.IsLessThan(
            Math.Max(smallBytes * 6, 512 * 1024),
            largeBytes,
            $"Expected linear scaling from 8 KiB ({smallBytes:N0} B) to 32 KiB ({largeBytes:N0} B).");
    }

    [TestMethod]
    public void Add_CompactsConsumedPrefix_AcrossManyStreamingBlocksWithTrailingPartialText()
    {
        var accumulator = new MarkdownBlockAccumulator();
        var emitted = 0;

        for (var i = 0; i < 400; i++)
        {
            var released = accumulator.Add($"Block {i} body text with enough length to advance the cursor.\n\nnext");
            emitted += released.Count;
        }

        var tail = accumulator.Flush();
        Assert.AreEqual(400, emitted);
        Assert.AreEqual("next", tail);
        Assert.IsFalse(accumulator.HasPending);
    }

    private static List<string> CollectWhole(string input)
    {
        var acc = new MarkdownBlockAccumulator();
        var blocks = new List<string>(acc.Add(input));
        if (acc.Flush() is { } tail)
        {
            blocks.Add(tail);
        }

        return blocks;
    }

    private static long MeasureOpenParagraphAllocation(ReadOnlySpan<string> deltas)
    {
        var accumulator = new MarkdownBlockAccumulator();
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var i = 0; i < deltas.Length; i++)
        {
            _ = accumulator.Add(deltas[i]);
        }

        var after = GC.GetAllocatedBytesForCurrentThread();
        Assert.IsTrue(accumulator.HasPending);
        return after - before;
    }
}
