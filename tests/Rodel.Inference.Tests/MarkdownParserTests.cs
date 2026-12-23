// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Markdown;
using Rodel.Inference.Server;
using Spectre.Console.Testing;
using System.Diagnostics;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins CommonMark/GFM parser corpus behavior, nesting-depth budgets, and linear-time hardening on
/// adversarial or malformed LLM output.
/// </summary>
[TestClass]
public sealed class MarkdownParserTests
{
    // ---- Core block & span corpus --------------------------------------------------------------

    [TestMethod]
    public void Parse_FusesLineNormalizationAndSourceSpans_ForLfCrAndCrLf()
    {
        const string Source = "# Heading\r\n\r\nParagraph one.\r\rParagraph two.\r\n";

        var document = MarkdownDocument.Parse(Source);

        Assert.AreEqual("# Heading\n\nParagraph one.\n\nParagraph two.\n", document.Source);
        Assert.AreEqual(3, document.Root.Children.Count);

        var heading = document.Root.Children[0];
        var first = document.Root.Children[1];
        var second = document.Root.Children[2];

        Assert.AreEqual(MarkdownBlockKind.Heading, heading.Kind);
        Assert.AreEqual(1, heading.HeadingLevel);
        Assert.AreEqual("# Heading\n", document.Source[heading.Span.Start..heading.Span.End]);

        Assert.AreEqual(MarkdownBlockKind.Paragraph, first.Kind);
        Assert.AreEqual("Paragraph one.\n", document.Source[first.Span.Start..first.Span.End]);

        Assert.AreEqual(MarkdownBlockKind.Paragraph, second.Kind);
        Assert.AreEqual("Paragraph two.\n", document.Source[second.Span.Start..second.Span.End]);
    }

    [TestMethod]
    public void Parse_HandlesSingleAndMultiLineParagraphsAndSetextHeadings()
    {
        var single = MarkdownDocument.Parse("Plain single line sentence.");
        Assert.AreEqual(1, single.Root.Children.Count);
        Assert.AreEqual(MarkdownBlockKind.Paragraph, single.Root.Children[0].Kind);
        Assert.AreEqual(1, single.Root.Children[0].Inlines.Count);
        Assert.AreEqual("Plain single line sentence.", single.Root.Children[0].Inlines[0].Text);

        var setext = MarkdownDocument.Parse("Title\n===\n\nSub\n---");
        Assert.AreEqual(2, setext.Root.Children.Count);
        Assert.AreEqual(MarkdownBlockKind.Heading, setext.Root.Children[0].Kind);
        Assert.AreEqual(1, setext.Root.Children[0].HeadingLevel);
        Assert.AreEqual(MarkdownBlockKind.Heading, setext.Root.Children[1].Kind);
        Assert.AreEqual(2, setext.Root.Children[1].HeadingLevel);
    }

    [TestMethod]
    public void Parse_EnforcesCommonMarkFenceRules()
    {
        // Backtick info string containing a backtick is NOT a fenced code block (CommonMark §4.5).
        var backtickInfo = MarkdownDocument.Parse("```foo`bar\ncode\n```");
        Assert.AreEqual(MarkdownBlockKind.Paragraph, backtickInfo.Root.Children[0].Kind);

        // Tilde info string MAY contain backticks.
        var tildeInfo = MarkdownDocument.Parse("~~~foo`bar\ncode\n~~~");
        Assert.AreEqual(MarkdownBlockKind.CodeBlock, tildeInfo.Root.Children[0].Kind);
        Assert.AreEqual("foo`bar", tildeInfo.Root.Children[0].Info);
        Assert.AreEqual("code", tildeInfo.Root.Children[0].Literal);

        // 3 leading spaces opens a fence and strips up to 3 columns from body lines.
        var indentedFence = MarkdownDocument.Parse("   ```cs\n   var x = 1;\n   ```");
        Assert.AreEqual(MarkdownBlockKind.CodeBlock, indentedFence.Root.Children[0].Kind);
        Assert.AreEqual("cs", indentedFence.Root.Children[0].Info);
        Assert.AreEqual("var x = 1;", indentedFence.Root.Children[0].Literal);

        // 4 leading spaces is an indented code block, not a fence.
        var fourSpaces = MarkdownDocument.Parse("    ~~~\n    code");
        Assert.AreEqual(MarkdownBlockKind.CodeBlock, fourSpaces.Root.Children[0].Kind);
        Assert.IsNull(fourSpaces.Root.Children[0].Info);
        Assert.AreEqual("~~~\ncode", fourSpaces.Root.Children[0].Literal);
    }

    // ---- Ragged & empty GFM table cells --------------------------------------------------------

    [TestMethod]
    public void Parse_RaggedTable_AvoidsSyntheticMissingCellsAndEmptyInlineRuns()
    {
        const string Markdown = """
            | a | b | c | d |
            | :--- | :---: | ---: | --- |
            | only |
            | x | | z |
            | 1 | 2 | 3 | 4 | 5 |
            """;

        var document = MarkdownDocument.Parse(Markdown);
        Assert.AreEqual(1, document.Root.Children.Count);

        var table = document.Root.Children[0];
        Assert.AreEqual(MarkdownBlockKind.Table, table.Kind);
        Assert.AreEqual(4, table.Children.Count);

        // Header row has all 4 cells.
        Assert.AreEqual(4, table.Children[0].Children.Count);

        // Short ragged row carries only its actual 1 cell, no synthetic empty AST cells.
        Assert.AreEqual(1, table.Children[1].Children.Count);
        Assert.AreEqual("only", table.Children[1].Children[0].Inlines[0].Text);

        // Explicitly present empty cell keeps column alignment but allocates no synthetic empty inline run.
        Assert.AreEqual(3, table.Children[2].Children.Count);
        Assert.AreEqual(0, table.Children[2].Children[1].Inlines.Count);
        Assert.AreEqual("z", table.Children[2].Children[2].Inlines[0].Text);

        // Excess cells beyond header count are truncated per GFM §4.10.
        Assert.AreEqual(4, table.Children[3].Children.Count);
    }

    [TestMethod]
    public void Parse_WideRaggedTable_DoesNotAmplifyAstQuadratically()
    {
        const int Columns = 200;
        const int Rows = 400;
        var header = "| " + string.Join(" | ", Enumerable.Range(0, Columns).Select(i => $"c{i}")) + " |";
        var delim = "| " + string.Join(" | ", Enumerable.Repeat("---", Columns)) + " |";
        var body = string.Join('\n', Enumerable.Repeat("| x |", Rows));

        var document = MarkdownDocument.Parse($"{header}\n{delim}\n{body}");
        var table = document.Root.Children[0];
        var totalCells = table.Children.Sum(row => row.Children.Count);

        Assert.AreEqual(Columns + Rows, totalCells);
    }

    // ---- Plain-text inline fast path, entities, code spans, autolinks --------------------------

    [TestMethod]
    public void Parse_PlainTextFastPath_PreservesProseAndStillAppliesPostPasses()
    {
        const string Prose = "Simple prose with punctuation: commas, periods, quotes \"hi\", and exclamation!";

        var plainDoc = MarkdownDocument.Parse(Prose);
        var plainInlines = plainDoc.Root.Children[0].Inlines;
        Assert.AreEqual(1, plainInlines.Count);
        Assert.AreEqual(MarkdownInlineKind.Text, plainInlines[0].Kind);
        Assert.AreEqual(Prose, plainInlines[0].Text);

        // Typographer must still run on plain-text paragraphs when opted in.
        var typoDoc = MarkdownDocument.Parse("Hello \"world\" -- (c)", new MarkdownParseOptions { Typographer = true });
        var typoText = string.Concat(typoDoc.Root.Children[0].Inlines.Select(i => i.Text));
        StringAssert.Contains(typoText, "\u201Cworld\u201D");
        StringAssert.Contains(typoText, "\u00A9");

        // Abbreviations must still run on plain-text paragraphs when opted in.
        var abbrDoc = MarkdownDocument.Parse(
            "*[API]: Application Programming Interface\n\nUse the API today.",
            new MarkdownParseOptions { Abbreviations = true });
        Assert.IsTrue(abbrDoc.Root.Children[0].Inlines.Any(i => i.Kind == MarkdownInlineKind.Abbreviation && i.Text == "API"));
    }

    [TestMethod]
    public void Parse_DecodesHtml5EntitiesAndBoundsSemicolonSearch()
    {
        var doc = MarkdownDocument.Parse("&copy; &amp; &#65; &#x1F600; &#0; &CounterClockwiseContourIntegral; &notanentity;");
        var text = string.Concat(doc.Root.Children[0].Inlines.Select(i => i.Text));

        StringAssert.Contains(text, "\u00A9");
        StringAssert.Contains(text, "&");
        StringAssert.Contains(text, "A");
        StringAssert.Contains(text, "\U0001F600");
        StringAssert.Contains(text, "\uFFFD");
        StringAssert.Contains(text, "\u2233");
        StringAssert.Contains(text, "&notanentity;");

        // Entity candidate exceeding the 32-char search bound stays literal.
        var tooLong = "&" + new string('a', 33) + ";";
        var longDoc = MarkdownDocument.Parse(tooLong);
        Assert.AreEqual(tooLong, longDoc.Root.Children[0].Inlines[0].Text);
    }

    [TestMethod]
    public void Parse_DoesNotSplitUnmatchedBacktickRuns()
    {
        // CommonMark §6.1: four backticks failing to find a four-backtick closer stay literal;
        // they must not advance by 1 and match the trailing three backticks.
        var doc = MarkdownDocument.Parse("````foo```");
        var inlines = doc.Root.Children[0].Inlines;

        Assert.AreEqual(1, inlines.Count);
        Assert.AreEqual(MarkdownInlineKind.Text, inlines[0].Kind);
        Assert.AreEqual("````foo```", inlines[0].Text);
    }

    [TestMethod]
    public void Parse_GfmAutolink_BalancesParenthesesAndTrimsUnbalancedOnes()
    {
        var doc = MarkdownDocument.Parse(
            "See https://en.wikipedia.org/wiki/Foo_(bar) and (https://example.com/a_(b)) and www.example.com/x))).");
        var links = doc.Root.Children[0].Inlines.Where(i => i.Kind == MarkdownInlineKind.Link).ToList();

        Assert.AreEqual(3, links.Count);
        Assert.AreEqual("https://en.wikipedia.org/wiki/Foo_(bar)", links[0].Destination);
        Assert.AreEqual("https://example.com/a_(b)", links[1].Destination);
        Assert.AreEqual("http://www.example.com/x", links[2].Destination);
    }

    // ---- Nesting-depth budgets (literal fallback, zero stack overflow) -------------------------

    [TestMethod]
    public void Parse_DeeplyNestedBlockQuotes_DegradeToLiteralWithoutStackOverflow()
    {
        var deep = string.Concat(Enumerable.Repeat("> ", 500)) + "deep leaf";

        var document = MarkdownDocument.Parse(deep);

        Assert.IsLessThanOrEqualTo(MarkdownParser.MaxBlockDepth + 2, MeasureBlockDepth(document.Root));
        StringAssert.Contains(ExtractAllText(document.Root), "deep leaf");

        // Rendering the bounded AST must also stay well within stack limits.
        var console = new TestConsole();
        foreach (var renderable in MarkdownConsoleRenderer.Render(document, supportsLinks: false))
        {
            console.Write(renderable);
        }

        StringAssert.Contains(console.Output, "deep leaf");
    }

    [TestMethod]
    public void Parse_DeeplyNestedLists_DegradeToLiteralWithoutStackOverflow()
    {
        var deep = string.Concat(Enumerable.Repeat("- ", 500)) + "list leaf";

        var document = MarkdownDocument.Parse(deep);

        Assert.IsLessThanOrEqualTo(MarkdownParser.MaxBlockDepth + 2, MeasureBlockDepth(document.Root));
        StringAssert.Contains(ExtractAllText(document.Root), "list leaf");

        var console = new TestConsole();
        foreach (var renderable in MarkdownConsoleRenderer.Render(document, supportsLinks: false))
        {
            console.Write(renderable);
        }

        StringAssert.Contains(console.Output, "list leaf");
    }

    [TestMethod]
    public void Parse_DeeplyNestedContainersAndDefinitionLists_RespectBlockDepthBudget()
    {
        var options = new MarkdownParseOptions
        {
            Containers = ["tip"],
            DefinitionLists = true,
        };

        var lines = new List<string>();
        for (var level = 90; level >= 3; level--)
        {
            lines.Add(new string(':', level) + " tip");
        }

        lines.Add("container leaf");
        for (var level = 3; level <= 90; level++)
        {
            lines.Add(new string(':', level));
        }

        var containerDoc = MarkdownDocument.Parse(string.Join('\n', lines), options);
        Assert.IsLessThanOrEqualTo(MarkdownParser.MaxBlockDepth + 2, MeasureBlockDepth(containerDoc.Root));
        StringAssert.Contains(ExtractAllText(containerDoc.Root), "container leaf");
    }

    [TestMethod]
    public void Parse_DeeplyNestedLinks_DegradeToLiteralWithoutStackOverflow()
    {
        const int Nesting = 400;
        var deep = new string('[', Nesting) + "link leaf" + string.Concat(Enumerable.Repeat("](https://example.com)", Nesting));

        var document = MarkdownDocument.Parse(deep);

        Assert.IsLessThanOrEqualTo(
            InlineParser.MaxInlineDepth + 1,
            MeasureInlineDepth(document.Root.Children[0].Inlines));
        StringAssert.Contains(ExtractAllText(document.Root), "link leaf");
    }

    [TestMethod]
    public void Parse_DeeplyNestedEmphasis_BoundsAstDepthAndPreservesLiteralDelimiters()
    {
        const int Nesting = 1000;
        var deep = string.Concat(Enumerable.Repeat("*a ", Nesting))
            + "core"
            + string.Concat(Enumerable.Repeat(" a*", Nesting))
            + " and *ok*";

        var document = MarkdownDocument.Parse(deep);
        var inlines = document.Root.Children[0].Inlines;

        Assert.IsLessThanOrEqualTo(InlineParser.MaxInlineDepth, MeasureInlineDepth(inlines));
        StringAssert.Contains(ExtractAllText(document.Root), "core");
        Assert.IsTrue(
            inlines.Any(i => i.Kind == MarkdownInlineKind.Emphasis && i.Children.Any(c => c.Text == "ok")),
            "Normal emphasis after a depth-capped island should still parse.");

        // Rendering the bounded inline tree must not overflow the stack either.
        var console = new TestConsole();
        foreach (var renderable in MarkdownConsoleRenderer.Render(document, supportsLinks: false))
        {
            console.Write(renderable);
        }

        StringAssert.Contains(console.Output, "core");
    }

    // ---- Adversarial linear-time hardening -----------------------------------------------------

    [TestMethod]
    public void Parse_AdversarialMalformedInputs_CompleteQuicklyWithoutQuadraticBlowup()
    {
        string[] payloads =
        [
            new string('&', 25_000),
            new string('[', 20_000),
            new string('[', 15_000) + "x]",
            string.Concat(Enumerable.Repeat("_a ", 5_000)) + string.Concat(Enumerable.Repeat("a* ", 5_000)),
            string.Concat(Enumerable.Repeat("a* ", 15_000)),
            "https://example.com/path" + new string(')', 20_000),
            new string('`', 10_000) + " trailing",
            string.Concat(Enumerable.Repeat("<!--", 10_000)) + " end>",
            string.Concat(Enumerable.Repeat("[a](https://example.com \"unclosed ", 5_000)),
        ];

        // Warm up once before timing.
        _ = MarkdownDocument.Parse("warmup *ok* [a](https://example.com) &amp;");

        var stopwatch = Stopwatch.StartNew();
        foreach (var payload in payloads)
        {
            var document = MarkdownDocument.Parse(payload);
            Assert.IsGreaterThan(0, document.Root.Children.Count);
        }

        stopwatch.Stop();
        Assert.IsLessThan(
            TimeSpan.FromSeconds(5),
            stopwatch.Elapsed,
            $"Adversarial corpus took {stopwatch.Elapsed.TotalMilliseconds:F0} ms (expected linear time).");
    }

    [TestMethod]
    public void ParseBlock_NestedBrackets2048_AllocatesLinearlyAndBoundsUnresolvedReferenceKeys()
    {
        var nested = new string('[', 2_048) + "abc" + new string(']', 2_048);

        // Warm up JIT and static caches.
        _ = MarkdownParser.ParseBlock("[warmup]", MarkdownParseOptions.Default, new MarkdownReferenceScope(), []);

        var scope = new MarkdownReferenceScope();
        var newlyDefined = new List<DefinedLinkReference>();

        var before = GC.GetAllocatedBytesForCurrentThread();
        var document = MarkdownParser.ParseBlock(nested, MarkdownParseOptions.Default, scope, newlyDefined);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.IsGreaterThan(0, document.Root.Children.Count);

        // Before the fix, 2,048 nested brackets allocated ~26.5 MiB and retained ~4.19M chars in
        // UnresolvedReferenceKeys. With CommonMark label validation, only the innermost [abc] qualifies.
        var retainedChars = scope.UnresolvedReferenceKeys.Sum(k => k.Length);
        Assert.AreEqual(1, scope.UnresolvedReferenceKeys.Count);
        Assert.IsTrue(scope.UnresolvedReferenceKeys.Contains("abc"));
        Assert.AreEqual(3, retainedChars);
        Assert.IsLessThan(
            2L * 1024 * 1024,
            allocated,
            $"2,048 nested brackets allocated {allocated:N0} bytes (expected O(N) well under 2 MiB).");

        // CommonMark's 999-character label limit must reject 1,000-char labels before tracking.
        var limitScope = new MarkdownReferenceScope();
        var overLimit = "[" + new string('a', 1_000) + "] [" + new string('b', 999) + "]";
        _ = MarkdownParser.ParseBlock(overLimit, MarkdownParseOptions.Default, limitScope, []);
        Assert.AreEqual(1, limitScope.UnresolvedReferenceKeys.Count);
        Assert.IsTrue(limitScope.UnresolvedReferenceKeys.Contains(new string('b', 999)));

        // Distinct short unresolved brackets must obey the tracked-key cap.
        var capScope = new MarkdownReferenceScope();
        var manyShort = string.Join(' ', Enumerable.Range(0, 2_000).Select(i => $"[k{i}]"));
        _ = MarkdownParser.ParseBlock(manyShort, MarkdownParseOptions.Default, capScope, []);
        Assert.IsLessThanOrEqualTo(MarkdownReferenceScope.MaxUnresolvedReferenceKeys, capScope.UnresolvedReferenceKeys.Count);
        Assert.IsLessThanOrEqualTo(
            MarkdownReferenceScope.MaxUnresolvedReferenceChars,
            capScope.UnresolvedReferenceKeys.Sum(k => k.Length));
    }

    private static int MeasureBlockDepth(MarkdownBlock block)
    {
        var maxChild = 0;
        foreach (var child in block.Children)
        {
            maxChild = Math.Max(maxChild, MeasureBlockDepth(child));
        }

        return 1 + maxChild;
    }

    private static int MeasureInlineDepth(IReadOnlyList<MarkdownInline> inlines)
    {
        var max = 0;
        foreach (var inline in inlines)
        {
            var depth = inline.Children.Count == 0 ? 0 : 1 + MeasureInlineDepth(inline.Children);
            if (depth > max)
            {
                max = depth;
            }
        }

        return max;
    }

    private static string ExtractAllText(MarkdownBlock block)
    {
        var sb = new System.Text.StringBuilder();
        AppendBlockText(block, sb);
        return sb.ToString();
    }

    private static void AppendBlockText(MarkdownBlock block, System.Text.StringBuilder sb)
    {
        if (block.Literal is { Length: > 0 } literal)
        {
            sb.Append(literal);
        }

        AppendInlineText(block.Inlines, sb);
        foreach (var child in block.Children)
        {
            AppendBlockText(child, sb);
        }
    }

    private static void AppendInlineText(IReadOnlyList<MarkdownInline> inlines, System.Text.StringBuilder sb)
    {
        foreach (var inline in inlines)
        {
            if (inline.Text is { Length: > 0 } text)
            {
                sb.Append(text);
            }

            AppendInlineText(inline.Children, sb);
        }
    }
}
