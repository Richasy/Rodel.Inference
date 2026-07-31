using Rodel.Inference.Server;

using Spectre.Console.Testing;

namespace Rodel.Inference.Tests;

/// <summary>
/// What a coloured code block is allowed to do to the code it was given.
/// </summary>
/// <remarks>
/// The load-bearing assertion is the first one: the runs must reproduce the source exactly. Every
/// other test here is about whether the colouring is useful; that one is about whether it is safe,
/// and it holds for inputs nobody thought to write a case for.
/// </remarks>
[TestClass]
public sealed class CodeHighlighterTests
{
    private static readonly string[] Languages =
    [
        "csharp", "python", "javascript", "typescript", "go", "rust", "java", "cpp",
        "bash", "powershell", "sql", "json", "yaml", "html", "css", "ruby", "dockerfile",
    ];

    /// <summary>Inputs chosen to break a scanner rather than to look like code.</summary>
    private static readonly string[] Samples =
    [
        "",
        "\n",
        "x",
        "if (a[0] == \"[red]\") { /* note */ }",
        "# comment with 'an unclosed quote\nvalue = 1",
        "\"unterminated string",
        "/* unterminated block",
        "'''\ndocstring\n'''",
        "0x1F 1_000 3.14f 1e-9 1.ToString() utf8 x2",
        "SELECT * FROM t -- trailing\nWHERE a = 'b';",
        "<!-- markup -->\n<a href=\"x\">y</a>",
        "print(\"日本語とEmoji 🎉\")",
        "a\\\"b \"escaped \\\" quote\"",
        "\r\nmixed\r\nline\rendings\n",
        "```nested fence```",
        "$var = @{ 'k' = 1 }",
    ];

    /// <summary>
    /// The runs cover every character exactly once, in order, for every language and every sample.
    /// </summary>
    /// <remarks>
    /// This is what replaces the old guarantee. The body used to be handed to the console as raw
    /// text, which could not be wrong; it is now split and styled, which could be. Asserting the
    /// split is lossless makes "the code survives verbatim" a property of the shape rather than
    /// something each language's entry has to be careful about.
    /// </remarks>
    [TestMethod]
    public void TheRunsReproduceTheSourceExactly()
    {
        foreach (var language in Languages)
        {
            foreach (var sample in Samples)
            {
                var tokens = CodeHighlighter.Scan(sample, language);
                Assert.IsNotNull(tokens, language);

                var offset = 0;
                var rebuilt = new System.Text.StringBuilder();
                foreach (var token in tokens)
                {
                    Assert.AreEqual(offset, token.Start, $"{language}: a gap or an overlap");
                    Assert.IsTrue(token.Length > 0, $"{language}: an empty run");
                    rebuilt.Append(sample, token.Start, token.Length);
                    offset += token.Length;
                }

                Assert.AreEqual(sample.Length, offset, $"{language}: the tail was dropped");
                Assert.AreEqual(sample, rebuilt.ToString(), $"{language}: the text changed");
            }
        }
    }

    [TestMethod]
    public void AnUnknownLanguageIsLeftAlone()
    {
        Assert.IsNull(CodeHighlighter.Scan("SELECT 1", "brainfuck"));
        Assert.IsNull(CodeHighlighter.Scan("SELECT 1", null));
        Assert.IsNull(CodeHighlighter.Scan("SELECT 1", "   "));
        Assert.IsFalse(CodeHighlighter.Knows("mermaid"));
    }

    /// <summary>
    /// An info string may carry attributes, and reading the whole of it would recognise nothing.
    /// </summary>
    [TestMethod]
    public void OnlyTheFirstWordOfTheInfoStringNamesTheLanguage()
    {
        Assert.IsTrue(CodeHighlighter.Knows("python title=\"setup.py\""));
        Assert.IsTrue(CodeHighlighter.Knows("CSharp"));
        Assert.IsTrue(CodeHighlighter.Knows("  js  "));
    }

    [TestMethod]
    public void RecognisesCommentsStringsNumbersAndKeywords()
    {
        var kinds = KindsOf("var x = 42; // note", "csharp");

        CollectionAssert.Contains(kinds, CodeTokenKind.Keyword, "var");
        CollectionAssert.Contains(kinds, CodeTokenKind.Number, "42");
        CollectionAssert.Contains(kinds, CodeTokenKind.Comment, "// note");

        CollectionAssert.Contains(KindsOf("s = \"hi\"", "python"), CodeTokenKind.String);
        CollectionAssert.Contains(KindsOf("SELECT 1 -- x", "sql"), CodeTokenKind.Comment);
        CollectionAssert.Contains(KindsOf("<!-- x -->", "html"), CodeTokenKind.Comment);
        CollectionAssert.Contains(KindsOf("<# x #>", "powershell"), CodeTokenKind.Comment);
    }

    /// <summary>
    /// A triple quote has to be tried before a single one, or a docstring is read as an empty
    /// string followed by code that happens to be inside it.
    /// </summary>
    [TestMethod]
    public void APythonDocstringIsOneString()
    {
        const string Code = "\"\"\"doc \"quoted\" doc\"\"\"\nx = 1";
        var tokens = CodeHighlighter.Scan(Code, "python")!;

        Assert.AreEqual(CodeTokenKind.String, tokens[0].Kind);
        Assert.AreEqual(
            "\"\"\"doc \"quoted\" doc\"\"\"",
            Code.Substring(tokens[0].Start, tokens[0].Length),
            "the inner quotes must not end the docstring");
    }

    [TestMethod]
    public void ANumberDoesNotStartInsideAnIdentifier()
    {
        Assert.IsFalse(KindsOf("utf8", "python").Contains(CodeTokenKind.Number));
        Assert.IsTrue(KindsOf("x = 8", "python").Contains(CodeTokenKind.Number));
    }

    /// <summary>
    /// A single-quoted literal does not survive a line break; without that rule one apostrophe
    /// would colour the rest of the block as a string.
    /// </summary>
    [TestMethod]
    public void AnApostropheDoesNotSwallowTheRestOfTheBlock()
    {
        var tokens = CodeHighlighter.Scan("it's fine\nlet x = 1", "javascript")!;

        Assert.IsTrue(
            tokens.Any(token => token.Kind == CodeTokenKind.Keyword),
            "the keyword after the apostrophe was swallowed");
    }

    /// <summary>
    /// Colouring is applied as styled segments, never as a markup string, so a bracket in code
    /// cannot be read as a style tag.
    /// </summary>
    [TestMethod]
    public void BracketsInCodeSurviveTheColouring()
    {
        var console = new TestConsole().Width(120);
        console.Write(CodeHighlighter.Render("var a = items[0]; // [red] [[x]]", "csharp"));

        StringAssert.Contains(console.Output, "items[0]");
        StringAssert.Contains(console.Output, "[red]");
        StringAssert.Contains(console.Output, "[[x]]");
    }

    [TestMethod]
    public void AKnownLanguageEmitsColourAndAnUnknownOneDoesNot()
    {
        Assert.IsTrue(HasAnsi("csharp"), "a recognised language must be coloured");
        Assert.IsFalse(HasAnsi("brainfuck"), "an unrecognised language must be left alone");

        static bool HasAnsi(string language)
        {
            var console = new TestConsole().Width(120).EmitAnsiSequences();
            console.Profile.Capabilities.ColorSystem = Spectre.Console.ColorSystem.Standard;
            console.Write(CodeHighlighter.Render("var x = 42; // note", language));
            return console.Output.Contains('\u001b');
        }
    }

    /// <summary>
    /// A redirected run must carry no escape bytes at all — the existing rule for the whole
    /// renderer, restated here because colouring is the thing most likely to break it.
    /// </summary>
    [TestMethod]
    public void RedirectedOutputCarriesNoEscapes()
    {
        var console = new TestConsole().Width(120);
        console.Write(CodeHighlighter.Render("var x = 42; // note", "csharp"));

        Assert.IsFalse(console.Output.Contains('\u001b'), console.Output);
    }

    private static List<CodeTokenKind> KindsOf(string code, string language) =>
        CodeHighlighter.Scan(code, language)!.Select(token => token.Kind).ToList();
}
