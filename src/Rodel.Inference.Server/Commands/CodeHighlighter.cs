using Spectre.Console;
using Spectre.Console.Rendering;

namespace Rodel.Inference.Server;

/// <summary>
/// Colours a fenced code block for the console.
/// </summary>
/// <remarks>
/// <para>
/// The languages here are the ones a model actually emits. Comparable tools ship far more —
/// chroma has over 200 lexers and bat around 150 — but their own maintainers put the useful set at
/// roughly twenty, and each entry here is a keyword list rather than a grammar. Adding one is a
/// line of data.
/// </para>
/// <para>
/// ollama does none of this: <c>cmd/tui/chat/markdown.go</c> discards the fence's language tag and
/// paints every code block one uniform background colour.
/// </para>
/// </remarks>
internal static class CodeHighlighter
{
    private static readonly (string Open, string Close)[] SlashComments = [("/*", "*/")];
    private static readonly (string Open, string Close)[] NoBlockComments = [];

    private static readonly (string Open, string Close)[] QuoteStrings =
        [("\"", "\""), ("'", "'")];

    private static readonly (string Open, string Close)[] DoubleQuoteOnly = [("\"", "\"")];

    /// <summary>Triple quotes come first, or a docstring is read as an empty string then code.</summary>
    private static readonly (string Open, string Close)[] PythonStrings =
        [("\"\"\"", "\"\"\""), ("'''", "'''"), ("\"", "\""), ("'", "'")];

    private static readonly (string Open, string Close)[] BacktickStrings =
        [("\"", "\""), ("'", "'"), ("`", "`")];

    private static readonly Dictionary<string, CodeSyntax> Languages = Build();

    /// <summary>
    /// Renders a code block's body, coloured when the language is recognised.
    /// </summary>
    /// <param name="code">The block's verbatim text.</param>
    /// <param name="info">The fence's info string, or null.</param>
    /// <returns>A renderable carrying exactly the characters it was given.</returns>
    /// <remarks>
    /// Built as a <see cref="Paragraph"/> of styled segments rather than a markup string. Markup
    /// would mean escaping, and code is exactly where a stray bracket lives; appending
    /// <c>(text, style)</c> pairs cannot misinterpret its own content.
    /// </remarks>
    public static IRenderable Render(string code, string? info)
    {
        ArgumentNullException.ThrowIfNull(code);

        var tokens = Scan(code, info);
        if (tokens is null)
        {
            return new Text(code);
        }

        var paragraph = new Paragraph();
        foreach (var token in tokens)
        {
            paragraph.Append(code.Substring(token.Start, token.Length), StyleFor(token.Kind));
        }

        return paragraph;
    }

    /// <summary>
    /// Splits a code block into styled runs, or reports that the language is unknown.
    /// </summary>
    /// <param name="code">The block's verbatim text.</param>
    /// <param name="info">The fence's info string, or null.</param>
    /// <returns>The runs, or null when nothing is known about the language.</returns>
    /// <remarks>
    /// Separate from <see cref="Render"/> so the runs can be asserted as data. The invariant worth
    /// asserting is that they are contiguous and cover the input exactly, which is what makes the
    /// rendered block reproduce its source whatever the scanner decided.
    /// </remarks>
    public static IReadOnlyList<CodeToken>? Scan(string code, string? info)
    {
        ArgumentNullException.ThrowIfNull(code);

        return Find(info) is { } syntax ? CodeSyntaxScanner.Scan(code, syntax) : null;
    }

    /// <summary>Whether a fence's info string names a language this can colour.</summary>
    /// <param name="info">The fence's info string, or null.</param>
    /// <returns>Whether it is recognised.</returns>
    public static bool Knows(string? info) => Find(info) is not null;

    /// <summary>
    /// Resolves a fence's info string to a language.
    /// </summary>
    /// <remarks>
    /// Only the first word is read: an info string may carry attributes, as in
    /// <c>```python title="setup.py"</c>, and treating the whole of it as a name would recognise
    /// nothing.
    /// </remarks>
    private static CodeSyntax? Find(string? info)
    {
        if (string.IsNullOrWhiteSpace(info))
        {
            return null;
        }

        var name = info.Trim();
        var space = name.AsSpan().IndexOfAny(' ', '\t');
        if (space >= 0)
        {
            name = name[..space];
        }

        return Languages.GetValueOrDefault(name.ToLowerInvariant());
    }

    /// <summary>
    /// Maps a token kind to a style.
    /// </summary>
    /// <remarks>
    /// The sixteen named colours rather than hex, so the terminal's own palette decides what they
    /// look like. A fixed hex scheme is legible on the background its author used and can be
    /// invisible on the opposite one, and this output also has to survive a light terminal.
    /// </remarks>
    private static Style StyleFor(CodeTokenKind kind) => kind switch
    {
        CodeTokenKind.Keyword => new Style(Color.Blue),
        CodeTokenKind.String => new Style(Color.Green),
        CodeTokenKind.Number => new Style(Color.Aqua),
        CodeTokenKind.Comment => new Style(Color.Grey),
        _ => Style.Plain,
    };

    private static Dictionary<string, CodeSyntax> Build()
    {
        var languages = new Dictionary<string, CodeSyntax>(StringComparer.Ordinal);

        Add(
            ["c", "h", "cpp", "c++", "cc", "hpp", "cxx", "objc"],
            "alignas alignof auto bool break case catch char class const constexpr continue decltype "
                + "default delete do double dynamic_cast else enum explicit extern false float for "
                + "friend goto if inline int long mutable namespace new noexcept nullptr operator "
                + "private protected public register return short signed sizeof static static_cast "
                + "struct switch template this throw true try typedef typeid typename union unsigned "
                + "using virtual void volatile while",
            ["//"],
            SlashComments,
            QuoteStrings);

        Add(
            ["csharp", "cs", "c#"],
            "abstract as async await base bool break byte case catch char checked class const "
                + "continue decimal default delegate do double dynamic else enum event explicit "
                + "extern false finally fixed float for foreach get global goto if implicit in init "
                + "int interface internal is lock long nameof namespace new null object operator out "
                + "override params private protected public readonly record ref required return sbyte "
                + "sealed set short sizeof stackalloc static string struct switch this throw true try "
                + "typeof uint ulong unchecked unsafe ushort using value var virtual void volatile "
                + "when where while with yield",
            ["//"],
            SlashComments,
            QuoteStrings);

        Add(
            ["java", "kotlin", "kt", "scala", "groovy", "dart", "swift"],
            "abstract actual as assert boolean break byte case catch char class companion const "
                + "constructor continue data default do double else enum expect extends false final "
                + "finally float for fun goto if implements import in instanceof int interface "
                + "internal is lateinit let long native new null object open operator override "
                + "package private protected public record return sealed short static super suspend "
                + "switch synchronized this throw throws transient try typealias val var void "
                + "volatile when while",
            ["//"],
            SlashComments,
            QuoteStrings);

        Add(
            ["javascript", "js", "jsx", "mjs", "cjs", "typescript", "ts", "tsx"],
            "any as async await boolean break case catch class const continue debugger declare "
                + "default delete do else enum export extends false finally for from function get "
                + "if implements import in instanceof interface keyof let namespace never new null "
                + "number of package private protected public readonly return satisfies set static "
                + "string super switch symbol this throw true try type typeof undefined unknown var "
                + "void while with yield",
            ["//"],
            SlashComments,
            BacktickStrings);

        Add(
            ["go", "golang"],
            "append break cap case chan close complex const continue copy default defer delete else "
                + "fallthrough false for func go goto if import int int64 interface len make map new "
                + "nil package panic range recover return select string struct switch true type var",
            ["//"],
            SlashComments,
            BacktickStrings);

        Add(
            ["rust", "rs"],
            "as async await break const continue crate dyn else enum extern false fn for if impl in "
                + "let loop match mod move mut pub ref return self Self static struct super trait "
                + "true type union unsafe use where while",
            ["//"],
            SlashComments,
            QuoteStrings);

        Add(
            ["python", "py", "python3"],
            "and as assert async await break class continue def del elif else except False finally "
                + "for from global if import in is lambda match None nonlocal not or pass raise "
                + "return self True try while with yield",
            ["#"],
            NoBlockComments,
            PythonStrings);

        Add(
            ["ruby", "rb"],
            "alias and begin break case class def defined do else elsif end ensure false for if in "
                + "module next nil not or redo rescue retry return self super then true undef unless "
                + "until when while yield",
            ["#"],
            NoBlockComments,
            QuoteStrings);

        Add(
            ["bash", "sh", "shell", "zsh", "ksh", "console"],
            "alias break case cd continue declare do done echo elif else esac eval exec exit export "
                + "fi for function if in local read readonly return select set shift source then "
                + "trap unset until while",
            ["#"],
            NoBlockComments,
            QuoteStrings);

        Add(
            ["powershell", "ps1", "pwsh", "posh"],
            "begin break catch class continue data define do dynamicparam else elseif end enum exit "
                + "filter finally for foreach from function hidden if in param process return static "
                + "switch throw trap try until using var while",
            ["#"],
            [("<#", "#>")],
            QuoteStrings);

        Add(
            ["sql", "postgresql", "mysql", "sqlite", "tsql", "plsql"],
            "add all alter and as asc begin between by case cascade check column commit constraint "
                + "create cross default delete desc distinct drop else end exists foreign from full "
                + "group having if in index inner insert into is join key left like limit not null "
                + "offset on or order outer primary references right rollback select set table then "
                + "transaction union unique update values view when where with",
            ["--"],
            SlashComments,
            [("'", "'"), ("\"", "\"")]);

        Add(["json", "jsonc", "json5"], "true false null", ["//"], SlashComments, DoubleQuoteOnly);

        Add(
            ["yaml", "yml", "toml"],
            "true false null yes no on off",
            ["#"],
            NoBlockComments,
            QuoteStrings);

        Add(["css", "scss", "sass", "less"], string.Empty, [], SlashComments, QuoteStrings);

        Add(
            ["html", "xml", "xhtml", "svg", "vue", "svelte"],
            string.Empty,
            [],
            [("<!--", "-->")],
            QuoteStrings);

        Add(
            ["dockerfile", "docker"],
            "add arg cmd copy entrypoint env expose from healthcheck label run shell stopsignal user "
                + "volume workdir as",
            ["#"],
            NoBlockComments,
            QuoteStrings);

        return languages;

        void Add(
            string[] names,
            string keywords,
            string[] lineComments,
            (string Open, string Close)[] blockComments,
            (string Open, string Close)[] strings)
        {
            var syntax = new CodeSyntax(
                keywords.Length == 0
                    ? new HashSet<string>(StringComparer.Ordinal)
                    : new HashSet<string>(
                        keywords.Split(' ', StringSplitOptions.RemoveEmptyEntries),
                        StringComparer.Ordinal),
                lineComments,
                blockComments,
                strings,
                EscapeWithBackslash: true);

            foreach (var name in names)
            {
                languages[name] = syntax;
            }
        }
    }
}
