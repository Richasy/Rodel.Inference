using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Writes one streamed answer, rendering Markdown as it completes.
/// </summary>
/// <remarks>
/// Shared by both placements — a worker this process owns and a service it attached to — for the
/// same reason the chat loop is shared: two copies grow two different behaviours, and the answer is
/// the one thing a user looks at every single turn.
/// <para>
/// The writer is a constructor argument rather than the global <c>AnsiConsole</c>, exactly as
/// <see cref="ConsoleReporter"/> does it, because the redirect rule below is only a rule if a test
/// can read what was written.
/// </para>
/// </remarks>
internal sealed class AnswerWriter
{
    private readonly MarkdownBlockAccumulator _accumulator = new();
    private readonly TextWriter _writer;
    private readonly IAnsiConsole _console;
    private readonly bool _render;
    private bool _thinking;
    private bool _wroteAnything;

    /// <summary>Creates a writer.</summary>
    /// <param name="writer">Where the answer goes.</param>
    /// <param name="render">
    /// Whether to render Markdown. False writes the model's Markdown through untouched, which is
    /// what <c>rin run model "prompt" &gt; answer.md</c> wants — the answer, not a drawing of it.
    /// A terminal-shaped file is the defect ollama still carries in
    /// <see href="https://github.com/ollama/ollama/issues/16785">#16785</see>.
    /// </param>
    public AnswerWriter(TextWriter writer, bool render)
    {
        _writer = writer;
        _render = render;
        _console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(writer),
            Ansi = render ? AnsiSupport.Detect : AnsiSupport.No,
            ColorSystem = ColorSystemSupport.Detect,
        });
    }

    /// <summary>Creates a writer over the process console.</summary>
    /// <returns>A writer that renders only when standard output is a terminal.</returns>
    public static AnswerWriter ForConsole() => new(Console.Out, !Console.IsOutputRedirected);

    /// <summary>
    /// Notes that the model is reasoning.
    /// </summary>
    /// <remarks>
    /// Acknowledged but never printed as content: reasoning is a separate channel, and interleaving
    /// it with the answer is what that split exists to prevent.
    /// </remarks>
    public void Reasoning()
    {
        if (_thinking || !_render)
        {
            return;
        }

        _thinking = true;
        _writer.Write("(thinking) ");
    }

    /// <summary>Reports a tool call the model made.</summary>
    /// <param name="toolName">The tool's name.</param>
    public void Tool(string toolName)
    {
        ClearThinking();
        _console.MarkupLine($"[grey][[tool: {Markup.Escape(toolName)}]][/]");
        _wroteAnything = true;
    }

    /// <summary>
    /// Adds a delta of answer text, rendering any block it completed.
    /// </summary>
    /// <param name="text">The text just received.</param>
    public void Text(string text)
    {
        if (text.Length == 0)
        {
            return;
        }

        ClearThinking();

        if (!_render)
        {
            _writer.Write(text);
            _wroteAnything = true;
            return;
        }

        foreach (var block in _accumulator.Add(text))
        {
            Write(block);
        }
    }

    /// <summary>
    /// Renders whatever is still held and ends the answer.
    /// </summary>
    /// <remarks>
    /// The tail is written even when it is an unclosed fence: an answer that stopped mid-block is
    /// still the answer, and withholding it to protect the formatting would lose it.
    /// </remarks>
    public void Complete()
    {
        ClearThinking();

        if (_render && _accumulator.Flush() is { Length: > 0 } tail)
        {
            Write(tail);
        }

        if (!_render && _wroteAnything)
        {
            _writer.WriteLine();
        }
    }

    private void Write(string markdown)
    {
        var document = Rodel.Inference.Markdown.MarkdownDocument.Parse(markdown);
        foreach (var renderable in MarkdownConsoleRenderer.Render(document))
        {
            // Wrapped in Rows so the line is terminated whatever the block was: a Panel or a Table
            // ends its own line, a Markup does not, and a paragraph running into the next heading
            // is what that difference looks like. Measured as the only one of the three
            // arrangements tried that also leaves no trailing whitespace, which would otherwise
            // reach a redirected file.
            _console.Write(new Rows(renderable));
            _console.WriteLine();
        }

        _wroteAnything = true;
    }

    /// <summary>
    /// Removes the reasoning indicator once real content arrives.
    /// </summary>
    private void ClearThinking()
    {
        if (!_thinking)
        {
            return;
        }

        _thinking = false;
        _writer.Write('\r');
    }
}
