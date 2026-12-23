// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Markdown;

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
/// <para>
/// It owns the spinner as well as the answer, because both draw on the same line and a line can
/// only have one owner.
/// </para>
/// </remarks>
internal sealed class AnswerWriter : IDisposable
{
    private readonly MarkdownBlockAccumulator _accumulator = new();
    private readonly MarkdownReferenceScope _references = new();
    private readonly List<DefinedLinkReference> _deferredDefinitions = [];
    private readonly HashSet<string> _emittedDefinitionKeys = new(StringComparer.Ordinal);
    private readonly TextWriter _writer;
    private readonly IAnsiConsole _console;
    private readonly bool _render;
    private readonly bool _showThinking;
    private readonly ConsoleSpinner _spinner;
    private bool _thinkingOpen;
    private bool _thinkingEndedWithNewline = true;
    private bool _rawTextEndedWithNewline = true;
    private bool _wroteAnything;
    private bool _completed;
    private bool _disposed;

    /// <summary>Creates a writer.</summary>
    /// <param name="writer">Where the answer goes.</param>
    /// <param name="render">
    /// Whether to render Markdown. False writes the model's Markdown through untouched, which is
    /// what <c>rin run model "prompt" &gt; answer.md</c> wants — the answer, not a drawing of it.
    /// A terminal-shaped file is the defect ollama still carries in
    /// <see href="https://github.com/ollama/ollama/issues/16785">#16785</see>.
    /// </param>
    /// <param name="showThinking">Whether the model's reasoning is written alongside the answer.</param>
    /// <param name="spinnerLabel">What the spinner says while nothing has arrived.</param>
    /// <remarks>
    /// Neither of the last two is defaulted. Every call site decides both, and a defaulted argument
    /// cannot be seen to be missing — the shape this repository already recorded against
    /// <c>--mmproj</c>, which was never passed to a worker while every part around it looked
    /// complete.
    /// </remarks>
    public AnswerWriter(
        TextWriter writer,
        bool render,
        bool showThinking,
        string spinnerLabel)
        : this(writer, render, showThinking, spinnerLabel, TimeProvider.System)
    {
    }

    /// <summary>Creates a writer backed by an explicit <see cref="TimeProvider"/>.</summary>
    internal AnswerWriter(
        TextWriter writer,
        bool render,
        bool showThinking,
        string spinnerLabel,
        TimeProvider timeProvider)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(timeProvider);

        _writer = writer;
        _render = render;
        _showThinking = showThinking;
        _console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(writer),
            Ansi = render ? AnsiSupport.Detect : AnsiSupport.No,
            ColorSystem = ColorSystemSupport.Detect,
        });

        // Given nowhere to draw when not rendering, rather than a rule about when to keep quiet.
        // A spinner reaching a file is ollama #4686.
        _spinner = new ConsoleSpinner(
            render ? writer : null,
            spinnerLabel,
            _console.Profile.Capabilities.Unicode,
            _console.Profile.Capabilities.Ansi,
            timeProvider);
    }

    /// <summary>Creates a writer over the process console.</summary>
    /// <param name="mode">What the caller asked to do with reasoning.</param>
    /// <param name="spinnerLabel">What the spinner says while nothing has arrived.</param>
    /// <returns>A writer that renders only when standard output is a terminal.</returns>
    public static AnswerWriter ForConsole(ThinkingDisplay mode, string spinnerLabel)
    {
        var render = !Console.IsOutputRedirected;
        return new AnswerWriter(
            Console.Out,
            render,
            ThinkingDisplayPolicy.ShouldShow(mode, render),
            spinnerLabel);
    }

    /// <summary>Starts waiting for the model.</summary>
    public void Begin() => _spinner.Start();

    /// <summary>
    /// Adds a delta of the model's reasoning.
    /// </summary>
    /// <param name="text">The reasoning just received.</param>
    /// <remarks>
    /// <para>
    /// Written as plain grey text, never through the Markdown renderer. Reasoning is a stream of
    /// consciousness that routinely ends inside an unclosed fence, and rendering it would give it
    /// the same visual weight as the answer it is subordinate to.
    /// </para>
    /// <para>
    /// <b>The spinner keeps running when reasoning is hidden.</b> That is the whole phase during
    /// which nothing else appears, so stopping here would leave a still screen for exactly as long
    /// as the model thinks. ollama's condition is the same one.
    /// </para>
    /// </remarks>
    public void Reasoning(string text)
    {
        ArgumentNullException.ThrowIfNull(text);

        if (!_showThinking || text.Length == 0)
        {
            return;
        }

        _spinner.Stop();
        FlushPendingTextForChannelSwitch();

        if (!_thinkingOpen)
        {
            _thinkingOpen = true;
            if (_render)
            {
                _console.MarkupLine("[grey]thinking[/]");
            }
            else
            {
                _writer.WriteLine("thinking");
            }
        }

        // Escaped, because a model reasons in prose that contains brackets constantly and Spectre
        // reads those as markup. Written raw when not rendering, so a forced archive holds the
        // model's own text rather than a drawing of it.
        if (_render)
        {
            _console.Markup($"[grey]{Markup.Escape(text)}[/]");
        }
        else
        {
            _writer.Write(text);
        }

        _thinkingEndedWithNewline = text[^1] is '\n';
        _wroteAnything = true;
    }

    /// <summary>Reports a tool call the model made.</summary>
    /// <param name="toolName">The tool's name.</param>
    public void Tool(string toolName)
    {
        ArgumentNullException.ThrowIfNull(toolName);

        _spinner.Stop();
        CloseThinking();
        FlushPendingTextForChannelSwitch();
        _console.MarkupLine($"[grey][[tool: {Markup.Escape(toolName)}]][/]");
        _wroteAnything = true;
    }

    /// <summary>
    /// Adds a delta of answer text, rendering any block it completed.
    /// </summary>
    /// <param name="text">The text just received.</param>
    public void Text(string text)
    {
        ArgumentNullException.ThrowIfNull(text);

        if (text.Length == 0)
        {
            return;
        }

        _spinner.Stop();
        CloseThinking();

        if (!_render)
        {
            _writer.Write(text);
            _rawTextEndedWithNewline = text[^1] is '\n';
            _wroteAnything = true;
            return;
        }

        foreach (var block in _accumulator.Add(text))
        {
            Write(block);
        }
    }

    /// <summary>
    /// Renders whatever is still held and ends the answer. Idempotent across repeated calls and
    /// disposal.
    /// </summary>
    /// <remarks>
    /// The tail is written even when it is an unclosed fence: an answer that stopped mid-block is
    /// still the answer, and withholding it to protect the formatting would lose it.
    /// </remarks>
    public void Complete()
    {
        if (_completed)
        {
            return;
        }

        _completed = true;
        _spinner.Stop();
        CloseThinking();

        if (_render)
        {
            if (_accumulator.Flush() is { Length: > 0 } tail)
            {
                Write(tail);
            }

            FlushUnresolvedDefinitions();
        }

        if (!_render && _wroteAnything)
        {
            _writer.WriteLine();
            _rawTextEndedWithNewline = true;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Complete();
        _spinner.Dispose();
    }

    private void FlushPendingTextForChannelSwitch()
    {
        if (_render)
        {
            if (_accumulator.Flush() is { Length: > 0 } tail)
            {
                Write(tail);
            }

            return;
        }

        if (!_rawTextEndedWithNewline)
        {
            _writer.WriteLine();
            _rawTextEndedWithNewline = true;
        }
    }

    private void Write(string markdown)
    {
        var newlyDefined = new List<DefinedLinkReference>();
        var document = MarkdownParser.ParseBlock(
            markdown,
            MarkdownParseOptions.Default,
            _references,
            newlyDefined);

        foreach (var renderable in MarkdownConsoleRenderer.Render(document, _console.Profile.Capabilities.Links))
        {
            // Wrapped in Rows so the line is terminated whatever the block was: a Panel or a Table
            // ends its own line, a Markup does not, and a paragraph running into the next heading
            // is what that difference looks like. Measured as the only one of the three
            // arrangements tried that also leaves no trailing whitespace, which would otherwise
            // reach a redirected file.
            _console.Write(new Rows(renderable));
            _console.WriteLine();
            _wroteAnything = true;
        }

        foreach (var defined in newlyDefined)
        {
            if (_references.UnresolvedReferenceKeys.Remove(defined.NormalizedKey))
            {
                // A prior block already printed an unresolved reference to this label; emit the
                // definition visibly in document order so its destination is never silently dropped.
                EmitDefinition(defined);
            }
            else if (!_references.ResolvedKeys.Contains(defined.NormalizedKey))
            {
                _deferredDefinitions.Add(defined);
            }
        }
    }

    private void FlushUnresolvedDefinitions()
    {
        if (_deferredDefinitions.Count == 0)
        {
            return;
        }

        foreach (var defined in _deferredDefinitions)
        {
            if (!_references.ResolvedKeys.Contains(defined.NormalizedKey))
            {
                EmitDefinition(defined);
            }
        }

        _deferredDefinitions.Clear();
    }

    private void EmitDefinition(DefinedLinkReference defined)
    {
        if (!_emittedDefinitionKeys.Add(defined.NormalizedKey))
        {
            return;
        }

        var escapedLabel = Markup.Escape(defined.Label);
        var escapedDestination = Markup.Escape(defined.Definition.Destination);
        var destinationMarkup = _console.Profile.Capabilities.Links
            ? $"[link={escapedDestination}]{escapedDestination}[/]"
            : escapedDestination;

        var line = string.IsNullOrEmpty(defined.Definition.Title)
            ? $"[grey][[{escapedLabel}]]:[/] {destinationMarkup}"
            : $"[grey][[{escapedLabel}]]:[/] {destinationMarkup} [grey]\"{Markup.Escape(defined.Definition.Title)}\"[/]";

        _console.Write(new Rows(new Markup(line)));
        _console.WriteLine();
        _wroteAnything = true;
    }

    /// <summary>
    /// Ends the reasoning section once the answer, or a tool call, begins.
    /// </summary>
    /// <remarks>
    /// The blank line is what separates the two channels on screen. Reasoning arrives in arbitrary
    /// fragments, so whether it already ended a line is tracked rather than assumed — ollama checks
    /// the same thing before closing its own block.
    /// </remarks>
    private void CloseThinking()
    {
        if (!_thinkingOpen)
        {
            return;
        }

        _thinkingOpen = false;

        if (!_thinkingEndedWithNewline)
        {
            _writer.WriteLine();
        }

        _writer.WriteLine();
    }
}
