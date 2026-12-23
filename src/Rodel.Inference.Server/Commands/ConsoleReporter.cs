// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Payloads;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Writes the progress and plan output the CLI shows while preparing a model.
/// </summary>
/// <remarks>
/// Preparing a model can take minutes and involves several distinct stages, so silence reads as a
/// hang. Showing the stages, and the provenance of what is about to run, is the experience decision
/// recorded in the roadmap: the user should never have to guess why a model is slow or what was
/// actually loaded.
/// <para>
/// Rendering goes through a Spectre console built over the same <see cref="TextWriter"/> the
/// reporter was given, rather than the global <c>AnsiConsole</c>. Keeping the writer as the seam is
/// what lets the rules below be asserted at all — a global would make the output untestable — and
/// the ANSI support is pinned off for a redirected stream, so no escape byte can reach a file. That
/// is the defect ollama still carries in
/// <see href="https://github.com/ollama/ollama/issues/16785">#16785</see>.
/// </para>
/// </remarks>
internal sealed class ConsoleReporter
{
    private readonly TextWriter _writer;
    private readonly bool _interactive;
    private string? _currentFile;
    private DateTimeOffset? _startedAt;
    private int _lastPercent = -1;
    private int _highWaterPercent = -1;

    public ConsoleReporter(TextWriter writer, bool interactive)
    {
        _writer = writer;
        _interactive = interactive;
        Console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(writer),
            Ansi = interactive ? AnsiSupport.Detect : AnsiSupport.No,
            ColorSystem = interactive ? ColorSystemSupport.Detect : ColorSystemSupport.NoColors,
            Interactive = interactive ? InteractionSupport.Detect : InteractionSupport.No,
            // CI enrichers run after capability detection and can re-enable ANSI on redirected writers.
            Enrichment = new ProfileEnrichment { UseDefaultEnrichers = interactive },
        });

        Glyphs = ConsoleLayout.GlyphsFor(Console);
    }

    /// <summary>Gets the marks this console can actually draw.</summary>
    public ConsoleGlyphs Glyphs { get; }

    /// <summary>Gets the console the layout helpers render through.</summary>
    public IAnsiConsole Console { get; }

    /// <summary>Gets the width available for content.</summary>
    public int Width => Console.Profile.Width;

    /// <summary>Writes a blank line.</summary>
    public void Blank() => Console.WriteLine();

    /// <summary>
    /// Writes a section heading, with optional metadata aligned to the right.
    /// </summary>
    /// <param name="name">The section's name.</param>
    /// <param name="metadata">Dimmed metadata for the right-hand side, already marked up.</param>
    public void Section(string name, string? metadata) =>
        Console.Write(ConsoleLayout.Heading(Markup.Escape(name), metadata, Width));

    /// <summary>Writes rows of aligned columns, wrapping the final one to the console width.</summary>
    /// <param name="rows">The rows.</param>
    public void Columns(IReadOnlyList<ConsoleRow> rows) =>
        Console.Write(ConsoleLayout.Columns(rows, width: Width));

    /// <summary>Writes one already-marked-up detail line.</summary>
    /// <param name="markup">The marked-up text.</param>
    public void Rich(string markup) => Console.Write(ConsoleLayout.Line("    " + markup));

    /// <summary>
    /// Writes a dimmed sentence, wrapped so its continuation stays indented.
    /// </summary>
    /// <remarks>
    /// An explanation is a sentence, and left to the console it wraps to column zero — which broke
    /// the command <c>rin serve</c> across two lines in the middle of the advice to run it.
    /// </remarks>
    /// <param name="markup">The marked-up text.</param>
    public void Note(string markup) =>
        Console.Write(ConsoleLayout.Wrapped(
            ConsoleLayout.Commands(markup), indent: 4, width: Width, style: "grey"));

    /// <summary>
    /// Writes a path or URL, shortened through the middle when it cannot fit.
    /// </summary>
    /// <param name="value">The path or URL.</param>
    public void Path(string value) =>
        Rich($"[grey]{Markup.Escape(ConsoleLayout.Ellipsis(value, Math.Max(16, Width - 6)))}[/]");

    public void Section(string name) => Console.MarkupLine($"  [bold]{Markup.Escape(name)}[/]");

    public void Detail(string text) => Console.MarkupLine($"    {Markup.Escape(text)}");

    public void Warning(string text) => Console.MarkupLine($"  [yellow]{Glyphs.Warn}[/] {Markup.Escape(text)}");

    public void Failure(string text) => Console.MarkupLine($"  [red]{Glyphs.Bad}[/] {Markup.Escape(text)}");

    /// <summary>Writes a satisfied condition.</summary>
    /// <param name="text">What is fine.</param>
    public void Success(string text) => Console.MarkupLine($"  [green]{Glyphs.Ok}[/] {Markup.Escape(text)}");

    /// <summary>
    /// Writes a refusal: a marked first line, then indented detail, blank lines kept blank.
    /// </summary>
    /// <param name="lines">The composed refusal.</param>
    public void Refusal(IReadOnlyList<string> lines)
    {
        ArgumentNullException.ThrowIfNull(lines);

        for (var i = 0; i < lines.Count; i++)
        {
            if (i == 0)
            {
                Failure(lines[i]);
            }
            else if (lines[i].Length == 0)
            {
                _writer.WriteLine();
            }
            else
            {
                Detail(lines[i]);
            }
        }
    }

    /// <summary>
    /// Draws a file's transfer progress.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>The bar never retreats.</b> A transfer can legitimately restart from zero — a server that
    /// ignores a range request answers with the whole body, and the staged file is begun again — but
    /// a percentage that falls is read as lost work. ollama
    /// <see href="https://github.com/ollama/ollama/issues/8484">#8484</see> (32 reactions, 66
    /// comments) is exactly that: "the progress often reverts, sometimes after 10-12% or even after
    /// 60%". The counter was right and the display was wrong.
    /// </para>
    /// <para>
    /// Output is throttled to whole percentage points, and on a redirected stream to every tenth,
    /// so a piped or CI log does not fill with megabytes of redraws.
    /// </para>
    /// </remarks>
    /// <param name="progress">What the transfer has completed.</param>
    public void Report(DownloadProgress progress)
    {
        if (progress.Fraction is not { } fraction)
        {
            return;
        }

        var percent = (int)(fraction * 100);

        if (!string.Equals(_currentFile, progress.Path, StringComparison.Ordinal))
        {
            _currentFile = progress.Path;
            _lastPercent = -1;
            _highWaterPercent = -1;
            _startedAt = DateTimeOffset.UtcNow;
        }

        if (percent < _highWaterPercent)
        {
            return;
        }

        _highWaterPercent = percent;

        if (percent == _lastPercent)
        {
            return;
        }

        _lastPercent = percent;

        var filled = percent / 5;
        var bar = $"[green]{new string('=', filled)}[/]{new string(' ', 20 - filled)}";
        var size = Format(progress.BytesCompleted);
        var rate = Rate(progress.BytesCompleted);
        var line = $"    {Markup.Escape(progress.Path)} [[{bar}]] [bold]{percent,3}%[/]  [grey]{size}{rate}[/]";

        if (_interactive)
        {
            // A carriage return rather than a live region: the bar is one line that overwrites
            // itself, so a terminal resize cannot desynchronise a line count the way a re-rendered
            // multi-line region does.
            _writer.Write('\r');
            Console.Markup(line);
            if (percent >= 100)
            {
                _writer.WriteLine();
            }
        }
        else if (percent % 10 == 0)
        {
            Console.MarkupLine(line);
        }
    }

    /// <summary>
    /// Formats the transfer rate, once enough time has passed for it to mean anything.
    /// </summary>
    /// <remarks>
    /// The single most useful comment ever written about ollama's downloads has 116 reactions and
    /// says a stalled transfer resumes at full speed if restarted
    /// (<see href="https://github.com/ollama/ollama/issues/1736">#1736</see>). Nobody can act on
    /// that without being able to see the transfer slow down.
    /// </remarks>
    private string Rate(long bytesCompleted)
    {
        if (_startedAt is not { } started)
        {
            return string.Empty;
        }

        var elapsed = (DateTimeOffset.UtcNow - started).TotalSeconds;
        return elapsed < 1 || bytesCompleted <= 0
            ? string.Empty
            : $"  {Format((long)(bytesCompleted / elapsed))}/s";
    }

    /// <summary>
    /// A sink that draws a backend transfer on the same bar a model download uses.
    /// </summary>
    /// <returns>Something to hand to a payload store or a runtime.</returns>
    /// <remarks>
    /// <para>
    /// One bar for both, because a user watching 137 MB arrive does not care which layer asked for
    /// it. The payload layer reports its own shape rather than <see cref="DownloadProgress"/>
    /// because it does not reference the model store; this is where the two meet.
    /// </para>
    /// <para>
    /// Synchronous, not <see cref="Progress{T}"/>. That type marshals its callback to a captured
    /// synchronization context or the thread pool, which is right for a UI thread and wrong for a
    /// console: the writes would interleave with everything else this reporter emits and could
    /// arrive after the transfer had finished.
    /// </para>
    /// </remarks>
    /// <summary>
    /// A synchronous sink that draws a model download directly on the caller's thread.
    /// </summary>
    /// <returns>Something to hand to <see cref="ModelDownloader"/>.</returns>
    /// <remarks>
    /// Synchronous, not <see cref="Progress{T}"/>, for the same reason as
    /// <see cref="PayloadProgress"/>: thread-pool marshalling can interleave progress lines with
    /// later output or deliver a late tick after <see cref="EndProgress"/> has already run.
    /// </remarks>
    public IProgress<DownloadProgress> DownloadProgress() => new DownloadProgressSink(this);

    private sealed class DownloadProgressSink(ConsoleReporter reporter) : IProgress<DownloadProgress>
    {
        public void Report(DownloadProgress value) => reporter.Report(value);
    }

    public IProgress<PayloadProgress> PayloadProgress() => new PayloadProgressSink(this);

    private sealed class PayloadProgressSink(ConsoleReporter reporter) : IProgress<PayloadProgress>
    {
        public void Report(PayloadProgress value) =>
            reporter.Report(new DownloadProgress(value.Asset, value.BytesCompleted, value.TotalBytes));
    }

    public void EndProgress()
    {
        if (_interactive && _currentFile is not null)
        {
            _writer.WriteLine();
        }

        _currentFile = null;
        _startedAt = null;
        _lastPercent = -1;
        _highWaterPercent = -1;
    }

    public static string Format(long bytes) => bytes switch
    {
        >= 1024L * 1024 * 1024 => $"{bytes / (1024.0 * 1024 * 1024):F1} GB",
        >= 1024 * 1024 => $"{bytes / (1024.0 * 1024):F0} MB",
        >= 1024 => $"{bytes / 1024.0:F0} KB",
        _ => $"{bytes} B",
    };
}
