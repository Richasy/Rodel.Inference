using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>
/// Writes the progress and plan output the CLI shows while preparing a model.
/// </summary>
/// <remarks>
/// Preparing a model can take minutes and involves several distinct stages, so silence reads as a
/// hang. Showing the stages, and the provenance of what is about to run, is the experience decision
/// recorded in the roadmap: the user should never have to guess why a model is slow or what was
/// actually loaded.
/// </remarks>
internal sealed class ConsoleReporter
{
    private readonly TextWriter _writer;
    private readonly bool _interactive;
    private string? _currentFile;
    private int _lastPercent = -1;
    private int _highWaterPercent = -1;

    public ConsoleReporter(TextWriter writer, bool interactive)
    {
        _writer = writer;
        _interactive = interactive;
    }

    public void Section(string name) => _writer.WriteLine($"  {name}");

    public void Detail(string text) => _writer.WriteLine($"    {text}");

    public void Warning(string text) => _writer.WriteLine($"  ! {text}");

    public void Failure(string text) => _writer.WriteLine($"  x {text}");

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

        var bar = new string('=', percent / 5).PadRight(20);
        var line = $"    {progress.Path} [{bar}] {percent,3}%  {Format(progress.BytesCompleted)}";

        if (_interactive)
        {
            _writer.Write('\r' + line);
            if (percent >= 100)
            {
                _writer.WriteLine();
            }
        }
        else if (percent % 10 == 0)
        {
            _writer.WriteLine(line);
        }
    }

    public void EndProgress()
    {
        if (_interactive && _currentFile is not null)
        {
            _writer.WriteLine();
        }

        _currentFile = null;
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
