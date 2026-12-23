// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Server;

/// <summary>
/// A one-line spinner that runs while nothing else has anything to show.
/// </summary>
/// <remarks>
/// <para>
/// It exists for the gap between sending a request and the first token, which on a cold worker with
/// a long prompt is several seconds of a command that otherwise looks hung. It is a <em>waiting</em>
/// affordance and not a generating one: the moment something can be drawn, this stops and gets out
/// of the way, which is also ollama's rule (<c>cmd/cmd.go</c>: the first delta calls
/// <c>p.StopAndClear()</c>).
/// </para>
/// <para>
/// <b>The locking is not incidental.</b> A timer thread and the stream-consuming thread write to one
/// console, and ollama has four open reports of getting exactly this wrong —
/// <see href="https://github.com/ollama/ollama/issues/17181">#17181</see> and
/// <see href="https://github.com/ollama/ollama/issues/17445">#17445</see> are data races on the
/// ticker and the frame index,
/// <see href="https://github.com/ollama/ollama/issues/16409">#16409</see> and
/// <see href="https://github.com/ollama/ollama/issues/16201">#16201</see> are nil dereferences of a
/// spinner that had already been stopped. So <see cref="Stop"/> is idempotent, and no frame can be
/// written after it returns.
/// </para>
/// <para>
/// <b>It writes nothing at all when it is not drawing to a terminal.</b> A spinner in a redirected
/// stream is ollama <see href="https://github.com/ollama/ollama/issues/4686">#4686</see>, where the
/// frames and a console-mode error land in the user's output file.
/// </para>
/// </remarks>
internal sealed class ConsoleSpinner : IDisposable
{
    /// <summary>How often a frame is drawn, matching ollama's ticker.</summary>
    public const int TickMilliseconds = 100;

    private static readonly TimeSpan TickInterval = TimeSpan.FromMilliseconds(TickMilliseconds);

    /// <summary>The frames for a terminal that can draw them.</summary>
    private static readonly string[] UnicodeFrames =
        ["\u280b", "\u2819", "\u2839", "\u2838", "\u283c", "\u2834", "\u2826", "\u2827", "\u2807", "\u280f"];

    /// <summary>The fallback for a terminal that cannot, as shapes rather than shades.</summary>
    private static readonly string[] AsciiFrames = ["|", "/", "-", "\\"];

    private readonly Lock _gate = new();
    private readonly TextWriter? _writer;
    private readonly string[] _frames;
    private readonly bool _ansi;
    private readonly TimeProvider _timeProvider;
    private ITimer? _timer;
    private int _frame;
    private int _drawnWidth;
    private bool _started;
    private bool _stopped;

    /// <summary>Creates a spinner backed by the system clock.</summary>
    /// <param name="writer">Where frames go, or null to draw nothing at all.</param>
    /// <param name="label">The word beside the frame, describing what is being waited for.</param>
    /// <param name="unicode">Whether the terminal can draw the braille frames.</param>
    /// <param name="ansi">Whether the terminal understands an erase-to-end-of-line sequence.</param>
    public ConsoleSpinner(TextWriter? writer, string label, bool unicode, bool ansi = false)
        : this(writer, label, unicode, ansi, TimeProvider.System)
    {
    }

    /// <summary>Creates a spinner backed by an explicit <see cref="TimeProvider"/>.</summary>
    internal ConsoleSpinner(
        TextWriter? writer,
        string label,
        bool unicode,
        bool ansi,
        TimeProvider timeProvider)
    {
        ArgumentNullException.ThrowIfNull(timeProvider);

        _writer = writer;
        Label = label;
        _frames = unicode ? UnicodeFrames : AsciiFrames;
        _ansi = ansi;
        _timeProvider = timeProvider;
    }

    /// <summary>The word this spinner is showing, for tests and for callers that report it.</summary>
    public string Label { get; }

    /// <summary>Begins ticking, or does nothing when there is nowhere to draw.</summary>
    public void Start()
    {
        lock (_gate)
        {
            if (_writer is null || _started || _stopped)
            {
                return;
            }

            _started = true;

            // Drawn once before the first tick, so a fast answer still shows that something was
            // asked rather than a hundred milliseconds of nothing.
            Draw(_writer);

            _timer = _timeProvider.CreateTimer(
                static state => ((ConsoleSpinner)state!).Tick(),
                this,
                TickInterval,
                TickInterval);
        }
    }

    /// <summary>
    /// Stops ticking and erases the line.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Idempotent, and safe to call from a thread other than the one that started it.
    /// </para>
    /// <para>
    /// <b>Never a bare carriage return.</b> That moves the cursor without clearing, so the frame
    /// survives under anything shorter written over it — the defect this replaced, where a
    /// three-character answer appeared as <c>391inking) </c>. Erasing to the end of the line is
    /// preferred because the space fallback leaves the difference in width behind as trailing
    /// whitespace, which is invisible on a terminal and still lands in a copied line.
    /// </para>
    /// </remarks>
    public void Stop()
    {
        ITimer? timer;

        lock (_gate)
        {
            if (_stopped)
            {
                return;
            }

            _stopped = true;
            timer = _timer;
            _timer = null;

            if (_writer is not null && _drawnWidth > 0)
            {
                _writer.Write('\r');

                if (_ansi)
                {
                    _writer.Write("\u001b[K");
                }
                else
                {
                    _writer.Write(new string(' ', _drawnWidth));
                    _writer.Write('\r');
                }

                _writer.Flush();
                _drawnWidth = 0;
            }
        }

        // Disposed outside the lock. A callback already in flight blocks on the gate, sees the flag
        // and returns without writing, so nothing can reach the console after this returns.
        timer?.Dispose();
    }

    /// <inheritdoc />
    public void Dispose() => Stop();

    private void Tick()
    {
        lock (_gate)
        {
            if (_stopped)
            {
                return;
            }

            _frame = (_frame + 1) % _frames.Length;
            Draw(_writer!);
        }
    }

    private void Draw(TextWriter writer)
    {
        var text = $"{_frames[_frame]} {Label}";

        writer.Write('\r');
        writer.Write(text);

        // Frames are one column and the label does not change, so this is constant after the first
        // draw — but it is measured rather than assumed, because the erase depends on it.
        _drawnWidth = Math.Max(_drawnWidth, text.Length);
        writer.Flush();
    }
}
