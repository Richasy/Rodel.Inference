// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the spinner's contract: what it draws, what it erases, and what it never touches.
/// </summary>
/// <remarks>
/// Every assertion here is about bytes rather than about appearance, because a spinner's defects
/// are all invisible on a terminal — a residue left under a shorter line, a frame written after the
/// answer started, an escape sequence in somebody's file.
/// </remarks>
[TestClass]
public sealed class ConsoleSpinnerTests
{
    [TestMethod]
    public void Start_WritesNothing_WhenThereIsNowhereToDraw()
    {
        // The redirect rule, enforced by construction rather than by a check at each write: a null
        // writer cannot be drawn to. A spinner reaching a file is ollama#4686.
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(writer: null, "thinking", unicode: true, ansi: false, clock);

        spinner.Start();
        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds * 3));
        spinner.Stop();

        Assert.AreEqual(0, clock.CreatedTimerCount);
    }

    [TestMethod]
    public void Start_DrawsBeforeTheFirstTick()
    {
        // A fast answer should still show that something was asked. Waiting for the first tick
        // would leave the first tenth of a second blank, which is most of a short local turn.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false, clock);

        spinner.Start();

        Assert.IsTrue(output.ToString().Contains("thinking", StringComparison.Ordinal), output.ToString());
    }

    [TestMethod]
    public void Tick_AdvancesFramesDeterministically_AsTimeAdvances()
    {
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: false, ansi: false, clock);

        spinner.Start();
        var afterStart = output.ToString();
        StringAssert.Contains(afterStart, "| thinking");

        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds));
        StringAssert.Contains(output.ToString(), "/ thinking");

        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds));
        StringAssert.Contains(output.ToString(), "- thinking");
    }

    [TestMethod]
    public void Stop_ErasesEveryColumnItDrew()
    {
        // The defect this replaced: the old indicator was removed with a bare carriage return,
        // which moves the cursor without clearing, so `(thinking) ` survived under any shorter line
        // written over it — a three-character answer rendered as `391inking) `.
        //
        // The fallback blanks the columns rather than truncating them, so what it guarantees is
        // that nothing is left *visible*; the ANSI path below is the one that leaves nothing at all.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "generating", unicode: false, ansi: false, clock);

        spinner.Start();
        spinner.Stop();

        Assert.AreEqual(string.Empty, Screen(output.ToString()).TrimEnd());
    }

    [TestMethod]
    public void Stop_ErasesToEndOfLine_WhenTheTerminalUnderstandsIt()
    {
        // The space fallback erases exactly as many columns as it drew, so a shorter line written
        // afterwards leaves the difference behind as trailing whitespace — invisible on screen and
        // still present in a copied line. Measured before this: the reasoning header came out as
        // `thinking  `.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: true, clock);

        spinner.Start();
        spinner.Stop();
        output.Write("thinking");

        Assert.IsTrue(output.ToString().Contains("\u001b[K", StringComparison.Ordinal), output.ToString());
        Assert.AreEqual("thinking", Screen(output.ToString()));
    }

    [TestMethod]
    public void Stop_UsesNoEscapeSequence_WhenTheTerminalDoesNotUnderstandOne()
    {
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false, clock);

        spinner.Start();
        spinner.Stop();

        Assert.IsFalse(output.ToString().Contains('\u001b'), output.ToString());
    }

    [TestMethod]
    public void Stop_IsIdempotent()
    {
        // Called from Text, Tool, Complete and Dispose, so it is reached several times in every
        // turn. ollama#16409 and #16201 are both a spinner dereferenced after it had been stopped.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false, clock);

        spinner.Start();
        spinner.Stop();
        var afterFirst = output.ToString();

        spinner.Stop();
        spinner.Stop();

        Assert.AreEqual(afterFirst, output.ToString());
    }

    [TestMethod]
    public void Stop_PreventsAnyLaterFrame()
    {
        // The race ollama#17181 and #17445 report: a ticker thread and the thread printing the
        // answer share one line, and a frame arriving after the answer began corrupts it. Both
        // advancing the clock and firing an already-captured stale callback must write nothing.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false, clock);

        spinner.Start();
        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds));
        spinner.Stop();
        var afterStop = output.ToString();

        Assert.AreEqual(0, clock.ActiveTimerCount);

        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds * 4));
        clock.InvokeAllCapturedCallbacks();

        Assert.AreEqual(afterStop, output.ToString());
    }

    [TestMethod]
    public void Start_AfterStop_DrawsNothing()
    {
        // A turn is over once the answer has been written; a spinner that could be revived would
        // outlive the line it was drawing on.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false, clock);

        spinner.Stop();
        spinner.Start();

        Assert.AreEqual(string.Empty, output.ToString());
        Assert.AreEqual(0, clock.CreatedTimerCount);
    }

    [TestMethod]
    public void Frames_FallBackToAscii_WhenTheTerminalCannotDrawBraille()
    {
        // Same rule the rest of this CLI follows: a glyph the terminal cannot draw is a question
        // mark, and a spinner made of question marks is worse than one made of slashes.
        var output = new StringWriter();
        var clock = new SpinnerTimeProvider();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: false, ansi: false, clock);

        spinner.Start();
        clock.Advance(TimeSpan.FromMilliseconds(ConsoleSpinner.TickMilliseconds * 4));
        spinner.Stop();

        Assert.IsFalse(
            output.ToString().Any(character => character > '\u007f'),
            output.ToString());
    }

    internal sealed class SpinnerTimeProvider : TimeProvider
    {
        private readonly Lock _sync = new();
        private readonly List<PeriodicTestTimer> _allTimers = [];
        private DateTimeOffset _now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

        public int CreatedTimerCount
        {
            get
            {
                lock (_sync)
                {
                    return _allTimers.Count;
                }
            }
        }

        public int ActiveTimerCount
        {
            get
            {
                lock (_sync)
                {
                    return _allTimers.Count(timer => !timer.IsDisposed);
                }
            }
        }

        public override DateTimeOffset GetUtcNow()
        {
            lock (_sync)
            {
                return _now;
            }
        }

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            lock (_sync)
            {
                var timer = new PeriodicTestTimer(callback, state, _now + dueTime, period);
                _allTimers.Add(timer);
                return timer;
            }
        }

        public void Advance(TimeSpan by)
        {
            DateTimeOffset target;
            lock (_sync)
            {
                _now += by;
                target = _now;
            }

            while (true)
            {
                PeriodicTestTimer? next = null;
                lock (_sync)
                {
                    foreach (var timer in _allTimers)
                    {
                        if (!timer.IsDisposed && timer.NextDue <= target && (next is null || timer.NextDue < next.NextDue))
                        {
                            next = timer;
                        }
                    }

                    if (next is null)
                    {
                        return;
                    }

                    next.NextDue = next.Period > TimeSpan.Zero && next.Period != Timeout.InfiniteTimeSpan
                        ? next.NextDue + next.Period
                        : DateTimeOffset.MaxValue;
                }

                next.Invoke();
            }
        }

        public void InvokeAllCapturedCallbacks()
        {
            List<PeriodicTestTimer> snapshot;
            lock (_sync)
            {
                snapshot = [.. _allTimers];
            }

            foreach (var timer in snapshot)
            {
                timer.Invoke();
            }
        }

        internal sealed class PeriodicTestTimer(
            TimerCallback callback,
            object? state,
            DateTimeOffset nextDue,
            TimeSpan period) : ITimer
        {
            public DateTimeOffset NextDue { get; set; } = nextDue;

            public TimeSpan Period { get; private set; } = period;

            public bool IsDisposed { get; private set; }

            public bool Change(TimeSpan dueTime, TimeSpan period)
            {
                if (IsDisposed)
                {
                    return false;
                }

                Period = period;
                return true;
            }

            public void Invoke() => callback(state);

            public void Dispose() => IsDisposed = true;

            public ValueTask DisposeAsync()
            {
                Dispose();
                return ValueTask.CompletedTask;
            }
        }
    }

    /// <summary>
    /// Replays a line the way a terminal would, so residue becomes visible.
    /// </summary>
    /// <param name="raw">What was written.</param>
    /// <returns>The first physical line as it would appear.</returns>
    /// <remarks>
    /// Carriage returns move the cursor and <c>ESC[K</c> truncates from it. Both have to be
    /// honoured rather than stripped: stripping the erase is what makes a broken erase look correct,
    /// which this helper did on its first attempt.
    /// </remarks>
    private static string Screen(string raw)
    {
        var screen = new System.Text.StringBuilder();
        var column = 0;

        for (var i = 0; i < raw.Length; i++)
        {
            var character = raw[i];

            if (character == '\u001b' && i + 2 < raw.Length && raw[i + 1] == '[' && raw[i + 2] == 'K')
            {
                if (column < screen.Length)
                {
                    screen.Length = column;
                }

                i += 2;
                continue;
            }

            if (character == '\r')
            {
                column = 0;
                continue;
            }

            if (character == '\n')
            {
                break;
            }

            while (screen.Length < column)
            {
                screen.Append(' ');
            }

            if (column < screen.Length)
            {
                screen[column] = character;
            }
            else
            {
                screen.Append(character);
            }

            column++;
        }

        return screen.ToString();
    }
}
