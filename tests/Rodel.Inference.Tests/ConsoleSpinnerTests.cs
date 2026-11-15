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
        using var spinner = new ConsoleSpinner(writer: null, "thinking", unicode: true);

        spinner.Start();
        Thread.Sleep(ConsoleSpinner.TickMilliseconds * 3);
        spinner.Stop();
    }

    [TestMethod]
    public void Start_DrawsBeforeTheFirstTick()
    {
        // A fast answer should still show that something was asked. Waiting for the first tick
        // would leave the first tenth of a second blank, which is most of a short local turn.
        var output = new StringWriter();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true);

        spinner.Start();

        Assert.IsTrue(output.ToString().Contains("thinking", StringComparison.Ordinal), output.ToString());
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
        using var spinner = new ConsoleSpinner(output, "generating", unicode: false);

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
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: true);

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
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true, ansi: false);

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
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true);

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
        // answer share one line, and a frame arriving after the answer began corrupts it. Waiting
        // several ticks is what makes the absence meaningful.
        var output = new StringWriter();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true);

        spinner.Start();
        spinner.Stop();
        var afterStop = output.ToString();

        Thread.Sleep(ConsoleSpinner.TickMilliseconds * 4);

        Assert.AreEqual(afterStop, output.ToString());
    }

    [TestMethod]
    public void Start_AfterStop_DrawsNothing()
    {
        // A turn is over once the answer has been written; a spinner that could be revived would
        // outlive the line it was drawing on.
        var output = new StringWriter();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: true);

        spinner.Stop();
        spinner.Start();

        Assert.AreEqual(string.Empty, output.ToString());
    }

    [TestMethod]
    public void Frames_FallBackToAscii_WhenTheTerminalCannotDrawBraille()
    {
        // Same rule the rest of this CLI follows: a glyph the terminal cannot draw is a question
        // mark, and a spinner made of question marks is worse than one made of slashes.
        var output = new StringWriter();
        using var spinner = new ConsoleSpinner(output, "thinking", unicode: false);

        spinner.Start();
        spinner.Stop();

        Assert.IsFalse(
            output.ToString().Any(character => character > '\u007f'),
            output.ToString());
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
