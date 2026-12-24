// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Spectre.Console;
using System.Globalization;

namespace Rodel.Inference.Server;

/// <summary>
/// Prints what a conversation cost, once, as it ends.
/// </summary>
/// <remarks>
/// <para>
/// <b>The rows are built as data.</b> The whole judgement — which lines exist, what they say, when
/// a caveat is added — is a function of a <see cref="SessionUsage"/>, so it is assertable without a
/// terminal. Only the writing needs a console.
/// </para>
/// <para>
/// <b>Nothing is printed to a redirected stream.</b> A transcript is the answer, and a summary
/// appended to it is decoration in a file somebody is going to read as content. ollama writes its
/// spinner frames and terminal escapes into redirected output —
/// <see href="https://github.com/ollama/ollama/issues/16785">#16785</see> and
/// <see href="https://github.com/ollama/ollama/issues/16840">#16840</see>, both still open — and
/// this is the same rule the answer renderer already follows.
/// </para>
/// </remarks>
internal static class SessionUsageView
{
    /// <summary>
    /// Builds the summary's rows.
    /// </summary>
    /// <param name="usage">What the conversation cost.</param>
    /// <returns>The rows, or an empty list when there is nothing worth saying.</returns>
    public static IReadOnlyList<ConsoleRow> Rows(SessionUsage usage)
    {
        if (!usage.HasAnything)
        {
            return [];
        }

        var rows = new List<ConsoleRow>
        {
            Row("prompt", usage.PromptTokens, Prompt(usage)),
            Row("completion", usage.CompletionTokens, Rate(usage.CompletionTokensPerSecond)),
            Row("total", usage.TotalTokens, string.Empty, bold: true),
        };

        var speculativeUsage = new InferenceUsage { DraftTokens = usage.DraftTokens, AcceptedDraftTokens = usage.AcceptedDraftTokens };
        if (speculativeUsage.DraftAcceptanceRate is { } accepted)
        {
            rows.Add(Row("draft accepted", usage.AcceptedDraftTokens!.Value,
                accepted.ToString("P1", CultureInfo.InvariantCulture) + " of " + Count(usage.DraftTokens!.Value)));
        }

        if (usage.UnmeasuredTurns > 0)
        {
            // Said rather than absorbed. A turn stopped with Ctrl+C ends before the frame carrying
            // its counts, so the total really is short, and a summary that quietly under-reported
            // would be believed. llama.cpp #1021 is the same moment from the other side: statistics
            // that simply never appeared when the user interrupted.
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left("[yellow]not counted[/]"),
                ConsoleCell.Right($"[yellow]{Turns(usage.UnmeasuredTurns)}[/]"),
                ConsoleCell.Left("[grey]ended before reporting, so the total is short[/]")));
        }

        return rows;
    }

    /// <summary>
    /// Writes the summary, unless the destination is a file.
    /// </summary>
    /// <param name="reporter">Where to write.</param>
    /// <param name="usage">What the conversation cost.</param>
    /// <param name="rendering">False when output is redirected, which suppresses the summary.</param>
    public static void Write(ConsoleReporter reporter, SessionUsage usage, bool rendering)
    {
        ArgumentNullException.ThrowIfNull(reporter);

        if (!rendering)
        {
            return;
        }

        var rows = Rows(usage);
        if (rows.Count == 0)
        {
            return;
        }

        // The conversation's last line is directly above, whichever way it ended. Every other
        // section in this CLI is introduced by a blank line and this one is no different.
        reporter.Blank();
        reporter.Section("Session", Heading(usage));
        reporter.Columns(rows);
    }

    /// <summary>
    /// Names the conversation's extent beside the heading.
    /// </summary>
    /// <remarks>
    /// The turn count rather than the speed. The heading first carried the generation rate, which
    /// the completion row states two lines below it — a duplicate that was only visible once the
    /// summary was actually rendered. The heading says how much conversation the numbers cover; the
    /// rows say what it cost.
    /// </remarks>
    private static string Heading(SessionUsage usage) => Turns(usage.Turns);

    /// <summary>
    /// Describes the prompt side, which is where a reused prefix is worth naming.
    /// </summary>
    /// <remarks>
    /// The cached count is the observable that says prefix caching is working, and in a
    /// conversation it is most of the prompt by the third turn — so a prompt total with no mention
    /// of it reads as though every token was recomputed every time.
    /// </remarks>
    private static string Prompt(SessionUsage usage)
    {
        var rate = Rate(usage.PromptTokensPerSecond);
        return usage.CachedPromptTokens > 0
            ? $"{Count(usage.CachedPromptTokens)} cached{(rate.Length > 0 ? ", " + rate : string.Empty)}"
            : rate;
    }

    private static string Rate(double? perSecond) => perSecond is { } rate
        ? $"{rate.ToString("F1", CultureInfo.InvariantCulture)} tok/s"
        : string.Empty;

    private static ConsoleRow Row(string name, int tokens, string note, bool bold = false) => ConsoleRow.Of(
        ConsoleCell.Left(bold ? $"[bold]{name}[/]" : name),
        ConsoleCell.Right(bold ? $"[bold]{Count(tokens)}[/]" : Count(tokens)),
        ConsoleCell.Left(note.Length > 0 ? $"[grey]{note}[/]" : string.Empty));

    private static string Turns(int turns) => turns == 1 ? "1 turn" : $"{turns} turns";

    /// <summary>Groups thousands, because a token total is a quantity rather than a name.</summary>
    private static string Count(int tokens) => tokens.ToString("N0", CultureInfo.InvariantCulture);
}
