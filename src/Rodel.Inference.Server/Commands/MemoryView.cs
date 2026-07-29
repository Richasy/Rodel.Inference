using Rodel.Inference.Core;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Draws what a load is predicted to cost.
/// </summary>
/// <remarks>
/// Shared by <c>fit</c> and <c>run</c> because it is one fact. They ask about it for different
/// reasons — one is answering a question, the other is about to act on the answer — but a user who
/// ran <c>rin fit</c> and then <c>rin run</c> should recognise the same picture, and two renderings
/// of one prediction is how they come to disagree about what the prediction was.
/// </remarks>
internal static class MemoryView
{
    /// <summary>
    /// Writes the weights, cache and compute bands against a device's free memory.
    /// </summary>
    /// <remarks>
    /// The bars are drawn against the budget rather than against the model's own total, because the
    /// question is "will this fit" and not "what fraction of the model is the cache". Read that way,
    /// an oversized KV cache is visible before any number has been compared — and it is the most
    /// common reason a model does not fit.
    /// </remarks>
    /// <param name="reporter">Where to write.</param>
    /// <param name="estimate">The predicted footprint.</param>
    /// <param name="capacity">The memory the bars are drawn against.</param>
    /// <param name="where">What that capacity is, for the total's line.</param>
    public static void Write(ConsoleReporter reporter, MemoryEstimate estimate, ulong capacity, string where)
    {
        ArgumentNullException.ThrowIfNull(reporter);
        ArgumentNullException.ThrowIfNull(estimate);

        var glyphs = reporter.Glyphs;
        var rows = new List<ConsoleRow>
        {
            Band("weights", estimate.WeightsBytes, capacity, glyphs.Primary, glyphs.Empty, "green"),
            Band("KV cache", estimate.KvCacheBytes, capacity, glyphs.Secondary, glyphs.Empty, "yellow"),
            Band("compute", estimate.ComputeBufferBytes, capacity, glyphs.Tertiary, glyphs.Empty, "blue"),
        };

        // The total is stated against the budget rather than drawn: when it exceeds the device a bar
        // would simply be full, and the capacity is the fact a full bar cannot express.
        var overflows = estimate.TotalBytes > capacity;
        rows.Add(ConsoleRow.Of(
            ConsoleCell.Left("[bold]total[/]"),
            ConsoleCell.Right(overflows
                ? $"[bold red]{ConsoleReporter.Format((long)estimate.TotalBytes)}[/]"
                : $"[bold]{ConsoleReporter.Format((long)estimate.TotalBytes)}[/]"),
            ConsoleCell.Left($"[grey]of {ConsoleReporter.Format((long)capacity)} {Markup.Escape(where)}[/]")));

        reporter.Columns(rows);
    }

    private static ConsoleRow Band(
        string name, ulong bytes, ulong capacity, char fill, char empty, string colour)
    {
        var over = bytes > capacity;
        return ConsoleRow.Of(
            ConsoleCell.Left(name),
            ConsoleCell.Right(over
                ? $"[red]{ConsoleReporter.Format((long)bytes)}[/]"
                : ConsoleReporter.Format((long)bytes)),
            ConsoleCell.Left($"[{(over ? "red" : colour)}]{ConsoleLayout.Bar(bytes, capacity, fill, empty)}[/]"));
    }
}
