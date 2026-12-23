// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    /// Describes a model's block geometry, naming recurrent and sliding layouts when present.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <returns>A phrase such as <c>48 layers, 40 sliding</c>.</returns>
    /// <remarks>
    /// Shared by <c>fit</c> and <c>run</c> for the same reason the bars are: one fact, printed once.
    /// The block count alone is actively misleading beside a cache size, because it is the number
    /// the cache is <em>not</em> computed from — 48 blocks and 5.4 GB at a 262144 context reads as
    /// an arithmetic error until the reader knows that 40 of them hold a 1024-token window instead.
    /// </remarks>
    public static string Layers(ModelInfo model)
    {
        ArgumentNullException.ThrowIfNull(model);

        var notes = new List<string>();

        if (model.AttentionLayerCount == 0 && model.RecurrentStateBytes > 0)
        {
            notes.Add("recurrent state only");
        }
        else if (model.IsHybrid)
        {
            notes.Add($"{model.AttentionLayerCount} with a KV cache");
        }

        if (model.HasSlidingWindow)
        {
            notes.Add($"{model.SlidingLayerCount} sliding over {model.SlidingWindow}");
        }

        return notes.Count == 0
            ? $"{model.BlockCount} layers"
            : $"{model.BlockCount} layers, {string.Join(", ", notes)}";
    }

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

        if (!estimate.IsPlacementKnown)
        {
            reporter.Columns(
            [
                ConsoleRow.Of(ConsoleCell.Left("weights"), ConsoleCell.Right(ConsoleReporter.Format((long)estimate.WeightsBytes))),
                ConsoleRow.Of(ConsoleCell.Left("KV cache"), ConsoleCell.Right(ConsoleReporter.Format((long)estimate.KvCacheBytes))),
                ConsoleRow.Of(ConsoleCell.Left("compute"), ConsoleCell.Right(ConsoleReporter.Format((long)estimate.ComputeBufferBytes))),
                ConsoleRow.Of(ConsoleCell.Left("[bold]total lower bound[/]"), ConsoleCell.Right(ConsoleReporter.Format((long)estimate.TotalBytes))),
            ]);
            reporter.Note("CPU/GPU distribution is unknown.");
            return;
        }

        var glyphs = reporter.Glyphs;
        var deviceWeights = estimate.WeightsBytes > estimate.HostProjectorBytes
            ? estimate.WeightsBytes - estimate.HostProjectorBytes
            : 0UL;
        var rows = new List<ConsoleRow>
        {
            Band("weights", deviceWeights, capacity, glyphs.Primary, glyphs.Empty, "green"),
            Band("KV cache", estimate.KvCacheBytes, capacity, glyphs.Secondary, glyphs.Empty, "yellow"),
            Band("compute", estimate.ComputeBufferBytes, capacity, glyphs.Tertiary, glyphs.Empty, "blue"),
        };

        // The total is stated against the budget rather than drawn: when it exceeds the device a bar
        // would simply be full, and the capacity is the fact a full bar cannot express.
        //
        // Yellow, not red. Red is what Failure prints in, and this plan is advice that is never
        // enforced - the run proceeds, `llama-server` fits the parameters itself, and the warning
        // line below states the consequence. Spending the failure colour here would leave nothing
        // to distinguish a prediction from a load that actually did not start.
        var budgetTotal = checked(deviceWeights + estimate.KvCacheBytes + estimate.ComputeBufferBytes);
        var overflows = budgetTotal > capacity;
        rows.Add(ConsoleRow.Of(
            ConsoleCell.Left("[bold]total[/]"),
            ConsoleCell.Right(overflows
                ? $"[bold yellow]{ConsoleReporter.Format((long)budgetTotal)}[/]"
                : $"[bold]{ConsoleReporter.Format((long)budgetTotal)}[/]"),
            ConsoleCell.Left($"[grey]of {ConsoleReporter.Format((long)capacity)} {Markup.Escape(where)}[/]")));

        if (estimate.HostProjectorBytes > 0)
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left("host projector"),
                ConsoleCell.Right(ConsoleReporter.Format((long)estimate.HostProjectorBytes)),
                ConsoleCell.Left($"[grey]host memory ({ConsoleReporter.Format((long)estimate.TotalBytes)} combined)[/]")));
        }

        reporter.Columns(rows);
    }

    /// <summary>
    /// Draws one band of the breakdown against the budget.
    /// </summary>
    /// <remarks>
    /// A band that exceeds the budget on its own is not recoloured. Its bar is already full while
    /// its neighbours are not, which says which band is responsible without spending a second
    /// signal on it — and recolouring would have to overwrite the band's own identity colour, so the
    /// KV cache band in particular would look unchanged in the case it most often causes.
    /// </remarks>
    private static ConsoleRow Band(
        string name, ulong bytes, ulong capacity, char fill, char empty, string colour) =>
        ConsoleRow.Of(
            ConsoleCell.Left(name),
            ConsoleCell.Right(ConsoleReporter.Format((long)bytes)),
            ConsoleCell.Left($"[{colour}]{ConsoleLayout.Bar(bytes, capacity, fill, empty)}[/]"));
}
