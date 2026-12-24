// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference;

namespace Rodel.Inference.Server;

/// <summary>
/// What a whole conversation cost, accumulated a turn at a time.
/// </summary>
/// <remarks>
/// <para>
/// <b>Rates are aggregated as totals, never as an average of averages.</b> The speed of a
/// conversation is every token it produced over every millisecond it spent producing them; the mean
/// of the per-turn rates weights a two-token turn the same as a thousand-token one and is a
/// different, wrong number. That is the reason the canonical measurement carries durations rather
/// than the rates the backend also publishes.
/// </para>
/// <para>
/// <b>Turns that reported nothing are counted, not ignored.</b> A turn cancelled with Ctrl+C ends
/// without the trailing frame that carries the counts, so its tokens are unknowable — and a total
/// that quietly omits them is confidently wrong in the direction nobody would suspect. The count of
/// such turns is kept so the summary can say the total is short.
/// </para>
/// <para>
/// A value type with no console dependency: the whole decision is a function of the turns it was
/// given, which is what makes it assertable without a model, a worker or a terminal.
/// </para>
/// </remarks>
internal readonly record struct SessionUsage(
    int Turns,
    int UnmeasuredTurns,
    int PromptTokens,
    int CompletionTokens,
    int CachedPromptTokens,
    int TimedPromptTokens,
    double PromptMilliseconds,
    int TimedCompletionTokens,
    double CompletionMilliseconds)
{
    public int? DraftTokens { get; init; }

    public int? AcceptedDraftTokens { get; init; }

    /// <summary>A conversation that has not had a turn yet.</summary>
    public static SessionUsage Empty => default;

    /// <summary>Whether anything at all is worth printing.</summary>
    public bool HasAnything => Turns > 0;

    /// <summary>Every token the conversation was billed for.</summary>
    public int TotalTokens => PromptTokens + CompletionTokens;

    /// <summary>Prefill throughput over the whole conversation, or null when nothing was timed.</summary>
    public double? PromptTokensPerSecond => Rate(TimedPromptTokens, PromptMilliseconds);

    /// <summary>Generation throughput over the whole conversation, or null when nothing was timed.</summary>
    public double? CompletionTokensPerSecond => Rate(TimedCompletionTokens, CompletionMilliseconds);

    /// <summary>
    /// Adds one turn's reported cost.
    /// </summary>
    /// <param name="usage">What the turn reported, or null when it ended without reporting.</param>
    /// <returns>The conversation including that turn.</returns>
    public SessionUsage Add(InferenceUsage? usage)
    {
        if (usage is not { } counted)
        {
            return this with { Turns = Turns + 1, UnmeasuredTurns = UnmeasuredTurns + 1 };
        }

        return this with
        {
            Turns = Turns + 1,
            PromptTokens = PromptTokens + counted.PromptTokens,
            CompletionTokens = CompletionTokens + counted.CompletionTokens,
            CachedPromptTokens = CachedPromptTokens + counted.CachedPromptTokens,
            DraftTokens = counted.DraftAcceptanceRate is not null ? (DraftTokens ?? 0) + counted.DraftTokens : DraftTokens,
            AcceptedDraftTokens = counted.DraftAcceptanceRate is not null ? (AcceptedDraftTokens ?? 0) + counted.AcceptedDraftTokens : AcceptedDraftTokens,

            // A token counts towards a rate only when the turn that produced it was also timed.
            // Billing totals and timing totals are therefore accumulated separately: a backend that
            // reports counts and no durations still adds to what the conversation cost, and adding
            // its tokens to a numerator whose denominator excludes them would inflate every rate.
            TimedPromptTokens = TimedPromptTokens + (counted.PromptMilliseconds is not null
                ? counted.PromptTokensProcessed ?? 0
                : 0),
            PromptMilliseconds = PromptMilliseconds + (counted.PromptMilliseconds ?? 0),
            TimedCompletionTokens = TimedCompletionTokens + (counted.CompletionMilliseconds is not null
                ? counted.CompletionTokens
                : 0),
            CompletionMilliseconds = CompletionMilliseconds + (counted.CompletionMilliseconds ?? 0),
        };
    }

    private static double? Rate(int tokens, double milliseconds) =>
        tokens > 0 && milliseconds > 0 ? tokens * 1000d / milliseconds : null;
}
