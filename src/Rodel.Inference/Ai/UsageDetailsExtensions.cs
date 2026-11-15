// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;

namespace Rodel.Inference;

/// <summary>
/// Carries the measurements <c>Microsoft.Extensions.AI</c> has no property for.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="UsageDetails"/> models three token counts and nothing else, so the reused-prefix count
/// and the two durations that make a throughput figure have to travel in
/// <see cref="UsageDetails.AdditionalCounts"/> — which is what that dictionary exists for.
/// </para>
/// <para>
/// <b>The writer and the reader live together on purpose.</b> They are one fact spelled twice, and
/// the only thing keeping them in agreement is that they are read side by side and pinned by a
/// round-trip test. The keys are the names the wire already uses, so a reader of this dictionary and
/// a reader of the daemon's JSON are not looking at two different vocabularies.
/// </para>
/// </remarks>
public static class UsageDetailsExtensions
{
    private const string CacheTokens = "cache_n";
    private const string PromptTokens = "prompt_n";
    private const string PromptMilliseconds = "prompt_ms";
    private const string CompletionMilliseconds = "predicted_ms";

    /// <summary>
    /// Records what does not fit the library's own counts.
    /// </summary>
    /// <param name="details">The usage being described.</param>
    /// <param name="usage">The canonical measurement.</param>
    /// <returns>The same instance, so it can be built in one expression.</returns>
    /// <remarks>
    /// Internal because only this package writes it — the reader is what a consumer needs.
    /// Nothing is written for a value the backend did not report: a hard zero would claim that
    /// nothing was cached, or that generation took no time at all, and neither is what silence
    /// means. Durations are rounded to whole milliseconds because the dictionary holds integers,
    /// which is finer than any resolution a rate is quoted at.
    /// </remarks>
    internal static UsageDetails Record(this UsageDetails details, InferenceUsage usage)
    {
        ArgumentNullException.ThrowIfNull(details);

        Add(details, CacheTokens, usage.CachedPromptTokens > 0 ? usage.CachedPromptTokens : null);
        Add(details, PromptTokens, usage.PromptTokensProcessed);
        Add(details, PromptMilliseconds, Round(usage.PromptMilliseconds));
        Add(details, CompletionMilliseconds, Round(usage.CompletionMilliseconds));
        Add(details, "draft_n", usage.DraftTokens);
        Add(details, "draft_n_accepted", usage.AcceptedDraftTokens);

        return details;
    }

    /// <summary>
    /// Reads the canonical measurement back out.
    /// </summary>
    /// <param name="details">The usage an update carried.</param>
    /// <returns>What the request cost, as far as it was reported.</returns>
    public static InferenceUsage ToInferenceUsage(this UsageDetails details)
    {
        ArgumentNullException.ThrowIfNull(details);

        return new InferenceUsage(
            (int)(details.InputTokenCount ?? 0),
            (int)(details.OutputTokenCount ?? 0),
            (int)(Read(details, CacheTokens) ?? 0),
            (int?)Read(details, PromptTokens),
            Read(details, PromptMilliseconds),
            Read(details, CompletionMilliseconds))
        {
            DraftTokens = (int?)Read(details, "draft_n"),
            AcceptedDraftTokens = (int?)Read(details, "draft_n_accepted"),
        };
    }

    private static void Add(UsageDetails details, string name, long? value)
    {
        if (value is not { } present)
        {
            return;
        }

        details.AdditionalCounts ??= [];
        details.AdditionalCounts[name] = present;
    }

    private static long? Read(UsageDetails details, string name) =>
        details.AdditionalCounts is { } counts && counts.TryGetValue(name, out var value) ? value : null;

    /// <summary>Rounds a duration, keeping a real but sub-millisecond measurement visible as 1.</summary>
    /// <remarks>
    /// Rounding a short generation to zero would be read back as "measured, and it took no time",
    /// which the rate calculation then has to reject — turning a fast turn into an unreported one.
    /// </remarks>
    private static long? Round(double? milliseconds)
    {
        if (milliseconds is not { } value)
        {
            return null;
        }

        return value switch
        {
            <= 0 => 0,
            < 1 => 1,
            _ => (long)System.Math.Round(value),
        };
    }
}
