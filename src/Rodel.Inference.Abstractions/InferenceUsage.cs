// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>Why generation stopped.</summary>
public enum InferenceFinishReason
{
    /// <summary>The model emitted an end-of-sequence or a configured stop sequence.</summary>
    Stop,

    /// <summary>The token budget for the request was exhausted.</summary>
    Length,

    /// <summary>Generation ended because the model requested one or more tool calls.</summary>
    ToolCalls,

    /// <summary>The caller cancelled the request.</summary>
    Cancelled,
}

/// <summary>What one request cost, in tokens and in time.</summary>
/// <param name="PromptTokens">Tokens consumed by the prompt, including any cached prefix.</param>
/// <param name="CompletionTokens">Tokens produced, including reasoning tokens.</param>
/// <param name="CachedPromptTokens">
/// Prompt tokens served from a reused KV prefix. Reported separately because it is the main
/// observable signal that prefix caching is working.
/// </param>
/// <param name="PromptTokensProcessed">
/// Prompt tokens the backend actually computed, which is the denominator a prefill rate is honest
/// about. Carried rather than derived from <paramref name="PromptTokens"/> minus
/// <paramref name="CachedPromptTokens"/>: upstream tracks all three as separate counters — the
/// total is the task's token count, the cached count is the reused prefix length, and this is a
/// counter incremented while chunks are processed — and truncation and context shifting are not
/// guaranteed to keep the subtraction true.
/// </param>
/// <param name="PromptMilliseconds">Wall time the backend spent processing the prompt.</param>
/// <param name="CompletionMilliseconds">Wall time the backend spent generating.</param>
/// <remarks>
/// <para>
/// <b>Durations, not rates.</b> A rate cannot be aggregated: the average speed of a conversation is
/// the total tokens over the total time, never the mean of the per-turn rates. Carrying the two
/// durations makes summing turns correct by construction, and the rates below are derived from
/// them, so there is one source of truth for both a single turn and a whole session.
/// </para>
/// <para>
/// Every added field is nullable because a backend that reported nothing and a backend that
/// reported zero are different statements, and only one of them is ever true.
/// </para>
/// </remarks>
public readonly record struct InferenceUsage(
    int PromptTokens,
    int CompletionTokens,
    int CachedPromptTokens = 0,
    int? PromptTokensProcessed = null,
    double? PromptMilliseconds = null,
    double? CompletionMilliseconds = null)
{
    /// <summary>Candidate draft tokens, or null when the worker did not report speculation.</summary>
    public int? DraftTokens { get; init; }

    /// <summary>Accepted candidate tokens, or null when the worker did not report them.</summary>
    public int? AcceptedDraftTokens { get; init; }

    /// <summary>Accepted fraction; unknown for absent, zero, or inconsistent counters.</summary>
    public double? DraftAcceptanceRate => DraftTokens is > 0 && AcceptedDraftTokens is >= 0
        && AcceptedDraftTokens <= DraftTokens ? (double)AcceptedDraftTokens.Value / DraftTokens.Value : null;

    /// <summary>Total tokens billed for the request.</summary>
    public int TotalTokens => PromptTokens + CompletionTokens;

    /// <summary>Prefill throughput, or null when it was not reported or cannot be divided.</summary>
    public double? PromptTokensPerSecond => Rate(PromptTokensProcessed, PromptMilliseconds);

    /// <summary>Generation throughput, or null when it was not reported or cannot be divided.</summary>
    public double? CompletionTokensPerSecond => Rate(CompletionTokens, CompletionMilliseconds);

    /// <summary>Divides safely, so no caller can ever be handed a non-finite rate.</summary>
    /// <remarks>
    /// The guard belongs here rather than at each display or serialization site. Upstream computes
    /// the same quotients without one, and a zero-length measurement there yields infinity or NaN —
    /// which <see cref="System.Text.Json"/> refuses to write, turning a cosmetic edge case into a
    /// failed response.
    /// </remarks>
    private static double? Rate(int? tokens, double? milliseconds) =>
        tokens is > 0 && milliseconds is > 0 ? tokens.Value * 1000d / milliseconds.Value : null;
}
