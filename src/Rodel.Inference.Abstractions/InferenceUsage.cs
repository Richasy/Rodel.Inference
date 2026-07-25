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

/// <summary>Token accounting for one request.</summary>
/// <param name="PromptTokens">Tokens consumed by the prompt, including any cached prefix.</param>
/// <param name="CompletionTokens">Tokens produced, including reasoning tokens.</param>
/// <param name="CachedPromptTokens">
/// Prompt tokens served from a reused KV prefix. Reported separately because it is the main
/// observable signal that prefix caching is working.
/// </param>
public readonly record struct InferenceUsage(
    int PromptTokens,
    int CompletionTokens,
    int CachedPromptTokens = 0)
{
    /// <summary>Total tokens billed for the request.</summary>
    public int TotalTokens => PromptTokens + CompletionTokens;
}
