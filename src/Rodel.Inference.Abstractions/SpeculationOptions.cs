namespace Rodel.Inference;

/// <summary>A worker's speculative decoding algorithm.</summary>
public enum SpeculativeMode
{
    /// <summary>Draft from repeated n-grams in the sequence, without another model.</summary>
    NgramSimple,
}

/// <summary>Load-time speculative decoding settings. Null on the load options disables speculation.</summary>
public sealed record SpeculationOptions
{
    /// <summary>The algorithm to initialize.</summary>
    public SpeculativeMode Mode { get; init; } = SpeculativeMode.NgramSimple;

    /// <summary>Maximum candidate tokens per draft. For ngram-simple this is its size-m parameter.</summary>
    public int MaxDraftTokens { get; init; } = 48;

    /// <summary>Refuses invalid settings before a worker is acquired or started.</summary>
    public void Validate()
    {
        if (!Enum.IsDefined(Mode))
        {
            throw new ArgumentOutOfRangeException(nameof(Mode));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxDraftTokens);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(MaxDraftTokens, 1024);
    }
}
