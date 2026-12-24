// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>A worker's speculative decoding algorithm.</summary>
public enum SpeculativeMode
{
    /// <summary>Draft from repeated n-grams in the sequence, without another model.</summary>
    NgramSimple,
    /// <summary>A separate ordinary model generates drafts.</summary>
    DraftSimple,
    /// <summary>An EAGLE-3 head trained for the target.</summary>
    DraftEagle3,
    /// <summary>A DFlash block diffusion head trained for the target.</summary>
    DraftDflash,
    /// <summary>A DSpark draft head trained for the target.</summary>
    DraftDspark,
    /// <summary>Built-in MTP heads, or an explicitly selected MTP sidecar.</summary>
    DraftMtp,
    /// <summary>A DFlash2 block diffusion head with local convolution and candidate selection.</summary>
    DraftDflash2,
    /// <summary>A LiliCorr speculative draft head trained for the target.</summary>
    DraftLilicorr,
}

/// <summary>Load-time speculative decoding settings. Null on the load options disables speculation.</summary>
public sealed record SpeculationOptions
{
    /// <summary>The algorithm to initialize.</summary>
    public SpeculativeMode Mode { get; init; } = SpeculativeMode.NgramSimple;

    /// <summary>The llama.cpp algorithm token used by profiles and worker arguments.</summary>
    public string Algorithm => Mode switch
    {
        SpeculativeMode.NgramSimple => "ngram-simple",
        SpeculativeMode.DraftSimple => "draft-simple",
        SpeculativeMode.DraftEagle3 => "draft-eagle3",
        SpeculativeMode.DraftDflash => "draft-dflash",
        SpeculativeMode.DraftDflash2 => "draft-dflash2",
        SpeculativeMode.DraftDspark => "draft-dspark",
        SpeculativeMode.DraftLilicorr => "draft-lilicorr",
        SpeculativeMode.DraftMtp => "draft-mtp",
        _ => throw new ArgumentOutOfRangeException(nameof(Mode)),
    };

    private int? _maximum;

    /// <summary>Maximum candidate tokens per draft; ngram-simple uses size-m and defaults to 48, other modes default to 3.</summary>
    public int MaxDraftTokens { get => _maximum ?? (Mode == SpeculativeMode.NgramSimple ? 48 : 3); init => _maximum = value; }

    /// <summary>A stored model reference, resolved to immutable content before scheduling.</summary>
    public ModelId? DraftModel { get; init; }

    /// <summary>Draft layers on the GPU. Null leaves placement to llama.cpp.</summary>
    public int? DraftGpuLayers { get; init; }

    /// <summary>Draft confidence threshold. Zero also supports DSpark heads without confidence output.</summary>
    public float DraftMinProbability { get; init; }

    /// <summary>Refuses invalid settings before a worker is acquired or started.</summary>
    public void Validate()
    {
        if (!Enum.IsDefined(Mode))
        {
            throw new ArgumentOutOfRangeException(nameof(Mode));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxDraftTokens);
        if (DraftGpuLayers is < 0 || !float.IsFinite(DraftMinProbability) || DraftMinProbability is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(DraftGpuLayers), "Draft GPU layers must be nonnegative and draft probability must be finite and between zero and one.");
        }

        if (Mode == SpeculativeMode.NgramSimple)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(MaxDraftTokens, 1024);
            if (DraftModel is not null || DraftGpuLayers is not null || DraftMinProbability != 0)
            {
                throw new ArgumentException("Ngram drafting does not accept a draft model, draft GPU layers, or draft confidence settings.");
            }
        }
        else if (Mode != SpeculativeMode.DraftMtp && DraftModel is null)
        {
            throw new ArgumentException("This speculative algorithm requires a draft model.");
        }

        if (Mode == SpeculativeMode.DraftMtp && DraftModel is null && DraftGpuLayers is not null)
            throw new ArgumentException("Built-in MTP shares target weights; draft GPU layers require a separate sidecar.");
    }
}
