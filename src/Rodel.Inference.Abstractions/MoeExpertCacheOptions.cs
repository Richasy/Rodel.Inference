// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>CPU expert placement and the GPU cache budget for those experts.</summary>
public sealed record MoeExpertCacheOptions
{
    /// <summary>GPU cache capacity in MiB. The actual allocation can be smaller.</summary>
    public required int CacheMiB { get; init; }

    /// <summary>Host experts in the first N layers, or null for all expert layers.</summary>
    public int? CpuExpertLayers { get; init; }

    /// <summary>Fraction of cache misses computed on CPU, from zero to one.</summary>
    public float CpuShare { get; init; }

    /// <summary>Validates a requested cache before any worker is acquired.</summary>
    public void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(CacheMiB);
        if (CpuExpertLayers is <= 0 || !float.IsFinite(CpuShare) || CpuShare is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(CpuShare), "CPU expert layers must be positive when stated; CPU share must be finite and between zero and one.");
        }
    }
}
