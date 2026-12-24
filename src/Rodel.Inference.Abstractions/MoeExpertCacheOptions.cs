// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>CPU expert placement and the GPU cache budget for those experts.</summary>
public sealed record MoeExpertCacheOptions
{
    /// <summary>GPU cache capacity in MiB, or null when <see cref="AutoFit"/> selects it. The actual allocation can be smaller.</summary>
    public int? CacheMiB { get; init; }

    /// <summary>Let llama.cpp pick unset MoE cache arguments (<c>--moe-cache-fit</c>) from free memory and CPUs.</summary>
    public bool AutoFit { get; init; }

    /// <summary>Host experts in the first N layers, or null when using <see cref="AllCpuExpertLayers"/> or automatic placement.</summary>
    public int? CpuExpertLayers { get; init; }

    /// <summary>Explicitly place all MoE expert layers on the CPU (<c>--cpu-moe</c>), including under <see cref="AutoFit"/>.</summary>
    public bool AllCpuExpertLayers { get; init; }

    /// <summary>Fraction of cache misses computed on CPU, from zero to one, or null to leave unset under <see cref="AutoFit"/>.</summary>
    public float? CpuShare { get; init; }

    /// <summary>Validates a requested cache before any worker is acquired.</summary>
    public void Validate()
    {
        if (!AutoFit && CacheMiB is null)
        {
            throw new ArgumentOutOfRangeException(nameof(CacheMiB), "CacheMiB must be positive unless AutoFit is enabled.");
        }

        if (CacheMiB is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(CacheMiB), "CacheMiB must be positive when stated.");
        }

        if (AllCpuExpertLayers && CpuExpertLayers is not null)
        {
            throw new ArgumentException("Cannot combine AllCpuExpertLayers with a specific CpuExpertLayers count.", nameof(CpuExpertLayers));
        }

        if (CpuExpertLayers is <= 0 || CpuShare is { } share && (!float.IsFinite(share) || share is < 0 or > 1))
        {
            throw new ArgumentOutOfRangeException(nameof(CpuShare), "CPU expert layers must be positive when stated; CPU share must be finite and between zero and one.");
        }
    }
}
