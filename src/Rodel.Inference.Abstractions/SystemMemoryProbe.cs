// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Single host memory reader shared by every backend runtime.
/// </summary>
/// <remarks>
/// Uses the CLR's own memory view so it stays portable, allocation-free, and reflects container or
/// job-object memory ceilings that actually constrain worker allocations.
/// </remarks>
internal static class SystemMemoryProbe
{
    internal static (ulong Total, ulong Free) Read()
    {
        var info = GC.GetGCMemoryInfo();
        if (info.TotalAvailableMemoryBytes <= 0)
        {
            return (0, 0);
        }

        var total = (ulong)info.TotalAvailableMemoryBytes;
        var load = info.MemoryLoadBytes > 0 ? (ulong)info.MemoryLoadBytes : 0;
        return (total, total > load ? total - load : 0);
    }
}
