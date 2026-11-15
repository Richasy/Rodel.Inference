// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>The device memory NVML reported for one GPU.</summary>
/// <param name="TotalBytes">Total device memory.</param>
/// <param name="FreeBytes">Device memory currently free, net of every consumer.</param>
internal readonly record struct NvmlDeviceMemory(ulong TotalBytes, ulong FreeBytes);

/// <summary>
/// Reads a CUDA device's memory through NVML.
/// </summary>
/// <remarks>
/// <para>
/// <b>Native, so it runs only in a worker child — never in the control plane.</b> NVML is
/// <c>nvml.dll</c>, shipped with the NVIDIA driver in <c>System32</c>, and loading it into the
/// process that supervises everything is the same red line every native dependency crosses. The
/// worker reads it and reports the number back over the stdio protocol.
/// </para>
/// <para>
/// <b>Failure returns null, and null means "no budget", not "zero".</b> NVML can be absent (no
/// driver, or a driver that placed it elsewhere) or refuse a call, and inventing a number in that
/// case is exactly what this project refuses to do. The scheduler's honest no-plan path is designed
/// for the case where a device budget is unknown, so returning null lets it launch without a
/// fabricated figure rather than blocking on one.
/// </para>
/// <para>
/// <b>NVML index 0 is treated as the canonical <c>CUDA0</c>.</b> On the single-accelerator machine
/// this slice targets they are the same device. NVML enumerates by PCI bus order while CUDA's
/// default ordering is by compute capability, so on a multi-GPU host the two can differ; that
/// mapping is a PR B concern, and this reader documents the assumption rather than hiding it. Setting
/// <c>CUDA_DEVICE_ORDER=PCI_BUS_ID</c> makes the two orderings agree.
/// </para>
/// </remarks>
internal static partial class NvmlMemory
{
    /// <summary>The canonical device identifier this reader reports against.</summary>
    public const string CanonicalDeviceId = "CUDA0";

    private const int NvmlSuccess = 0;

    /// <summary>
    /// Reads the memory of NVML device <paramref name="index"/>.
    /// </summary>
    /// <param name="index">The NVML device index; 0 is the canonical <c>CUDA0</c>.</param>
    /// <returns>The device memory, or null when NVML could not answer.</returns>
    public static NvmlDeviceMemory? TryRead(uint index = 0)
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        var initialized = false;
        try
        {
            if (nvmlInit_v2() != NvmlSuccess)
            {
                return null;
            }

            initialized = true;

            if (nvmlDeviceGetHandleByIndex_v2(index, out var device) != NvmlSuccess)
            {
                return null;
            }

            var memory = default(NvmlMemoryInfo);
            return nvmlDeviceGetMemoryInfo(device, ref memory) == NvmlSuccess
                ? new NvmlDeviceMemory(memory.Total, memory.Free)
                : null;
        }
        catch (DllNotFoundException)
        {
            // nvml.dll is not on this machine's search path. That is a "no budget" answer, not a
            // failure to surface: a machine with no NVIDIA driver has no CUDA device to report.
            return null;
        }
        catch (EntryPointNotFoundException)
        {
            return null;
        }
        finally
        {
            if (initialized)
            {
                try
                {
                    _ = nvmlShutdown();
                }
                catch (Exception failure) when (failure is DllNotFoundException or EntryPointNotFoundException)
                {
                }
            }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlMemoryInfo
    {
        public ulong Total;
        public ulong Free;
        public ulong Used;
    }

    [LibraryImport("nvml.dll")]
    private static partial int nvmlInit_v2();

    [LibraryImport("nvml.dll")]
    private static partial int nvmlShutdown();

    [LibraryImport("nvml.dll")]
    private static partial int nvmlDeviceGetHandleByIndex_v2(uint index, out nint device);

    [LibraryImport("nvml.dll")]
    private static partial int nvmlDeviceGetMemoryInfo(nint device, ref NvmlMemoryInfo memory);
}
