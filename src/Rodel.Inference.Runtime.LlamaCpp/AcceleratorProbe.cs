// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Detects which accelerator families a machine could use, by looking for their runtime libraries.
/// </summary>
/// <remarks>
/// <para>
/// This answers only "which backend payload should be downloaded". The authoritative device list,
/// with names and free memory, comes from <see cref="LlamaServerDeviceList"/> once a payload exists
/// — a chicken-and-egg that this resolves in the cheapest possible way.
/// </para>
/// <para>
/// Presence is tested by <em>existence</em>, never by loading. Loading a vendor runtime into the
/// control-plane process would put native driver code in the one process that must not fault, which
/// ADR 0001 D2 forbids. A file that exists but cannot initialise costs one failed payload download
/// and a fall back to CPU, which is the behaviour the resolver is already built for.
/// </para>
/// </remarks>
public static class AcceleratorProbe
{
    /// <summary>
    /// Detects accelerator families present on this machine.
    /// </summary>
    /// <returns>The families found, which may be empty on a CPU-only host.</returns>
    public static IReadOnlyCollection<AcceleratorKind> Detect() => Detect(File.Exists);

    /// <summary>
    /// Detects accelerator families using a supplied file probe.
    /// </summary>
    /// <param name="exists">Decides whether a path is present.</param>
    /// <returns>The families found.</returns>
    /// <remarks>
    /// The probe is injectable so detection can be tested for hardware nobody running the tests
    /// owns, which is the same reason <see cref="LlamaCppPayloadResolver"/> takes a described
    /// machine rather than reading one.
    /// </remarks>
    public static IReadOnlyCollection<AcceleratorKind> Detect(Func<string, bool> exists)
    {
        ArgumentNullException.ThrowIfNull(exists);

        if (OperatingSystem.IsMacOS())
        {
            return [AcceleratorKind.Metal];
        }

        var found = new List<AcceleratorKind>();
        var windows = OperatingSystem.IsWindows();

        if (AnyExists(exists, windows ? WindowsCuda : LinuxCuda))
        {
            found.Add(AcceleratorKind.Cuda);
        }

        if (AnyExists(exists, windows ? WindowsHip : LinuxHip))
        {
            found.Add(AcceleratorKind.Hip);
        }

        if (AnyExists(exists, windows ? WindowsSycl : LinuxSycl))
        {
            found.Add(AcceleratorKind.Sycl);
        }

        if (AnyExists(exists, windows ? WindowsVulkan : LinuxVulkan))
        {
            found.Add(AcceleratorKind.Vulkan);
        }

        return found;
    }

    /// <summary>The process architecture payloads are selected for.</summary>
    public static Architecture ProcessArchitecture => RuntimeInformation.ProcessArchitecture;

    private static bool AnyExists(Func<string, bool> exists, string[] candidates)
    {
        foreach (var candidate in candidates)
        {
            if (exists(candidate))
            {
                return true;
            }
        }

        return false;
    }

    private static string SystemDirectory =>
        Environment.GetFolderPath(Environment.SpecialFolder.System);

    private static string[] WindowsCuda =>
    [
        Path.Combine(SystemDirectory, "nvcuda.dll"),
        Path.Combine(SystemDirectory, "nvml.dll"),
    ];

    private static string[] WindowsHip =>
    [
        Path.Combine(SystemDirectory, "amdhip64.dll"),
        Path.Combine(SystemDirectory, "amdhip64_6.dll"),
    ];

    private static string[] WindowsSycl =>
    [
        Path.Combine(SystemDirectory, "ze_loader.dll"),
    ];

    private static string[] WindowsVulkan =>
    [
        Path.Combine(SystemDirectory, "vulkan-1.dll"),
    ];

    private static string[] LinuxCuda =>
    [
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
    ];

    private static string[] LinuxHip =>
    [
        "/opt/rocm/lib/libamdhip64.so",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
    ];

    private static string[] LinuxSycl =>
    [
        "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
    ];

    private static string[] LinuxVulkan =>
    [
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
    ];
}
