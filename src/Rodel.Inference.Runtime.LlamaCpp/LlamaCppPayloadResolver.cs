using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>An accelerator family a llama.cpp release payload targets.</summary>
public enum AcceleratorKind
{
    /// <summary>No accelerator; the CPU payload.</summary>
    Cpu,

    /// <summary>NVIDIA, via CUDA.</summary>
    Cuda,

    /// <summary>AMD, via HIP.</summary>
    Hip,

    /// <summary>Any vendor, via Vulkan.</summary>
    Vulkan,

    /// <summary>Intel, via SYCL.</summary>
    Sycl,

    /// <summary>Apple, via Metal.</summary>
    Metal,
}

/// <summary>
/// Selects which upstream llama.cpp release payload matches a machine.
/// </summary>
/// <remarks>
/// <para>
/// Upstream publishes one prebuilt archive per accelerator family and architecture on every build,
/// so consuming those archives keeps this repository free of a C++ toolchain while staying within
/// days of upstream. The build number is data, not a vendored source tree — see ADR 0001 D3.
/// </para>
/// <para>
/// Selection is a pure function of a described machine so it can be tested for hardware nobody
/// running the tests owns.
/// </para>
/// </remarks>
public static class LlamaCppPayloadResolver
{
    /// <summary>
    /// Chooses payloads for a machine, best first.
    /// </summary>
    /// <param name="accelerators">Accelerator families detected on the machine.</param>
    /// <param name="cudaVersion">CUDA runtime version, when CUDA is present.</param>
    /// <param name="platform">Target platform.</param>
    /// <param name="architecture">Target process architecture.</param>
    /// <returns>
    /// Candidate payloads in preference order. The list always ends with the CPU payload, which is
    /// the one variant every supported machine can run — a driver too old for the accelerator build
    /// must degrade to slow inference, not to no inference.
    /// </returns>
    public static IReadOnlyList<LlamaCppPayloadId> Resolve(
        IReadOnlyCollection<AcceleratorKind> accelerators,
        Version? cudaVersion = null,
        OSPlatform? platform = null,
        Architecture architecture = Architecture.X64)
    {
        ArgumentNullException.ThrowIfNull(accelerators);

        var os = ResolveOs(platform ?? CurrentPlatform());
        var arch = ResolveArchitecture(architecture);
        var candidates = new List<LlamaCppPayloadId>();

        // macOS ships a single universal build with Metal compiled in, so there is nothing to pick.
        if (os == "macos")
        {
            candidates.Add(new LlamaCppPayloadId(os, string.Empty, arch));
            return candidates;
        }

        // Upstream publishes no Linux CUDA archive, so an NVIDIA machine there falls through to
        // Vulkan or CPU rather than requesting an asset that does not exist.
        if (accelerators.Contains(AcceleratorKind.Cuda) && os == "win")
        {
            candidates.Add(new LlamaCppPayloadId(os, ResolveCudaBackend(cudaVersion), arch));
        }

        if (accelerators.Contains(AcceleratorKind.Hip))
        {
            // The AMD build is named after the vendor stack on Windows and after ROCm on Linux.
            candidates.Add(new LlamaCppPayloadId(os, os == "win" ? "hip-radeon" : "rocm-7.2", arch));
        }

        if (accelerators.Contains(AcceleratorKind.Sycl))
        {
            // Linux splits SYCL by float width; fp16 is the faster default on supported hardware.
            candidates.Add(new LlamaCppPayloadId(os, os == "win" ? "sycl" : "sycl-fp16", arch));
        }

        // Vulkan is listed after the vendor backends but before CPU: it is slower than a native
        // vendor path yet works across vendors and on drivers the vendor build rejects.
        if (accelerators.Contains(AcceleratorKind.Vulkan))
        {
            candidates.Add(new LlamaCppPayloadId(os, "vulkan", arch));
        }

        candidates.Add(LlamaCppPayloadId.Cpu(os, arch));
        return candidates;
    }

    /// <summary>
    /// Chooses the CUDA backend token for a runtime version.
    /// </summary>
    /// <remarks>
    /// Upstream publishes two CUDA archives at a time. The newer one is much smaller because it
    /// drops support for older architectures, so preferring it when the driver allows saves the
    /// user roughly 100 MB — at b10107, 137.7 MB against 235.6 MB.
    /// </remarks>
    private static string ResolveCudaBackend(Version? cudaVersion) =>
        cudaVersion is null || cudaVersion.Major >= 13 ? "cuda-13.3" : "cuda-12.4";

    private static string ResolveOs(OSPlatform platform)
    {
        if (platform == OSPlatform.Windows)
        {
            return "win";
        }

        return platform == OSPlatform.OSX ? "macos" : "ubuntu";
    }

    private static string ResolveArchitecture(Architecture architecture) => architecture switch
    {
        Architecture.Arm64 => "arm64",
        Architecture.X64 => "x64",
        _ => throw new PlatformNotSupportedException(
            $"No llama.cpp release payload is published for {architecture}."),
    };

    private static OSPlatform CurrentPlatform()
    {
        if (OperatingSystem.IsWindows())
        {
            return OSPlatform.Windows;
        }

        return OperatingSystem.IsMacOS() ? OSPlatform.OSX : OSPlatform.Linux;
    }
}
