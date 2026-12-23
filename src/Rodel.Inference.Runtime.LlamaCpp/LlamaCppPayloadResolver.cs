// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    /// <param name="platform">Target platform.</param>
    /// <param name="architecture">Target process architecture.</param>
    /// <returns>
    /// Candidate payloads in preference order. The list always ends with the CPU payload, which is
    /// the one variant every supported machine can run — a driver too old for the accelerator build
    /// must degrade to slow inference, not to no inference.
    /// </returns>
    public static IReadOnlyList<LlamaCppPayloadId> Resolve(
        IReadOnlyCollection<AcceleratorKind> accelerators,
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

        // Upstream publishes prebuilt CUDA archives on both Windows and Linux x64.
        if (accelerators.Contains(AcceleratorKind.Cuda) && os is "win" or "ubuntu")
        {
            if (os == "win")
            {
                // Both CUDA archives, newest first. The newer one is much smaller because it drops
                // older architectures, so it is tried first — but a driver below R580 cannot run it and
                // the payload then enumerates no devices at all (ADR 0016 D3a, measured on a Quadro
                // P620). Offering the older archive next means such a machine recovers to a CUDA build
                // rather than falling all the way to Vulkan or the CPU, and it costs nothing on a
                // machine where the first candidate works.
                candidates.Add(new LlamaCppPayloadId(os, "cuda-13.3", arch));
                candidates.Add(new LlamaCppPayloadId(os, "cuda-12.4", arch));
            }
            else if (arch == "x64")
            {
                candidates.Add(new LlamaCppPayloadId(os, "cuda-13.5", arch));
                candidates.Add(new LlamaCppPayloadId(os, "cuda-12.8", arch));
            }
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
    /// Resolves the single candidate a stated variant names.
    /// </summary>
    /// <param name="variant">
    /// The backend token as upstream spells it in an asset name, for example <c>cuda-12.4</c>,
    /// <c>vulkan</c> or <c>cpu</c>.
    /// </param>
    /// <param name="platform">Target platform.</param>
    /// <param name="architecture">Target process architecture.</param>
    /// <returns>A single-entry candidate list.</returns>
    /// <remarks>
    /// <para>
    /// One entry, not a list ending in CPU. A stated variant is used verbatim or the load fails
    /// saying so, for the reason ADR 0025 gives for a stated build: somebody who named one did not
    /// ask for a substitute, and silently running something else is ollama's
    /// <c>OLLAMA_LLM_LIBRARY</c>, whose unmatched value is skipped behind a debug log
    /// (<c>discover/runner.go</c>) and produces a CPU run nothing announces.
    /// </para>
    /// <para>
    /// The token is not validated against a known set here. Upstream's own tokens carry versions
    /// that move — at b10182 the OpenVINO asset is <c>openvino-2026.2.1</c> — so a compiled-in list
    /// would go stale, which is what <c>rin backend ls --available</c> exists to answer instead.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<LlamaCppPayloadId> ResolveVariant(
        string variant,
        OSPlatform? platform = null,
        Architecture architecture = Architecture.X64)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(variant);

        var os = ResolveOs(platform ?? CurrentPlatform());
        var arch = ResolveArchitecture(architecture);
        var token = variant.Trim();

        // `cpu` is spelled as a backend token on Windows and as no token at all elsewhere, so it is
        // routed through the same helper the automatic list uses rather than pasted in.
        return token.Equals("cpu", StringComparison.OrdinalIgnoreCase)
            ? [LlamaCppPayloadId.Cpu(os, arch)]
            : [new LlamaCppPayloadId(os, token, arch)];
    }

    /// <summary>
    /// Discovers versioned variants without making installed inference depend on the network.
    /// Seeds state family preference; available identifiers supply current vendor versions.
    /// </summary>
    internal static IReadOnlyList<LlamaCppPayloadId> RefreshCandidates(
        IReadOnlyList<LlamaCppPayloadId> seeds,
        IEnumerable<LlamaCppPayloadId> available,
        bool publishedOnly = false)
    {
        var result = new List<LlamaCppPayloadId>();
        var known = available.Distinct().ToArray();
        foreach (var seed in seeds)
        {
            var family = Family(seed.Backend);
            var matches = known.Where(id => id.Os == seed.Os && id.Arch == seed.Arch && Family(id.Backend) == family);
            if (!publishedOnly)
            {
                matches = matches.Append(seed);
            }

            foreach (var match in matches.OrderByDescending(id => VendorVersion(id.Backend)))
            {
                if (!result.Contains(match))
                {
                    result.Add(match);
                }
            }
        }

        return result;
    }

    private static string Family(string backend) => backend.Split('-')[0] switch
    {
        "cuda" => "cuda",
        "hip" or "rocm" => "hip",
        _ => backend,
    };

    private static Version VendorVersion(string backend)
    {
        var separator = backend.IndexOf('-', StringComparison.Ordinal);
        return separator >= 0 && Version.TryParse(backend[(separator + 1)..], out var version)
            ? version
            : new Version(0, 0);
    }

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
