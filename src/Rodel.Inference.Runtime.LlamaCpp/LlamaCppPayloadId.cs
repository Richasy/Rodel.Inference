// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Identifies which upstream llama.cpp release payload matches a machine.
/// </summary>
/// <remarks>
/// <para>
/// Upstream publishes one prebuilt archive per accelerator family and architecture on every build.
/// Resolving the right variant here, and downloading it on demand, is what keeps this repository
/// free of a C++ toolchain while staying current with upstream: the pinned build number is data,
/// not a vendored source tree. See ADR 0001 D3.
/// </para>
/// <para>
/// Asset naming is <em>not</em> uniform across platforms, which is why composition lives in one
/// place. Verified against release b10107:
/// </para>
/// <list type="bullet">
///   <item><description>Windows names the CPU build explicitly: <c>bin-win-cpu-x64.zip</c>.</description></item>
///   <item><description>Linux omits that token entirely: <c>bin-ubuntu-x64.tar.gz</c>.</description></item>
///   <item><description>macOS omits the backend altogether: <c>bin-macos-arm64.tar.gz</c>.</description></item>
///   <item><description>Archive format differs: <c>.zip</c> on Windows, <c>.tar.gz</c> elsewhere.</description></item>
/// </list>
/// </remarks>
/// <param name="Os">Upstream OS token: <c>win</c>, <c>ubuntu</c> or <c>macos</c>.</param>
/// <param name="Backend">
/// Upstream backend token, for example <c>cuda-13.3</c> or <c>vulkan</c>. Empty where the platform
/// publishes no backend segment.
/// </param>
/// <param name="Arch">Upstream architecture token, for example <c>x64</c>.</param>
public readonly record struct LlamaCppPayloadId(string Os, string Backend, string Arch)
{
    /// <summary>
    /// The CPU-only fallback, which every supported machine can run.
    /// </summary>
    /// <param name="os">Upstream OS token.</param>
    /// <param name="arch">Upstream architecture token.</param>
    /// <returns>The CPU payload identifier.</returns>
    /// <remarks>
    /// Only Windows labels this build; on Linux the plain archive is the CPU build, so the token is
    /// empty there. Emitting <c>ubuntu-cpu-x64</c> would request an asset that does not exist.
    /// </remarks>
    public static LlamaCppPayloadId Cpu(string os, string arch) =>
        new(os, os == "win" ? "cpu" : string.Empty, arch);

    /// <summary>Whether this payload uses a GPU backend.</summary>
    public bool IsAccelerated => Backend is not ("" or "cpu");

    /// <summary>
    /// Builds the release asset file name for a given upstream build number.
    /// </summary>
    /// <param name="build">Upstream build tag, for example <c>b10107</c>.</param>
    /// <returns>The release asset file name.</returns>
    public string ToAssetName(string build)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(build);

        var extension = Os == "win" ? "zip" : "tar.gz";
        var backend = string.IsNullOrEmpty(Backend) ? string.Empty : Backend + "-";

        return $"llama-{build}-bin-{Os}-{backend}{Arch}.{extension}";
    }

    /// <summary>
    /// Reads a release asset name back into the build and payload it names.
    /// </summary>
    /// <param name="assetName">The asset file name as the release publishes it.</param>
    /// <param name="build">The build tag the name carries.</param>
    /// <param name="id">The payload the name describes.</param>
    /// <returns>Whether the name is a llama.cpp payload archive.</returns>
    /// <remarks>
    /// <para>
    /// The inverse of <see cref="ToAssetName"/>, and the only way to learn which variants a release
    /// actually offers. A compiled-in list would go stale: at b10182 the OpenVINO asset is
    /// <c>openvino-2026.2.1</c>, a token that moves with the vendor's own versioning.
    /// </para>
    /// <para>
    /// The backend segment is whatever lies between the OS and the architecture, because it is the
    /// part that contains hyphens — <c>cuda-13.3</c>, <c>hip-radeon</c>, <c>opencl-adreno</c>. The
    /// architecture is taken from the end for the same reason.
    /// </para>
    /// <para>
    /// Assets that are not payloads are rejected by the prefix. A release also publishes
    /// <c>cudart-llama-bin-win-cuda-13.3-x64.zip</c>, which redistributes the CUDA runtime rather
    /// than a server, and reading it as a payload would offer a download that cannot run a model.
    /// </para>
    /// </remarks>
    public static bool TryParseAssetName(
        string assetName,
        out string build,
        out LlamaCppPayloadId id)
    {
        build = string.Empty;
        id = default;

        if (string.IsNullOrWhiteSpace(assetName) || !assetName.StartsWith("llama-", StringComparison.Ordinal))
        {
            return false;
        }

        var name = assetName;
        foreach (var extension in new[] { ".tar.gz", ".zip" })
        {
            if (name.EndsWith(extension, StringComparison.OrdinalIgnoreCase))
            {
                name = name[..^extension.Length];
                break;
            }
        }

        // llama-<build>-bin-<os>[-<backend…>]-<arch>
        var parts = name.Split('-');
        if (parts.Length < 5 || parts[0] != "llama" || parts[2] != "bin")
        {
            return false;
        }

        build = parts[1];
        var os = parts[3];
        var arch = parts[^1];
        var backend = string.Join('-', parts[4..^1]);

        id = new LlamaCppPayloadId(os, backend, arch);
        return true;
    }

    /// <inheritdoc />
    public override string ToString() =>
        string.IsNullOrEmpty(Backend) ? $"{Os}-{Arch}" : $"{Os}-{Backend}-{Arch}";
}
