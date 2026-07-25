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

    /// <inheritdoc />
    public override string ToString() =>
        string.IsNullOrEmpty(Backend) ? $"{Os}-{Arch}" : $"{Os}-{Backend}-{Arch}";
}
