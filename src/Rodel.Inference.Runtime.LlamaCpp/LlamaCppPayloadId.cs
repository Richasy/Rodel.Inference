namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Identifies which upstream llama.cpp release payload matches a machine.
/// </summary>
/// <remarks>
/// <para>
/// Upstream publishes one prebuilt archive per accelerator family and architecture, named
/// <c>llama-{build}-bin-{os}-{backend}-{arch}.zip</c>. Resolving the right variant here, and
/// downloading it on demand, is what keeps this repository free of a C++ toolchain while staying
/// current with upstream: the pinned build number is data, not a vendored source tree.
/// </para>
/// <para>
/// This type only names the variant. Acquisition and verification live in the payload resolver.
/// </para>
/// </remarks>
/// <param name="Os">Upstream OS token, for example <c>win</c>.</param>
/// <param name="Backend">Upstream backend token, for example <c>cuda-13.3</c> or <c>vulkan</c>.</param>
/// <param name="Arch">Upstream architecture token, for example <c>x64</c>.</param>
public readonly record struct LlamaCppPayloadId(string Os, string Backend, string Arch)
{
    /// <summary>The CPU-only fallback, which every supported machine can run.</summary>
    /// <param name="os">Upstream OS token.</param>
    /// <param name="arch">Upstream architecture token.</param>
    /// <returns>The CPU payload identifier.</returns>
    public static LlamaCppPayloadId Cpu(string os, string arch) => new(os, "cpu", arch);

    /// <summary>
    /// Builds the asset file name for a given upstream build number.
    /// </summary>
    /// <param name="build">Upstream build tag, for example <c>b10107</c>.</param>
    /// <returns>The release asset file name.</returns>
    public string ToAssetName(string build)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(build);
        return $"llama-{build}-bin-{Os}-{Backend}-{Arch}.zip";
    }

    /// <inheritdoc />
    public override string ToString() => $"{Os}-{Backend}-{Arch}";
}
