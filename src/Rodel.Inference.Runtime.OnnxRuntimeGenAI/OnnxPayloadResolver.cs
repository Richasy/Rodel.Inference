// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Identifies which ONNX Runtime release payload matches a machine.
/// </summary>
/// <remarks>
/// <para>
/// Upstream publishes one prebuilt archive per architecture and accelerator flavour on every
/// release, so consuming those archives keeps this repository free of a C++ toolchain. Verified
/// against <c>microsoft/onnxruntime</c> v1.28.0, whose Windows assets are
/// <c>onnxruntime-win-x64-1.28.0.zip</c>, <c>onnxruntime-win-arm64-1.28.0.zip</c>,
/// <c>onnxruntime-win-arm64x-1.28.0.zip</c> and two CUDA variants — each carrying a populated
/// <c>digest</c>, which is what ADR 0012 verifies against.
/// </para>
/// <para>
/// <b>The vendor execution providers are not in these archives.</b> Measured by opening
/// <c>onnxruntime-win-arm64-1.28.0.zip</c>: it holds <c>onnxruntime.dll</c> and headers, and
/// nothing named <c>Qnn</c> at all. A machine's neural processor is therefore reachable only when
/// its provider has been delivered separately, which is precisely the gap this backend has to
/// report rather than paper over.
/// </para>
/// </remarks>
/// <param name="Arch">Upstream architecture token, for example <c>x64</c>.</param>
/// <param name="Flavour">
/// Upstream accelerator token, for example <c>gpu_cuda13</c>. Empty for the plain build, which is
/// the one every supported machine can run.
/// </param>
public readonly record struct OnnxPayloadId(string Arch, string Flavour)
{
    /// <summary>The plain build, which every supported machine can run.</summary>
    /// <param name="arch">Upstream architecture token.</param>
    /// <returns>The plain payload identifier.</returns>
    public static OnnxPayloadId Plain(string arch) => new(arch, string.Empty);

    /// <summary>
    /// Reads back an identifier rendered by <see cref="ToString"/>.
    /// </summary>
    /// <param name="value">The rendered identifier, such as <c>win-arm64</c>.</param>
    /// <returns>The identifier.</returns>
    /// <remarks>
    /// Needed because a worker child is told which payload it was given as text. Without it the
    /// obvious reconstruction — treating the whole string as the architecture — produces
    /// <c>win-win-x64</c>, which is wrong in exactly the place a person reads it and nowhere the
    /// code would notice.
    /// </remarks>
    public static OnnxPayloadId Parse(string value)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value);

        const string Prefix = "win-";
        var rest = value.StartsWith(Prefix, StringComparison.OrdinalIgnoreCase)
            ? value[Prefix.Length..]
            : value;

        var separator = rest.IndexOf('-', StringComparison.Ordinal);
        return separator < 0
            ? Plain(rest)
            : new OnnxPayloadId(rest[..separator], rest[(separator + 1)..]);
    }

    /// <summary>Whether this payload targets an accelerator beyond the CPU.</summary>
    public bool IsAccelerated => Flavour.Length > 0;

    /// <summary>
    /// Builds the release asset file name for a given upstream version.
    /// </summary>
    /// <param name="version">Upstream version, for example <c>1.28.0</c>.</param>
    /// <returns>The release asset file name.</returns>
    /// <remarks>
    /// Upstream puts the flavour <em>before</em> the version and the architecture before both, so
    /// the plain build is <c>onnxruntime-win-arm64-1.28.0.zip</c> while the accelerated one is
    /// <c>onnxruntime-win-x64-gpu_cuda13-1.28.0.zip</c>. Composing it in one place is what keeps a
    /// request for an asset that does not exist from being spread across the codebase.
    /// </remarks>
    public string ToAssetName(string version)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(version);

        var flavour = Flavour.Length == 0 ? string.Empty : Flavour + "-";
        return $"onnxruntime-win-{Arch}-{flavour}{version}.zip";
    }

    /// <inheritdoc />
    public override string ToString() => Flavour.Length == 0 ? $"win-{Arch}" : $"win-{Arch}-{Flavour}";
}

/// <summary>
/// Selects which ONNX Runtime release payload matches a machine.
/// </summary>
/// <remarks>
/// A pure function of a described machine, so payload selection can be tested for hardware nobody
/// running the tests owns — the same reason the llama.cpp resolver takes a described machine rather
/// than reading one.
/// </remarks>
public static class OnnxPayloadResolver
{
    /// <summary>
    /// Chooses payloads for a machine, best first.
    /// </summary>
    /// <param name="architecture">The process architecture the payload will be loaded into.</param>
    /// <returns>
    /// Candidate payloads in preference order, always ending with the plain build.
    /// </returns>
    /// <remarks>
    /// <para>
    /// The <em>process</em> architecture, not the machine's. An x64 process on an ARM64 Copilot+ PC
    /// runs under emulation and cannot load an arm64 native library, so a resolver that read the
    /// machine would hand it a payload it is structurally unable to use — and the failure would
    /// surface as a DLL load error naming nothing relevant.
    /// </para>
    /// <para>
    /// No accelerated candidate is offered yet. The CUDA archives exist upstream, but this backend's
    /// reason to exist is the neural processor, and a CUDA machine is already served better by the
    /// llama.cpp backend this project already has.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<OnnxPayloadId> Resolve(Architecture architecture) =>
        [OnnxPayloadId.Plain(ResolveArchitecture(architecture))];

    /// <summary>The process architecture payloads are selected for.</summary>
    public static Architecture ProcessArchitecture => RuntimeInformation.ProcessArchitecture;

    private static string ResolveArchitecture(Architecture architecture) => architecture switch
    {
        Architecture.Arm64 => "arm64",
        Architecture.X64 => "x64",
        _ => throw new PlatformNotSupportedException(
            $"No ONNX Runtime release payload is published for {architecture}."),
    };
}
