// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Which accelerator flavour of the version-locked ONNX Runtime GenAI payload tuple a machine runs.
/// </summary>
/// <remarks>
/// The two CUDA flavours differ only in which CUDA toolkit the ONNX Runtime archive was built
/// against, and <b>which one a machine can run is decided by loading it, never by reading a driver
/// version</b>. Measured on an RTX 4090 whose display driver reports a UMD of 13.3 while the
/// installed toolkit is 12.9: the CUDA 13 archive's provider imports <c>cublas64_13.dll</c>, which
/// is absent, so it fails to load — while the CUDA 12 archive runs. A driver-version table would
/// have chosen the broken one. So the runtime offers both, best first, and lets the behavioural load
/// probe find the one that works.
/// </remarks>
public enum OnnxGenAiVariant
{
    /// <summary>The ONNX Runtime CUDA 13 build with the GenAI CUDA library.</summary>
    Cuda13,

    /// <summary>The ONNX Runtime CUDA 12 build with the GenAI CUDA library.</summary>
    Cuda12,

    /// <summary>The plain CPU build, which every supported machine can run.</summary>
    Cpu,
}

/// <summary>
/// One version-locked pairing of an ONNX Runtime archive and an ONNX Runtime GenAI archive.
/// </summary>
/// <remarks>
/// <para>
/// <b>Two archives, one payload, one version each — never resolved independently.</b> The generation
/// library and the ONNX Runtime it calls are released in lockstep and are only tested against each
/// other, so a tuple pins <see cref="OnnxRuntimeVersion"/> and <see cref="GenAiVersion"/> together.
/// Reading "the latest" of each separately would eventually pair versions upstream never shipped
/// together, which is precisely the mismatch this project's whole payload discipline exists to
/// avoid.
/// </para>
/// <para>
/// Verified against the real release listings for this slice: <c>microsoft/onnxruntime</c> v1.28.0
/// publishes <c>onnxruntime-win-x64-1.28.0.zip</c>, <c>onnxruntime-win-x64-gpu_cuda12-1.28.0.zip</c>
/// and <c>onnxruntime-win-x64-gpu_cuda13-1.28.0.zip</c>, and
/// <c>microsoft/onnxruntime-genai</c> v0.15.0 publishes <c>onnxruntime-genai-0.15.0-win-x64.zip</c>
/// and <c>onnxruntime-genai-0.15.0-win-x64-cuda.zip</c> — every one carrying a populated
/// <c>digest</c>, which is what ADR 0012 verifies against.
/// </para>
/// </remarks>
/// <param name="Variant">The accelerator flavour.</param>
public readonly record struct OnnxGenAiPayloadTuple(OnnxGenAiVariant Variant)
{
    /// <summary>The ONNX Runtime version every tuple in this slice is locked to.</summary>
    public const string OnnxRuntimeVersion = "1.28.0";

    /// <summary>The ONNX Runtime GenAI version every tuple in this slice is locked to.</summary>
    public const string GenAiVersion = "0.15.0";

    /// <summary>The upstream repository the ONNX Runtime archive comes from.</summary>
    public const string OnnxRuntimeRepository = "microsoft/onnxruntime";

    /// <summary>The upstream repository the ONNX Runtime GenAI archive comes from.</summary>
    public const string GenAiRepository = "microsoft/onnxruntime-genai";

    /// <summary>The architecture this slice targets. Only x64 is offered for the CUDA-first slice.</summary>
    public const string Architecture = "x64";

    /// <summary>Whether this tuple targets an accelerator beyond the CPU.</summary>
    public bool IsAccelerated => Variant is not OnnxGenAiVariant.Cpu;

    /// <summary>
    /// The CUDA toolkit major version this tuple's ONNX Runtime was built against, or null for the
    /// CPU tuple.
    /// </summary>
    /// <remarks>
    /// This is what decides which CUDA runtime libraries the provider imports — a CUDA 12 build needs
    /// <c>cublas64_12.dll</c>, a CUDA 13 build needs <c>cublas64_13.dll</c> — so a dependency resolver
    /// reads the major here rather than a driver-version table (see
    /// <see cref="CudaDependencyResolver"/>).
    /// </remarks>
    public int? CudaMajor => Variant switch
    {
        OnnxGenAiVariant.Cuda13 => 13,
        OnnxGenAiVariant.Cuda12 => 12,
        _ => null,
    };

    /// <summary>A stable identifier for the tuple, for install directory names and diagnostics.</summary>
    public string Id => Variant switch
    {
        OnnxGenAiVariant.Cuda13 => "win-x64-cuda13",
        OnnxGenAiVariant.Cuda12 => "win-x64-cuda12",
        OnnxGenAiVariant.Cpu => "win-x64-cpu",
        _ => throw new InvalidOperationException($"Unknown variant {Variant}."),
    };

    /// <summary>The provider the worker appends to the model config, or null for the CPU default.</summary>
    /// <remarks>
    /// <c>cuda</c> for both CUDA flavours, because the GenAI provider key is the same regardless of
    /// which CUDA toolkit the runtime was built against. Null for CPU, where the model's own
    /// <c>genai_config.json</c> already selects the CPU path and nothing needs appending.
    /// </remarks>
    public string? ProviderKey => IsAccelerated ? "cuda" : null;

    /// <summary>The ONNX Runtime release asset this tuple installs.</summary>
    public string OnnxRuntimeAsset => Variant switch
    {
        OnnxGenAiVariant.Cuda13 => $"onnxruntime-win-{Architecture}-gpu_cuda13-{OnnxRuntimeVersion}.zip",
        OnnxGenAiVariant.Cuda12 => $"onnxruntime-win-{Architecture}-gpu_cuda12-{OnnxRuntimeVersion}.zip",
        OnnxGenAiVariant.Cpu => $"onnxruntime-win-{Architecture}-{OnnxRuntimeVersion}.zip",
        _ => throw new InvalidOperationException($"Unknown variant {Variant}."),
    };

    /// <summary>The ONNX Runtime GenAI release asset this tuple installs.</summary>
    /// <remarks>
    /// Both CUDA flavours install the same GenAI CUDA archive: it carries
    /// <c>onnxruntime-genai-cuda.dll</c> and binds to whichever <c>onnxruntime.dll</c> is on the
    /// loader path, so the CUDA toolkit difference lives entirely in the ONNX Runtime archive.
    /// </remarks>
    public string GenAiAsset => IsAccelerated
        ? $"onnxruntime-genai-{GenAiVersion}-win-{Architecture}-cuda.zip"
        : $"onnxruntime-genai-{GenAiVersion}-win-{Architecture}.zip";

    /// <inheritdoc />
    public override string ToString() => Id;
}

/// <summary>
/// Chooses which ONNX Runtime GenAI payload tuples a machine should try, best first.
/// </summary>
/// <remarks>
/// A pure function of the process architecture, so the candidate list can be asserted on a machine
/// with no CUDA at all — the same division every other payload resolver in this project applies.
/// The actual choice among the candidates is made by the behavioural load probe, not here.
/// </remarks>
public static class OnnxGenAiPayloadResolver
{
    /// <summary>
    /// Resolves the candidate tuples for a machine, best first.
    /// </summary>
    /// <param name="architecture">The process architecture the payload will be loaded into.</param>
    /// <returns>Candidates in preference order, always ending with the plain CPU build.</returns>
    /// <remarks>
    /// CUDA 13 first, then CUDA 12, then CPU. The two CUDA flavours are both offered because a
    /// machine's usable one is not knowable without loading it (see
    /// <see cref="OnnxGenAiVariant"/>), and the CPU build is last because it always works and is the
    /// terminal fallback. Only x64 is offered in this CUDA-first slice; an arm64 GenAI path belongs
    /// with the neural-processor work, which stays dormant here.
    /// </remarks>
    public static IReadOnlyList<OnnxGenAiPayloadTuple> Resolve(Architecture architecture) =>
        architecture is Architecture.X64
            ?
            [
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13),
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
                new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu),
            ]
            : throw new PlatformNotSupportedException(
                $"The ONNX Runtime GenAI backend's CUDA-first slice targets x64 only; {architecture} "
                + "is not offered yet.");

    /// <summary>The process architecture tuples are selected for.</summary>
    public static Architecture ProcessArchitecture => RuntimeInformation.ProcessArchitecture;
}
