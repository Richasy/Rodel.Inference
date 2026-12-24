// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Which family of payload tuples a model's declared execution provider permits.</summary>
public enum OnnxProviderFamily
{
    /// <summary>No provider, or the CPU provider: the CPU tuple only.</summary>
    Cpu,

    /// <summary>The CUDA provider: the CUDA tuples only, never a CPU fall-through.</summary>
    Cuda,

    /// <summary>A vendor NPU provider this slice does not yet serve.</summary>
    Unsupported,
}

/// <summary>
/// Turns a model's declared execution provider into the set of payload tuples it may run on.
/// </summary>
/// <remarks>
/// <para>
/// A vendor-compiled ONNX Runtime GenAI model names its provider in <c>genai_config.json</c>, and
/// that provider is a <em>requirement</em>, not a hint: an AMD NPU model's <c>genai_config.json</c>
/// names <c>VitisAI</c> and carries state compiled for the Ryzen AI runtime, and a CUDA model names
/// <c>cuda</c>. So the family a model belongs to decides which tuples may serve it, and the two
/// rules that matter are that a <c>cuda</c> model never falls through to the CPU tuple — that is the
/// silently-slower failure ADR 0022 and Foundry Local #792 both record — and that an NPU model is
/// refused before any payload is fetched rather than being run on a provider it was not compiled
/// for.
/// </para>
/// <para>
/// NPU inference is not merely unimplemented here; it is <b>explicitly refused</b> until it has been
/// validated on the real hardware. Detection of a neural processor stays (ADR 0022 D1–D13), but a
/// model that requires one is turned away with a precise reason, never quietly downgraded to CUDA or
/// CPU.
/// </para>
/// </remarks>
public static class OnnxGenAiProviderPolicy
{
    /// <summary>Classifies a model's declared execution provider.</summary>
    /// <param name="provider">The provider named in <c>genai_config.json</c>, or null when none is.</param>
    /// <returns>The family it belongs to.</returns>
    public static OnnxProviderFamily Classify(string? provider)
    {
        if (string.IsNullOrWhiteSpace(provider))
        {
            return OnnxProviderFamily.Cpu;
        }

        return provider.Trim().ToLowerInvariant() switch
        {
            "cpu" => OnnxProviderFamily.Cpu,
            "cuda" => OnnxProviderFamily.Cuda,
            _ => OnnxProviderFamily.Unsupported,
        };
    }

    /// <summary>
    /// Selects the payload tuples a model may run on, or the reason it cannot run here at all.
    /// </summary>
    /// <param name="provider">The provider named in <c>genai_config.json</c>, or null.</param>
    /// <param name="architecture">The process architecture the payload loads into.</param>
    /// <returns>
    /// The permitted candidates, best first; or an empty list and a refusal reason for a provider
    /// this slice does not serve.
    /// </returns>
    public static (IReadOnlyList<OnnxGenAiPayloadTuple> Candidates, string? Refusal) SelectCandidates(
        string? provider,
        Architecture architecture) =>
        Filter(provider, OnnxGenAiPayloadResolver.Resolve(architecture));

    /// <summary>
    /// Filters a candidate list to the tuples a model's provider permits, or refuses it.
    /// </summary>
    /// <param name="provider">The provider named in <c>genai_config.json</c>, or null.</param>
    /// <param name="all">The full candidate list, best first.</param>
    /// <returns>
    /// The permitted candidates in the same order; or an empty list and a refusal reason for a
    /// provider this slice does not serve.
    /// </returns>
    public static (IReadOnlyList<OnnxGenAiPayloadTuple> Candidates, string? Refusal) Filter(
        string? provider,
        IReadOnlyList<OnnxGenAiPayloadTuple> all)
    {
        ArgumentNullException.ThrowIfNull(all);

        var family = Classify(provider);
        if (family is OnnxProviderFamily.Unsupported)
        {
            return ([], DescribeUnsupported(provider!));
        }

        var candidates = family switch
        {
            // A CUDA model uses the CUDA tuples only and never the CPU one: falling through to the
            // CPU build would run a GPU model in system memory with nothing said (ADR 0022, ollama
            // #14258). A CPU model uses the CPU tuple only.
            OnnxProviderFamily.Cuda => all.Where(t => t.IsAccelerated).ToList(),
            _ => [.. all.Where(t => !t.IsAccelerated)],
        };

        return (candidates, null);
    }

    /// <summary>The precise refusal for a vendor NPU provider this slice does not serve.</summary>
    /// <param name="provider">The provider named in the model config.</param>
    /// <returns>A one-sentence reason naming the hardware that still needs validation.</returns>
    public static string DescribeUnsupported(string provider)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(provider);

        var hardware = provider.Trim().ToLowerInvariant() switch
        {
            "dml" or "directml" => "a DirectML GPU/NPU",
            "qnn" => "a Qualcomm Hexagon NPU",
            "vitisai" or "ryzenai" => "an AMD Ryzen AI NPU",
            "openvino" => "an Intel NPU via OpenVINO",
            _ => "this accelerator",
        };

        return $"This model requires the '{provider}' execution provider, which the ONNX Runtime GenAI "
            + $"backend does not support yet: it needs validation on real hardware ({hardware}). "
            + "Only CUDA text generation and the CPU are served in this slice, and an NPU model is "
            + "never silently run on CUDA or the CPU instead.";
    }
}
