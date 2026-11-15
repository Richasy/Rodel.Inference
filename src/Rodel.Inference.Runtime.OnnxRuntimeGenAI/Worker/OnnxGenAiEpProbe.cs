// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.ML.OnnxRuntime;
using System.Globalization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Behaviourally verifies whether an execution provider loads on this machine.
/// </summary>
/// <remarks>
/// <para>
/// <b>Loads the provider, never a driver-version table.</b> The CUDA 13 versus CUDA 12 decision is
/// made by trying to bring the provider up: creating an ONNX Runtime session with the CUDA execution
/// provider forces <c>onnxruntime_providers_cuda.dll</c> and its dependencies to load, and on the
/// machine the proof measured that is exactly where the CUDA 13 build fails — its provider imports
/// <c>cublas64_13.dll</c>, which the installed CUDA 12 toolkit does not supply. No graph runs; the
/// session is created and disposed, which is enough to exercise the load.
/// </para>
/// <para>
/// <b>Worker-only.</b> This loads native ONNX Runtime, so it runs in the probe child and never in
/// the control plane.
/// </para>
/// </remarks>
internal static class OnnxGenAiEpProbe
{
    /// <summary>The IR version the minimal probe model declares. Any runtime this loads accepts it.</summary>
    private const int ProbeIrVersion = 9;

    /// <summary>
    /// Tries to bring up an execution provider.
    /// </summary>
    /// <param name="provider">The provider key, for example <c>cuda</c>.</param>
    /// <param name="deviceId">The device id to attach it to.</param>
    /// <returns>Null when the provider loaded, or the reason it did not.</returns>
    public static string? TryLoadProvider(string provider, int deviceId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(provider);

        try
        {
            using var options = new SessionOptions();
            AppendProvider(options, provider, deviceId);

            using var session = new InferenceSession(MinimalOnnxModel.Build(ProbeIrVersion), options);
            return null;
        }
        catch (OnnxRuntimeException failure)
        {
            return failure.Message.ReplaceLineEndings(" ");
        }
        catch (Exception failure) when (failure is DllNotFoundException
            or BadImageFormatException
            or EntryPointNotFoundException
            or ArgumentException)
        {
            return $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}";
        }
    }

    private static void AppendProvider(SessionOptions options, string provider, int deviceId)
    {
        if (string.Equals(provider, "cuda", StringComparison.OrdinalIgnoreCase))
        {
            options.AppendExecutionProvider_CUDA(deviceId);
            return;
        }

        // Any other provider is named to ORT directly. An unknown provider throws, which the caller
        // reports as the provider failing to load - the honest outcome.
        options.AppendExecutionProvider(provider, new Dictionary<string, string>
        {
            ["device_id"] = deviceId.ToString(CultureInfo.InvariantCulture),
        });
    }

    /// <summary>
    /// Verifies that the generation library's own native binary loads and is callable.
    /// </summary>
    /// <returns>Null when it loaded, or the reason it did not.</returns>
    /// <remarks>
    /// <para>
    /// A payload is a composite: the ONNX Runtime and the ONNX Runtime GenAI library that drives it.
    /// Bringing up an ONNX Runtime session proves only the first half; a tuple whose
    /// <c>onnxruntime-genai.dll</c> is missing or built against a different ONNX Runtime would still
    /// fail the moment a worker constructs a <c>Model</c>. A safe read-only call into the generation
    /// library — <see cref="Microsoft.ML.OnnxRuntimeGenAI.Utils.GetCurrentGpuDeviceId"/>, which needs
    /// no model — forces its native binary to load and answer, so an incompatible one is rejected in
    /// the short-lived probe rather than several seconds into a real load.
    /// </para>
    /// </remarks>
    public static string? TryLoadGenAi()
    {
        try
        {
            _ = Microsoft.ML.OnnxRuntimeGenAI.Utils.GetCurrentGpuDeviceId();
            return null;
        }
        catch (Microsoft.ML.OnnxRuntimeGenAI.OnnxRuntimeGenAIException failure)
        {
            return failure.Message.ReplaceLineEndings(" ");
        }
        catch (Exception failure) when (failure is DllNotFoundException
            or BadImageFormatException
            or EntryPointNotFoundException)
        {
            return $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}";
        }
    }
}
