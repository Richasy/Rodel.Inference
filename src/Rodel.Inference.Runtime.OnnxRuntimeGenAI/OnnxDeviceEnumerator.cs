// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.ML.OnnxRuntime;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Asks the loaded ONNX Runtime what it can run models on.
/// </summary>
/// <remarks>
/// <para>
/// <b>This type loads the native runtime, so it may only ever run in a worker child process.</b>
/// Every member here reaches ONNX Runtime, and ADR 0001 D2 forbids that in the process that
/// supervises everything else.
/// </para>
/// <para>
/// The numbers come from the same code that will later run the model, which is what makes them
/// worth having: a vendor library queried separately can report a device that the runtime then
/// declines to use. This is the ONNX equivalent of reading <c>llama-server --list-devices</c>
/// rather than calling NVML.
/// </para>
/// </remarks>
public static class OnnxDeviceEnumerator
{
    /// <summary>
    /// Enumerates the execution-provider-and-device pairings the runtime offers.
    /// </summary>
    /// <returns>The pairings, or an empty list when the runtime enumerated none.</returns>
    /// <remarks>
    /// A pairing rather than a device, because that is the unit the runtime works in: the same
    /// provider is offered separately for the neural processor and the graphics processor on one
    /// system-on-chip, and choosing between them is exactly what must not be left to a default.
    /// </remarks>
    public static IReadOnlyList<OnnxEpDevice> ListDevices()
    {
        var devices = new List<OnnxEpDevice>();

        foreach (var device in OrtEnv.Instance().GetEpDevices())
        {
            var hardware = device.HardwareDevice;
            var metadata = ReadPairs(hardware.Metadata);

            devices.Add(new OnnxEpDevice(
                device.EpName,
                device.EpVendor,
                MapType(hardware.Type),
                hardware.Vendor,
                (int)hardware.VendorId,
                (int)hardware.DeviceId,
                metadata.TryGetValue("Description", out var description) ? description.Trim() : null,
                metadata,
                ReadPairs(device.EpMetadata)));
        }

        return devices;
    }

    /// <summary>
    /// Registers an execution provider library so the runtime can offer it.
    /// </summary>
    /// <param name="registrationName">A handle unique within this process.</param>
    /// <param name="libraryPath">The absolute path to the provider library.</param>
    /// <remarks>
    /// <para>
    /// The registration name is only a handle; the provider's real name comes back from
    /// <see cref="ListDevices"/>. Two packages can publish the same provider, so the handle is built
    /// from the package identity rather than from the provider name, which would collide.
    /// </para>
    /// <para>
    /// <b>The library's own directory must be on the search path first.</b> Measured on an AMD Ryzen
    /// AI 9 HX 370: registering the NVIDIA provider without it fails naming
    /// <c>tensorrt_rtx_1_3.dll</c> — a file sitting beside it in the same package folder — because
    /// the loader has no reason to look there.
    /// </para>
    /// </remarks>
    public static void RegisterProvider(string registrationName, string libraryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(registrationName);
        ArgumentException.ThrowIfNullOrWhiteSpace(libraryPath);

        OrtEnv.Instance().RegisterExecutionProviderLibrary(registrationName, libraryPath);
    }

    /// <summary>The version the loaded runtime reports about itself.</summary>
    /// <returns>The version string, such as <c>1.23.5</c>.</returns>
    /// <remarks>
    /// Read from the runtime rather than taken from the directory it was found in, because which
    /// ONNX Runtime answered is exactly the fact that decides whether a vendor provider will load —
    /// and a path can be right while the library in it is not the one that was expected.
    /// </remarks>
    public static string GetVersion() => OrtEnv.Instance().GetVersionString();

    /// <summary>
    /// Measures the highest ONNX IR version this runtime will accept.
    /// </summary>
    /// <returns>The ceiling, or null when it could not be established.</returns>
    /// <remarks>
    /// By offering the runtime a minimal model at each version, because no API reports it and a
    /// version-to-ceiling table would go stale silently. Costs a few milliseconds; the sessions are
    /// created and disposed without running anything.
    /// </remarks>
    public static int? MeasureIrCeiling() => OnnxIrCeiling.Measure(TryLoad);

    private static bool TryLoad(byte[] model)
    {
        try
        {
            using var session = new InferenceSession(model);
            return true;
        }
        catch (OnnxRuntimeException)
        {
            return false;
        }
    }

    /// <summary>
    /// Lists the execution providers the loaded runtime was built with.
    /// </summary>
    /// <returns>Provider names, verbatim.</returns>
    /// <remarks>
    /// The authority on what may be requested. Asking for a provider absent from this list is the
    /// request that silently runs on the CPU instead — onnxruntime
    /// <see href="https://github.com/microsoft/onnxruntime/issues/23372">#23372</see>, where missing
    /// libraries produced a log line and inference carried on at CPU speed with nothing returned to
    /// say so.
    /// </remarks>
    public static IReadOnlyList<string> ListAvailableProviders() =>
        [.. OrtEnv.Instance().GetAvailableProviders()];

    private static OnnxDeviceType MapType(OrtHardwareDeviceType type) => type switch
    {
        OrtHardwareDeviceType.NPU => OnnxDeviceType.Npu,
        OrtHardwareDeviceType.GPU => OnnxDeviceType.Gpu,
        _ => OnnxDeviceType.Cpu,
    };

    private static Dictionary<string, string> ReadPairs(OrtKeyValuePairs pairs)
    {
        var read = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (key, value) in pairs.Entries)
        {
            read[key] = value;
        }

        return read;
    }
}
