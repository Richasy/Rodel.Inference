using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Asks a machine everything at once, and hands back the answer as a document.
/// </summary>
/// <remarks>
/// <para>
/// <b>Runs in a worker child process, never in the control plane.</b> Composing the capture means
/// loading ONNX Runtime, which ADR 0001 D2 forbids in the process that supervises everything.
/// </para>
/// <para>
/// <b>One pass, deliberately.</b> Somebody holding the only neural processor within reach should
/// visit it once. A probe that answers a third of the question and has to be re-run with another
/// flag is the worst possible shape for the one artifact that makes hardware-dependent decisions
/// testable somewhere else.
/// </para>
/// <para>
/// Nothing here throws for a machine that cannot answer. A failure to load the runtime is recorded
/// as a problem inside the capture, because a capture that silently omits the half that failed
/// makes that failure untestable — and "the runtime would not load" is itself a finding worth
/// carrying back.
/// </para>
/// </remarks>
public static class OnnxProbeRunner
{
    /// <summary>
    /// Probes this machine.
    /// </summary>
    /// <param name="payload">The installed payload to load, or null when none could be installed.</param>
    /// <param name="timeProvider">Clock, so a capture's timestamp is testable.</param>
    /// <returns>Everything the machine could say about itself.</returns>
    public static OnnxProbe Run(OnnxPayload? payload, TimeProvider? timeProvider = null)
    {
        var time = timeProvider ?? TimeProvider.System;
        var problems = new List<string>();

        // Read first, because it needs nothing loaded and it is the half that distinguishes "no
        // neural processor" from "a neural processor no provider can reach".
        var processors = NpuDetection.FromRegistrations(NpuRegistry.ReadRegistrations());

        var providers = Array.Empty<string>() as IReadOnlyList<string>;
        var devices = Array.Empty<OnnxEpDevice>() as IReadOnlyList<OnnxEpDevice>;

        if (payload is null)
        {
            problems.Add(
                "No ONNX Runtime payload is installed, so nothing could be asked which execution "
                + "providers this machine offers. The neural processors listed above come from the "
                + "driver registrations and say only that the hardware is present.");
        }
        else
        {
            try
            {
                OnnxNativeLoader.AddSearchDirectory(payload.NativeDirectory);
                providers = OnnxDeviceEnumerator.ListAvailableProviders();
                devices = OnnxDeviceEnumerator.ListDevices();
            }
            catch (Exception failure) when (failure is DllNotFoundException
                or EntryPointNotFoundException
                or BadImageFormatException
                or TypeInitializationException
                or DirectoryNotFoundException
                or InvalidOperationException)
            {
                // Named rather than swallowed. A BadImageFormatException here is an x64 process on
                // an ARM64 machine reaching for an arm64 library, which is a completely different
                // problem from a missing one and would otherwise read as "no providers".
                problems.Add(
                    $"The ONNX Runtime payload at '{payload.NativeDirectory}' could not be loaded: "
                    + $"{failure.GetType().Name}: {failure.Message}");
            }
        }

        return new OnnxProbe
        {
            CapturedAt = time.GetUtcNow(),
            Machine = ReadMachine(),
            NeuralProcessors = processors,
            Payload = Describe(payload),
            AvailableProviders = providers,
            Devices = devices,
            Problems = problems,
        };
    }

    private static OnnxProbeMachine ReadMachine()
    {
        var info = GC.GetGCMemoryInfo();
        var total = info.TotalAvailableMemoryBytes > 0 ? (ulong)info.TotalAvailableMemoryBytes : 0;
        var load = info.MemoryLoadBytes > 0 ? (ulong)info.MemoryLoadBytes : 0;

        return new OnnxProbeMachine(
            RuntimeInformation.OSDescription,

            // The process's architecture, not the machine's. An x64 process on an ARM64 Copilot+ PC
            // runs under emulation and cannot load the arm64 payload its neural processor needs, so
            // a capture recording only "this is an ARM machine" would not explain the failure.
            RuntimeInformation.ProcessArchitecture.ToString(),
            Environment.ProcessorCount,
            total,
            total > load ? total - load : 0);
    }

    private static OnnxProbePayload? Describe(OnnxPayload? payload)
    {
        if (payload is null)
        {
            return null;
        }

        // Read back rather than recomputed. Hashing the archive again on every probe would cost
        // tens of megabytes of reading to restate a decision already made at install time, and a
        // check nobody can see is one that can stop happening silently (Foundry Local #906).
        var record = Payloads.PayloadRecord.Read(payload.Directory);

        var assets = record is null
            ? []
            : record.Assets
                .Select(asset => new OnnxProbeAsset(asset.Asset ?? "unknown", asset.Digest, asset.SizeBytes))
                .ToArray();

        return new OnnxProbePayload(
            payload.Id.ToString(),
            payload.Version,
            payload.Directory,
            assets);
    }
}
