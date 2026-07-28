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
        var status = OnnxProbeStatus.NoPayload;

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
                status = OnnxProbeStatus.Enumerated;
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
                status = OnnxProbeStatus.LoadFailed;
                problems.Add(
                    $"The ONNX Runtime payload at '{payload.NativeDirectory}' could not be loaded: "
                    + $"{failure.GetType().Name}: {failure.Message}");
            }
        }

        var machine = ReadMachine();

        // Recorded as a problem rather than left for the reader to notice. A borrowed Copilot+ PC
        // running an x64 build under emulation is the most likely way this backend is first tried,
        // and "no providers" would be the only other symptom.
        if (!string.Equals(machine.OsArchitecture, machine.ProcessArchitecture, StringComparison.Ordinal))
        {
            problems.Add(
                $"This is a {machine.ProcessArchitecture} process on a {machine.OsArchitecture} "
                + "machine, so it runs under emulation and can load only the "
                + $"{machine.ProcessArchitecture} runtime. A neural processor's execution provider "
                + $"is published for {machine.OsArchitecture}; install the "
                + $"{machine.OsArchitecture} build to reach it.");
        }

        return new OnnxProbe
        {
            CapturedAt = time.GetUtcNow(),
            Machine = machine,
            Status = status,
            NeuralProcessors = processors,
            Payload = Describe(payload),
            AvailableProviders = providers,
            Devices = devices,
            Problems = problems,
        };
    }

    private static OnnxProbeMachine ReadMachine() =>
        new(
            RuntimeInformation.OSDescription,
            RuntimeInformation.OSArchitecture.ToString(),
            RuntimeInformation.ProcessArchitecture.ToString(),
            Environment.ProcessorCount);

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
