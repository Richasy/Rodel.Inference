// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    /// The marker a worker prints before attempting a registration, so a fatal one can be named.
    /// </summary>
    /// <remarks>
    /// Written to standard error and flushed <em>before</em> the attempt, because the failure this
    /// exists for does not return: registering one of the providers this machine was delivered
    /// terminates the process with <c>STATUS_STACK_BUFFER_OVERRUN</c>, which .NET cannot catch.
    /// The last marker on the stream is therefore the only evidence of which one it was.
    /// </remarks>
    public const string RegistrationMarker = "rin-probe-registering:";

    /// <summary>
    /// Describes this machine without loading anything.
    /// </summary>
    /// <param name="timeProvider">Clock, so a capture's timestamp is testable.</param>
    /// <returns>The half of a capture that needs no runtime.</returns>
    /// <remarks>
    /// Safe in the control plane, and the reason this is a separate entry point: the neural
    /// processor registrations and the delivered package list are registry and file reads, while
    /// <see cref="RunInWorker"/> loads a native inference library and may only ever run in a child.
    /// A single method with a flag would put that distinction in an argument, where it is one
    /// mistaken call away from taking the daemon down.
    /// </remarks>
    public static OnnxProbe DescribeMachine(TimeProvider? timeProvider = null)
    {
        var delivered = WindowsMlCatalog.Read(RuntimeInformation.ProcessArchitecture);

        return Compose(
            timeProvider ?? TimeProvider.System,
            ReadMachine(),
            NpuDetection.FromRegistrations(NpuRegistry.ReadRegistrations()),
            OnnxProbeStatus.NoRuntime,
            payload: null,
            runtime: null,
            registrations: [],
            providers: [],
            devices: [],
            problems: [.. delivered.Problems]);
    }

    /// <summary>
    /// Probes this machine, loading the runtime.
    /// </summary>
    /// <param name="payload">The installed payload to load, or null when none could be installed.</param>
    /// <param name="skip">Registration names a previous attempt proved fatal.</param>
    /// <param name="timeProvider">Clock, so a capture's timestamp is testable.</param>
    /// <returns>Everything the machine could say about itself.</returns>
    /// <remarks><b>Loads ONNX Runtime, so it may only be called in a worker child process.</b></remarks>
    public static OnnxProbe RunInWorker(
        OnnxPayload? payload,
        IReadOnlyCollection<string>? skip = null,
        TimeProvider? timeProvider = null)
    {
        var time = timeProvider ?? TimeProvider.System;
        var problems = new List<string>();

        // Read first, because it needs nothing loaded and it is the half that distinguishes "no
        // neural processor" from "a neural processor no provider can reach".
        var processors = NpuDetection.FromRegistrations(NpuRegistry.ReadRegistrations());

        var delivered = WindowsMlCatalog.Read(RuntimeInformation.ProcessArchitecture);
        problems.AddRange(delivered.Problems);

        var providers = Array.Empty<string>() as IReadOnlyList<string>;
        var devices = Array.Empty<OnnxEpDevice>() as IReadOnlyList<OnnxEpDevice>;
        var registrations = Array.Empty<OnnxProbeProviderPackage>() as IReadOnlyList<OnnxProbeProviderPackage>;
        OnnxProbeRuntime? runtime = null;

        // Windows ML's runtime first when it is present. The vendor providers are built against it,
        // and mixing them with an upstream release is not merely unsupported but measurably worse:
        // on an AMD Ryzen AI 9 HX 370 the upstream 1.28.0 release loaded one of three providers and
        // then terminated the process with STATUS_STACK_BUFFER_OVERRUN on the way out, while the
        // Windows ML runtime loaded all three and exited cleanly.
        var source = delivered.Runtime is { } shared
            ? (shared.Directory, Source: OnnxRuntimeSource.WindowsMl, Package: (string?)shared.Package)
            : payload is null
                ? default((string Directory, OnnxRuntimeSource Source, string? Package)?)
                : (payload.NativeDirectory, OnnxRuntimeSource.Payload, null);

        var status = OnnxProbeStatus.NoRuntime;

        if (source is null)
        {
            problems.Add(
                "No ONNX Runtime is available, so nothing could be asked which execution providers "
                + "this machine offers. The neural processors listed above come from the driver "
                + "registrations and say only that the hardware is present.");
        }
        else
        {
            var (directory, kind, package) = source.Value;

            try
            {
                OnnxNativeLoader.AddSearchDirectory(directory);
                registrations = RegisterDelivered(delivered.Providers, skip ?? []);
                providers = OnnxDeviceEnumerator.ListAvailableProviders();
                devices = OnnxDeviceEnumerator.ListDevices();
                runtime = new OnnxProbeRuntime(
                    kind,
                    OnnxDeviceEnumerator.GetVersion(),
                    directory,
                    package,
                    OnnxDeviceEnumerator.MeasureIrCeiling());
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
                    $"The ONNX Runtime at '{directory}' could not be loaded: "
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

        return Compose(
            time,
            machine,
            processors,
            status,
            payload,
            runtime,
            registrations,
            providers,
            devices,
            problems);
    }

    private static OnnxProbe Compose(
        TimeProvider time,
        OnnxProbeMachine machine,
        IReadOnlyList<NpuDevice> processors,
        OnnxProbeStatus status,
        OnnxPayload? payload,
        OnnxProbeRuntime? runtime,
        IReadOnlyList<OnnxProbeProviderPackage> registrations,
        IReadOnlyList<string> providers,
        IReadOnlyList<OnnxEpDevice> devices,
        IReadOnlyList<string> problems) =>
        new()
        {
            CapturedAt = time.GetUtcNow(),
            Machine = machine,
            Status = status,
            NeuralProcessors = processors,
            Payload = Describe(payload),
            Runtime = runtime,
            ExecutionProviderPackages = registrations,
            AvailableProviders = providers,
            Devices = devices,
            Problems = problems,
        };

    /// <summary>
    /// Registers every execution provider Windows delivered, and records what happened to each.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every declaration is registered and every outcome recorded, rather than a subset being
    /// chosen by a rule of ours. Two packages publishing the same provider is not a conflict to
    /// resolve — measured on an AMD Ryzen AI 9 HX 370, three packages made five declarations of
    /// which three named <c>VitisAIExecutionProvider</c>, and the runtime offered that provider
    /// exactly once while reporting the redundant registration as an ordinary error. A rule for
    /// picking between them would be a rule invented to disambiguate something the runtime already
    /// decides.
    /// </para>
    /// <para>
    /// <b>Not every failure arrives as an exception.</b> Measured on the same machine, registering
    /// <c>onnxruntime_vitisai_ep.dll</c> terminates the process with
    /// <c>STATUS_STACK_BUFFER_OVERRUN</c> — which .NET cannot catch, so the <c>catch</c> below is
    /// not what protects the capture. The marker printed before each attempt is: it survives on the
    /// error stream, names the provider that did not return, and lets the parent run the probe again
    /// without it. That is the whole argument for process isolation, demonstrated by a
    /// Microsoft-signed provider Windows Update installed.
    /// </para>
    /// </remarks>
    private static List<OnnxProbeProviderPackage> RegisterDelivered(
        IReadOnlyList<WindowsMlProvider> providers,
        IReadOnlyCollection<string> skip)
    {
        var registered = new List<OnnxProbeProviderPackage>(providers.Count);

        foreach (var provider in providers)
        {
            string? problem = null;

            if (skip.Contains(provider.RegistrationName))
            {
                registered.Add(new OnnxProbeProviderPackage(
                    provider.ProviderName,
                    provider.Package,
                    provider.PackageVersion,
                    provider.LibraryPath,
                    "Registering this provider terminated the probe process, so it was excluded. "
                    + "The provider cannot be used on this machine."));
                continue;
            }

            Console.Error.WriteLine($"{RegistrationMarker} {provider.RegistrationName}");
            Console.Error.Flush();

            try
            {
                // The library's own folder holds its private dependencies, and nothing else puts
                // that folder on the search path.
                OnnxNativeLoader.AddSearchDirectory(provider.LibraryDirectory);
                OnnxDeviceEnumerator.RegisterProvider(provider.RegistrationName, provider.LibraryPath);
            }
            catch (Microsoft.ML.OnnxRuntime.OnnxRuntimeException failure)
            {
                // The runtime's own refusal, and the one that carries a usable reason. Measured on
                // an AMD Ryzen AI 9 HX 370: one delivered package's library answers "Access is
                // denied", which is a fact about that package rather than about this machine's
                // hardware. Leaving it out of the filter cost a wrong diagnosis here — the provider
                // was reported as having terminated the process, which is what an uncaught
                // exception looks like from the outside.
                problem = $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}";
            }
            catch (Exception failure) when (failure is DllNotFoundException
                or EntryPointNotFoundException
                or BadImageFormatException
                or DirectoryNotFoundException
                or InvalidOperationException)
            {
                problem = $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}";
            }

            registered.Add(new OnnxProbeProviderPackage(
                provider.ProviderName,
                provider.Package,
                provider.PackageVersion,
                provider.LibraryPath,
                problem));
        }

        return registered;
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
