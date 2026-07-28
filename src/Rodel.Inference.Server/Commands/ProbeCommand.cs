using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Server;

/// <summary>
/// Asks this machine what it can run ONNX models on, and prints the answer.
/// </summary>
/// <remarks>
/// <para>
/// <b>Two commands, because loading the runtime is not allowed everywhere.</b>
/// <see cref="RunWorker"/> is the child: it loads ONNX Runtime, enumerates what the machine
/// offers and writes the capture to standard output as JSON. <see cref="ExecuteAsync"/> is the one
/// a person runs: it installs a payload if needed, launches that child, and renders what came back.
/// Nothing that loads a native inference library ever runs in a process that has to stay up, which
/// is ADR 0001 D2 — and for ONNX specifically it is onnxruntime-genai
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1830">#1830</see>, an
/// <c>AccessViolationException</c> that takes a .NET process down outright.
/// </para>
/// <para>
/// <b>The JSON output is the point, not a convenience.</b> The machines this backend must be right
/// on are not the machine it is developed on, so the capture is the artifact that makes those
/// machines testable from anywhere: taken once, pasted back, asserted for ever after. It therefore
/// asks everything in one pass — being sent back to borrow a Copilot+ PC a second time because a
/// field was missing is the failure mode this command is shaped to avoid.
/// </para>
/// </remarks>
internal static class ProbeCommand
{
    /// <summary>The switch that turns this executable into the probing child.</summary>
    internal const string WorkerArgument = "--onnx-probe-worker";

    /// <summary>How long the probing child may take before it is stopped.</summary>
    /// <remarks>
    /// Generous, because provider initialisation is genuinely slow on some hardware — onnxruntime
    /// <a href="https://github.com/microsoft/onnxruntime/issues/18353">#18353</a> is QNN graph
    /// finalisation taking minutes — but bounded, because a provider that never returns would
    /// otherwise hang the command with nothing on screen.
    /// </remarks>
    private static readonly TimeSpan WorkerTimeout = TimeSpan.FromMinutes(2);

    /// <summary>
    /// Runs the probe as a child process and reports what it found.
    /// </summary>
    /// <param name="asJson">Print the capture verbatim rather than a summary.</param>
    /// <param name="install">Fetch a payload when none is installed.</param>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> ExecuteAsync(
        bool asJson,
        bool install,
        CancellationToken cancellationToken = default)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // In JSON mode nothing but the capture may reach standard output. The first capture is
        // taken on a machine with no payload installed, which is exactly the run that prints
        // progress - so a reporter writing to stdout would corrupt the one artifact this command
        // exists to produce, on the one occasion it matters most.
        var reporter = asJson
            ? new ConsoleReporter(Console.Error, interactive: false)
            : new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        var candidates = OnnxPayloadResolver.Resolve(OnnxPayloadResolver.ProcessArchitecture);
        var payload = context.OnnxPayloads.FindBestInstalled(candidates, version: null);
        string? installFailure = null;

        if (payload is null && install)
        {
            (payload, installFailure) = await InstallAsync(context, reporter, candidates, cancellationToken)
                .ConfigureAwait(false);
        }

        var capture = await CaptureAsync(payload, cancellationToken).ConfigureAwait(false);

        if (installFailure is not null)
        {
            // Folded into the capture rather than only printed. A capture that omits the reason a
            // payload is missing makes that failure untestable and unpasteable.
            capture = capture with { Problems = [.. capture.Problems, installFailure] };
        }

        if (asJson)
        {
            Console.WriteLine(OnnxProbeDocument.Write(capture));
            return 0;
        }

        Render(capture);
        return 0;
    }

    /// <summary>
    /// Probes this machine in-process and writes the capture to standard output.
    /// </summary>
    /// <param name="payloadDirectory">The payload directory to load, or null to skip loading.</param>
    /// <param name="version">The payload's version, for the record.</param>
    /// <param name="identifier">The payload's identifier, for the record.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// The whole reason this executable can be its own worker: the child is short-lived, it does
    /// one thing, and if the runtime faults while loading, only the child dies.
    /// </remarks>
    public static int RunWorker(string? payloadDirectory, string? version, string? identifier)
    {
        OnnxPayload? payload = null;

        if (payloadDirectory is { Length: > 0 }
            && OnnxPayloadStore.FindNativeDirectory(payloadDirectory) is { } native)
        {
            payload = new OnnxPayload(
                OnnxPayloadId.Parse(identifier ?? "unknown"),
                version ?? "unknown",
                payloadDirectory,
                native);
        }

        Console.OutputEncoding = Encoding.UTF8;
        Console.Out.Write(OnnxProbeDocument.Write(OnnxProbeRunner.Run(payload)));
        return 0;
    }

    private static async ValueTask<(OnnxPayload? Payload, string? Failure)> InstallAsync(
        CommandContext context,
        ConsoleReporter reporter,
        IReadOnlyList<OnnxPayloadId> candidates,
        CancellationToken cancellationToken)
    {
        try
        {
            var version = await context.OnnxPayloads
                .GetLatestVersionAsync(cancellationToken)
                .ConfigureAwait(false);

            reporter.Detail($"fetching ONNX Runtime {version} ({candidates[0]})");

            var payload = await context.OnnxPayloads
                .InstallAsync(candidates[0], version, progress: null, cancellationToken)
                .ConfigureAwait(false);

            return (payload, null);
        }
        catch (Exception failure) when (failure is HttpRequestException
            or InvalidOperationException
            or InvalidDataException
            or IOException)
        {
            var problem = $"An ONNX Runtime payload could not be installed: {failure.Message}";
            reporter.Detail(problem);
            return (null, problem);
        }
    }

    /// <summary>
    /// Runs this executable again as the probing child and reads its capture back.
    /// </summary>
    /// <remarks>
    /// A failure to launch or a child that produced nothing usable is reported <em>as a capture</em>
    /// carrying the problem, rather than as an exception. The half that succeeded — which neural
    /// processors are installed, read from the registry with nothing loaded — is worth keeping even
    /// when the runtime could not be reached, and it is precisely the half that distinguishes a
    /// machine with no NPU from one whose provider was never delivered.
    /// </remarks>
    private static async ValueTask<OnnxProbe> CaptureAsync(
        OnnxPayload? payload,
        CancellationToken cancellationToken)
    {
        var executable = Environment.ProcessPath;
        if (executable is null)
        {
            return OnnxProbeRunner.Run(payload: null) with
            {
                Status = OnnxProbeStatus.WorkerFailed,
                Problems = ["This process could not locate its own executable, so no child could be launched."],
            };
        }

        var startInfo = new ProcessStartInfo
        {
            FileName = executable,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            UseShellExecute = false,
            CreateNoWindow = true,
        };

        // Relaunching "this executable" is not always relaunching this file. Run framework-dependent
        // - which is how every development run and every test run happens - the process path is the
        // shared host, and starting it with our arguments makes it look for a command called
        // "--onnx-probe-worker". Published as NativeAOT it is this binary and the managed assembly
        // must not be passed. Getting this wrong fails only outside the published layout, which is
        // exactly where nobody looks.
        if (IsSharedHost(executable) && Environment.GetCommandLineArgs() is [{ Length: > 0 } assembly, ..])
        {
            startInfo.ArgumentList.Add(assembly);
        }

        startInfo.ArgumentList.Add(WorkerArgument);
        if (payload is not null)
        {
            startInfo.ArgumentList.Add(payload.Directory);
            startInfo.ArgumentList.Add(payload.Version);
            startInfo.ArgumentList.Add(payload.Id.ToString());
        }

        using var process = Process.Start(startInfo);
        if (process is null)
        {
            return Failed(payload, "The probing child process could not be started.");
        }

        // Bounded, and both streams drained at once. A wedged execution provider is a documented
        // failure - onnxruntime #18353 is QNN graph finalisation taking minutes and exhausting
        // memory - and reading one stream to the end before starting the other deadlocks the moment
        // the child fills the pipe it is not being read from.
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(WorkerTimeout);

        string output;
        string error;

        try
        {
            var readOutput = process.StandardOutput.ReadToEndAsync(deadline.Token);
            var readError = process.StandardError.ReadToEndAsync(deadline.Token);

            await Task.WhenAll(readOutput, readError).ConfigureAwait(false);
            await process.WaitForExitAsync(deadline.Token).ConfigureAwait(false);

            output = readOutput.Result;
            error = readError.Result;
        }
        catch (OperationCanceledException)
        {
            // The child holds a native runtime that may be mid-fault. Leaving it running is the
            // orphan this project already refuses elsewhere, so it is killed as a tree.
            Kill(process);

            if (cancellationToken.IsCancellationRequested)
            {
                throw;
            }

            return Failed(
                payload,
                $"The probing child did not answer within {WorkerTimeout.TotalSeconds:F0} seconds "
                + "and was stopped. A provider that hangs while it initialises is the usual cause.");
        }

        try
        {
            var capture = OnnxProbeDocument.Read(output);

            // A child that printed a capture and then died on the way out has still told the truth
            // about the machine, but not saying so would hide a native fault - which is the one
            // thing this arrangement exists to catch.
            return process.ExitCode == 0
                ? capture
                : capture with
                {
                    Problems =
                    [
                        .. capture.Problems,
                        $"The probing child exited with code {process.ExitCode} after answering"
                            + (error.Length > 0 ? $": {Bound(error)}" : "."),
                    ],
                };
        }
        catch (Exception failure) when (failure is JsonException or ArgumentException)
        {
            // A child that died taking the runtime with it is exactly the outcome process isolation
            // exists for, and it has to be reported as itself rather than as "no providers".
            var detail = error.Length > 0 ? Bound(error) : $"exit code {process.ExitCode}";
            return Failed(payload, $"The probing child produced no usable capture: {detail}");
        }
    }

    private static void Kill(Process process)
    {
        try
        {
            process.Kill(entireProcessTree: true);
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or NotSupportedException
            or System.ComponentModel.Win32Exception)
        {
        }
    }

    private static string Bound(string text)
    {
        var single = text.ReplaceLineEndings(" ").Trim();
        return single.Length <= 400 ? single : single[..400] + "…";
    }

    /// <summary>
    /// Whether a process path is the shared .NET host rather than this application's own binary.
    /// </summary>
    /// <param name="executable">The process path.</param>
    /// <returns><see langword="true"/> when it is <c>dotnet</c>.</returns>
    private static bool IsSharedHost(string executable) =>
        Path.GetFileNameWithoutExtension(executable)
            .Equals("dotnet", StringComparison.OrdinalIgnoreCase);

    private static OnnxProbe Failed(OnnxPayload? payload, string problem)
    {
        var local = OnnxProbeRunner.Run(payload: null);
        return local with
        {
            Status = OnnxProbeStatus.WorkerFailed,
            Payload = payload is null
                ? null
                : new OnnxProbePayload(payload.Id.ToString(), payload.Version, payload.Directory, []),
            Problems = [problem],
        };
    }

    private static void Render(OnnxProbe probe)
    {
        Console.WriteLine("ONNX Runtime");
        Console.WriteLine($"  Machine   {probe.Machine.OperatingSystem}");
        Console.WriteLine($"  Process   {probe.Machine.ProcessArchitecture} on {probe.Machine.OsArchitecture}, "
            + $"{probe.Machine.ProcessorCount} logical processors");

        Console.WriteLine("  Neural processors");
        if (probe.NeuralProcessors.Count == 0)
        {
            Console.WriteLine("    none installed");
        }
        else
        {
            foreach (var device in probe.NeuralProcessors)
            {
                Console.WriteLine($"    {device.Description} ({device.Vendor})");
                Console.WriteLine($"      driver {device.DriverVersion ?? "unknown"} ({device.DriverDate ?? "unknown date"}) from {device.Provider ?? "unknown"}");
            }
        }

        Console.WriteLine("  Payload");
        if (probe.Payload is null)
        {
            Console.WriteLine("    not installed; run with --install to fetch one");
        }
        else
        {
            Console.WriteLine($"    ONNX Runtime {probe.Payload.Version} ({probe.Payload.Id})");
            Console.WriteLine($"    at {probe.Payload.Directory}");
            foreach (var asset in probe.Payload.Assets)
            {
                Console.WriteLine($"    verified  {asset.Digest ?? "unknown"}");
            }

            if (probe.Payload.Assets.Count == 0)
            {
                Console.WriteLine("    verified  unknown; installed before payloads were verified");
            }
        }

        Console.WriteLine("  Execution providers");
        if (probe.Devices.Count == 0)
        {
            Console.WriteLine("    none enumerated");
        }
        else
        {
            foreach (var device in probe.Devices)
            {
                var kind = device.DeviceType.ToString().ToUpperInvariant();
                Console.WriteLine($"    {device.ExecutionProvider,-28} {kind,-4} {device.Description ?? device.DeviceVendor ?? "unnamed"}");
            }
        }

        var selection = EpSelector.Select(probe);
        Console.WriteLine("  Selection");
        Console.WriteLine($"    {selection.Outcome}");
        Console.WriteLine($"    {selection.Reason}");

        if (probe.Problems.Count > 0)
        {
            Console.WriteLine("  Problems");
            foreach (var problem in probe.Problems)
            {
                Console.WriteLine($"    {problem}");
            }
        }

        Console.WriteLine();
        Console.WriteLine(string.Format(
            CultureInfo.InvariantCulture,
            "Captured {0:yyyy-MM-dd HH:mm:ss}Z. Run with --json to capture this machine as a test fixture.",
            probe.CapturedAt.UtcDateTime));
    }
}
