// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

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
internal static partial class ProbeCommand
{
    /// <summary>The switch that turns this executable into the probing child.</summary>
    internal const string WorkerArgument = "--onnx-probe-worker";

    /// <summary>The switch that excludes one provider a previous attempt proved fatal.</summary>
    internal const string SkipArgument = "--skip-provider";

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
        // In JSON mode nothing but the capture may reach standard output. The first capture is
        // taken on a machine with no payload installed, which is exactly the run that prints
        // progress - so a reporter writing to stdout would corrupt the one artifact this command
        // exists to produce, on the one occasion it matters most.
        var reporter = asJson
            ? new ConsoleReporter(Console.Error, interactive: false)
            : new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        using var context = await CommandContext
            .CreateAsync(payloadProgress: reporter.PayloadProgress(), cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var candidates = OnnxPayloadResolver.Resolve(OnnxPayloadResolver.ProcessArchitecture);
        var payload = context.OnnxPayloads.FindBestInstalled(candidates, version: null);
        string? installFailure = null;

        // Reading what Windows delivered loads nothing - it is a registry read and a few file reads
        // - so it is safe in this process, and it answers whether a payload is needed at all. A
        // machine whose runtime arrived through Windows Update should not be made to download a
        // second one it will not use.
        var delivered = WindowsMlCatalog.Read(RuntimeInformation.ProcessArchitecture);

        if (payload is null && install && delivered.Runtime is null)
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
    /// <param name="args">The process arguments, starting with <see cref="WorkerArgument"/>.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// The whole reason this executable can be its own worker: the child is short-lived, it does
    /// one thing, and if the runtime faults while loading, only the child dies. Arguments are
    /// parsed here rather than by the caller so that the one place that knows this private calling
    /// convention is the one place that defines it.
    /// </remarks>
    public static int RunWorker(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);

        var positional = new List<string>();
        var skip = new List<string>();

        for (var index = 1; index < args.Length; index++)
        {
            if (string.Equals(args[index], SkipArgument, StringComparison.Ordinal) && index + 1 < args.Length)
            {
                skip.Add(args[++index]);
            }
            else
            {
                positional.Add(args[index]);
            }
        }

        OnnxPayload? payload = null;

        if (positional.Count > 0
            && positional[0] is { Length: > 0 } payloadDirectory
            && OnnxPayloadStore.FindNativeDirectory(payloadDirectory) is { } native)
        {
            payload = new OnnxPayload(
                OnnxPayloadId.Parse(positional.Count > 2 ? positional[2] : "unknown"),
                positional.Count > 1 ? positional[1] : "unknown",
                payloadDirectory,
                native);
        }

        Console.OutputEncoding = Encoding.UTF8;
        Console.Out.Write(OnnxProbeDocument.Write(OnnxProbeRunner.RunInWorker(payload, skip)));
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
                .InstallAsync(candidates[0], version, context.PayloadProgress, cancellationToken)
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
            return OnnxProbeRunner.DescribeMachine() with
            {
                Status = OnnxProbeStatus.WorkerFailed,
                Problems = ["This process could not locate its own executable, so no child could be launched."],
            };
        }

        // A registration that terminates the child is excluded and the child run again. This is
        // what process isolation buys, and it is not hypothetical: on an AMD Ryzen AI 9 HX 370 the
        // provider Windows Update installed as onnxruntime_vitisai_ep.dll ends the process with
        // STATUS_STACK_BUFFER_OVERRUN, so without this the machine with the neural processor is
        // exactly the machine that gets no capture at all. Bounded by the number of providers,
        // and in practice one retry.
        var fatal = new List<string>();

        while (true)
        {
            var attempt = await LaunchAsync(executable, payload, fatal, cancellationToken)
                .ConfigureAwait(false);

            if (attempt.Capture is { } capture)
            {
                return capture;
            }

            if (attempt.DiedRegistering is { } provider && !fatal.Contains(provider))
            {
                fatal.Add(provider);
                continue;
            }

            return Failed(payload, attempt.Problem);
        }
    }

    /// <summary>What one run of the probing child produced.</summary>
    /// <param name="Capture">The capture, when the child produced one.</param>
    /// <param name="DiedRegistering">The provider it was registering when it died, when it died.</param>
    /// <param name="Problem">Why there is no capture, when there is none.</param>
    internal readonly record struct WorkerAttempt(
        OnnxProbe? Capture,
        string? DiedRegistering,
        string Problem);

    private static ValueTask<WorkerAttempt> LaunchAsync(
        string executable,
        OnnxPayload? payload,
        IReadOnlyList<string> skip,
        CancellationToken cancellationToken)
    {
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

        foreach (var provider in skip)
        {
            startInfo.ArgumentList.Add(SkipArgument);
            startInfo.ArgumentList.Add(provider);
        }

        return LaunchCoreAsync(startInfo, WorkerTimeout, cancellationToken);
    }

    internal static async ValueTask<WorkerAttempt> LaunchCoreAsync(
        ProcessStartInfo startInfo,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(startInfo);

        string? lastRegistration = null;
        var registrationLock = new Lock();

        void TrackRegistration(string line)
        {
            var trimmed = line.Trim();
            if (!trimmed.StartsWith(OnnxProbeRunner.RegistrationMarker, StringComparison.Ordinal))
            {
                return;
            }

            var provider = trimmed[OnnxProbeRunner.RegistrationMarker.Length..].Trim();
            if (provider.Length > 0)
            {
                lock (registrationLock)
                {
                    lastRegistration = provider;
                }
            }
        }

        string? ReadLastRegistration()
        {
            lock (registrationLock)
            {
                return lastRegistration;
            }
        }

        SupervisedChildProcess child;
        try
        {
            // Mandatory ProcessJob on Windows + concurrent bounded stderr draining so neither
            // pipe saturation nor an abrupt native fault can leak descendants or wedge the parent.
            child = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardError = true,
                    StderrTail = new DiagnosticTail(maxLines: 256, maxTotalChars: 16384),
                    StderrObserver = TrackRegistration,
                });
        }
        catch (Exception failure) when (failure is Win32Exception or InvalidOperationException or IOException)
        {
            return new WorkerAttempt(null, null, $"The probing child process could not be started: {failure.Message}");
        }

        await using (child.ConfigureAwait(false))
        {
            // Drain stdout concurrently from startup so a large JSON capture never fills the pipe
            // buffer while we wait for child exit.
            var stdoutTask = Task.Run(() => child.StandardOutput!.ReadToEnd(), CancellationToken.None);

            // Bounded. A wedged execution provider is a documented failure - onnxruntime #18353 is QNN
            // graph finalisation taking minutes and exhausting memory - so the wait cannot be open ended.
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            deadline.CancelAfter(timeout);

            int exitCode;
            try
            {
                exitCode = await child.WaitForExitAsync(deadline.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Always terminate the Windows job and await exit + stderr drain before returning
                // or rethrowing so no child or descendant outlives the probe.
                await child.TerminateAndWaitAsync().ConfigureAwait(false);
                await ObserveAndIgnoreAsync(stdoutTask).ConfigureAwait(false);

                if (cancellationToken.IsCancellationRequested)
                {
                    throw;
                }

                var hung = ReadLastRegistration() ?? LastRegistration(child.StderrTail?.SnapshotLines() ?? []);

                return new WorkerAttempt(
                    null,
                    hung,
                    $"The probing child did not answer within {timeout.TotalSeconds:F0} seconds "
                    + "and was stopped"
                    + (hung is not null ? $" while registering {hung}." : "."));
            }

            // Reap any descendant still holding inherited pipe handles and await stderr drain EOF.
            await child.TerminateAndWaitAsync().ConfigureAwait(false);
            var output = await stdoutTask.ConfigureAwait(false);
            var error = child.StderrTail?.Snapshot() ?? string.Empty;
            var errorLines = child.StderrTail?.SnapshotLines() ?? [];

            try
            {
                var capture = OnnxProbeDocument.Read(output);

                // A child that printed a capture and then died on the way out has still told the truth
                // about the machine, but not saying so would hide a native fault - which is the one
                // thing this arrangement exists to catch.
                return new WorkerAttempt(
                    exitCode == 0
                        ? capture
                        : capture with
                        {
                            Problems =
                            [
                                .. capture.Problems,
                                $"The probing child exited with code {exitCode} after answering"
                                    + (error.Length > 0 ? $": {Bound(error)}" : "."),
                            ],
                        },
                    null,
                    string.Empty);
            }
            catch (Exception failure) when (failure is JsonException or ArgumentException)
            {
                // A child that died taking the runtime with it is exactly the outcome process isolation
                // exists for, and it has to be reported as itself rather than as "no providers".
                var culprit = ReadLastRegistration() ?? LastRegistration(errorLines);
                var detail = culprit is not null
                    ? $"registering {culprit} terminated it (exit code {exitCode})"
                    : error.Length > 0 ? Bound(error) : $"exit code {exitCode}";

                return new WorkerAttempt(null, culprit, $"The probing child produced no usable capture: {detail}");
            }
        }
    }

    private static async Task ObserveAndIgnoreAsync(Task task)
    {
        try
        {
            await task.ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or ObjectDisposedException or InvalidOperationException)
        {
        }
    }

    /// <summary>
    /// Reads the provider the child was registering when it stopped producing output.
    /// </summary>
    /// <param name="lines">Lines the child wrote to standard error.</param>
    /// <returns>The provider's registration name, or null when the child named none.</returns>
    /// <remarks>
    /// The marker is written and flushed <em>before</em> each attempt precisely because the failure
    /// it identifies does not return. A native termination leaves no exception, no exit path and no
    /// capture — the last line on the error stream is the only thing that survives it.
    /// </remarks>
    private static string? LastRegistration(IReadOnlyList<string> lines)
    {
        string? last = null;

        foreach (var line in lines)
        {
            var trimmed = line.Trim();
            if (trimmed.StartsWith(OnnxProbeRunner.RegistrationMarker, StringComparison.Ordinal))
            {
                last = trimmed[OnnxProbeRunner.RegistrationMarker.Length..].Trim();
            }
        }

        return last is { Length: > 0 } ? last : null;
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
        var local = OnnxProbeRunner.DescribeMachine();
        return local with
        {
            Status = OnnxProbeStatus.WorkerFailed,
            Payload = payload is null
                ? null
                : new OnnxProbePayload(payload.Id.ToString(), payload.Version, payload.Directory, []),
            Problems = [problem],
        };
    }
}
