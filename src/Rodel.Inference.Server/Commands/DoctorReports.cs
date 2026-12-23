// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

using Spectre.Console;

namespace Rodel.Inference.Server;

internal static partial class DoctorCommand
{
    /// <summary>
    /// Names any neural processor this machine has, and points at the command that explains it.
    /// </summary>
    /// <remarks>
    /// One line, not a second report. <c>rin probe</c> already answers this properly and loads a
    /// runtime in a child process to do it; repeating that here would duplicate the answer and make
    /// <c>doctor</c> slow. What <c>doctor</c> owes the user is knowing the question exists — a
    /// Copilot+ PC whose neural processor is never mentioned anywhere is a machine whose owner has
    /// no reason to look.
    /// </remarks>
    private static void ReportNeuralProcessors()
    {
        var processors = Runtime.Onnx.NpuDetection.FromRegistrations(
            Runtime.Onnx.NpuRegistry.ReadRegistrations());

        Console.WriteLine("  Neural processors");

        if (processors.Count == 0)
        {
            Console.WriteLine("    none installed");
            return;
        }

        foreach (var processor in processors)
        {
            Console.WriteLine($"    {processor.Description} · driver {processor.DriverVersion ?? "unknown"}");
        }

        // Whether Windows has delivered an execution provider for it is a registry read and a few
        // file reads, so it costs nothing and loads nothing - and it is the single most useful thing
        // to know next to the hardware. An installed neural processor with no provider delivered is
        // Foundry Local #792, where the model quietly runs on the CPU instead.
        var delivered = Runtime.Onnx.WindowsMlCatalog.Read(
            System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture);

        if (delivered.Providers.Count == 0)
        {
            Console.WriteLine("    no execution provider delivered by Windows for it yet");
        }
        else
        {
            var packages = delivered.Providers
                .Select(provider => provider.Package)
                .Distinct(StringComparer.Ordinal)
                .Order(StringComparer.Ordinal);

            Console.WriteLine($"    Windows delivered {string.Join(", ", packages)}");
        }

        // Delivered is still not usable. Whether one actually loads and drives the hardware needs
        // the runtime, which doctor does not load.
        Console.WriteLine("    whether one can be used: rin probe");
    }

    /// <summary>
    /// Reports what this machine can actually run, from the index and the devices present.
    /// </summary>
    /// <remarks>
    /// The hardest question for somebody new is not installation, it is which model to choose. This
    /// is the one answer this project is in a position to give: not which model is good, but which
    /// ones fit the hardware in front of them.
    /// </remarks>
    /// <param name="runtime">The backend that prices a configuration.</param>
    /// <param name="index">The model index.</param>
    /// <param name="hardware">The devices present.</param>
    private static void ReportWhatRuns(
        Runtime.LlamaCpp.LlamaCppRuntime runtime,
        ModelIndex index,
        HardwareProfile hardware)
    {
        if (index.Models.Count == 0)
        {
            return;
        }

        const int Context = 8192;
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var survey = MachineFitPlanner.Take(runtime, index, hardware, Context);

        var where = survey.Placement is FitPlacement.Device
            ? $"fully on device at {Context} context"
            : $"in system memory at {Context} context, no accelerator visible";

        reporter.Blank();
        reporter.Section("Runs on this machine", where);

        if (survey.Fits.Count == 0)
        {
            reporter.Rich("[grey]nothing in the index fits on this machine[/]");
        }
        else
        {
            // The runnable form, not the short name. A recommendation the reader cannot act on is
            // worse than none, and under ADR 0002 D3 a short name does not run.
            foreach (var fit in survey.Fits.Take(10))
            {
                reporter.Blank();
                reporter.Section(fit.Alias, $"{Markup.Escape(fit.Quantization)} {reporter.Glyphs.Separator} "
                    + $"{ConsoleReporter.Format(fit.DownloadBytes)} to fetch, "
                    + $"{ConsoleReporter.Format((long)fit.FootprintBytes)} loaded");
                reporter.Rich($"[blue]rin run {Markup.Escape($"{fit.Reference}:{fit.Quantization}")}[/]");
            }

            if (survey.Fits.Count > 10)
            {
                reporter.Blank();
                reporter.Note($"and {survey.Fits.Count - 10} more: rin search <text>");
            }
        }

        // Said rather than silently dropped. A catalogue that quietly removes what a machine cannot
        // use leaves the user with no way to tell that anything was removed.
        if (survey.TooLarge > 0 || survey.Unmeasured > 0)
        {
            Console.WriteLine();
        }

        if (survey.TooLarge > 0)
        {
            Console.WriteLine($"    {survey.TooLarge} more need more memory than this machine has free");
        }

        if (survey.Unmeasured > 0)
        {
            Console.WriteLine($"    {survey.Unmeasured} could not be priced; the index has no header for them");
        }

        Console.WriteLine();
        Console.WriteLine("    Ordered by size, not by merit: this reports what fits, never what is good.");

        // Fitting and being pleasant to use are different claims. Saying so is a fact; refusing to
        // list large models on a CPU would be a hidden threshold, which ADR 0003 D1 forbids.
        if (survey.Placement is FitPlacement.Host)
        {
            Console.WriteLine("    These fit in RAM and run on the CPU, which is far slower than a GPU;");
            Console.WriteLine("    the largest will generate a few tokens per second at best.");
        }
    }

    /// <summary>
    /// Reports the Windows service, and whether the endpoint identifies a Rodel.Inference daemon.
    /// </summary>
    /// <remarks>
    /// This is why there is no <c>rin service status</c>: the question "is the service installed and
    /// working" is a question about the state of this machine, which is what this command already
    /// answers.
    /// </remarks>
    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static async Task ReportServiceAsync(CancellationToken cancellationToken)
    {
        Console.WriteLine("  Service");

        var state = ServiceControl.Describe(WindowsServiceHost.ServiceName);
        if (state is null)
        {
            Console.WriteLine("    not installed · install it with: rin service install");
            Console.WriteLine();
            return;
        }

        Console.WriteLine($"    {WindowsServiceHost.ServiceName} · {state} · runs as {WindowsServiceHost.Account}");

        var registered = await DaemonRegistration.ReadAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        if (registered is null)
        {
            Console.WriteLine("    no endpoint recorded; it has not run since it was installed");
            Console.WriteLine();
            return;
        }

        var endpoint = DaemonEndpoint.Normalize(registered);
        Console.WriteLine($"    endpoint {endpoint}");

        var apiKey = CommandContext.Trimmed(
            Environment.GetEnvironmentVariable(InferenceEngineOptions.ApiKeyVariable));

        using var client = LoopbackHttp.For(endpoint, TimeSpan.FromSeconds(5));
        var observation = await ObserveServiceHealthAsync(client, endpoint, apiKey, cancellationToken)
            .ConfigureAwait(false);

        foreach (var line in FormatServiceHealth(observation))
        {
            Console.WriteLine($"    {line}");
        }

        Console.WriteLine();
    }

    internal static ValueTask<DaemonHealthObservation> ObserveServiceHealthAsync(
        HttpClient http,
        Uri endpoint,
        string? apiKey,
        CancellationToken cancellationToken) =>
        DaemonHealthProbe.ProbeAsync(http, endpoint, apiKey, TimeSpan.FromSeconds(5), cancellationToken);

    internal static IReadOnlyList<string> FormatServiceHealth(DaemonHealthObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);

        return observation.Status switch
        {
            DaemonHealthStatus.Healthy when observation.Identity is { IsRodelInference: true } identity =>
            [
                // What the service can see, not what this session can see. They are different
                // questions: a service runs in session 0, and an accelerator that this console
                // enumerates is not automatically one the service reached.
                identity.Accelerators switch
                {
                    null => "accelerators unknown; the service has not finished probing",
                    { Count: 0 } => "running on CPU: no accelerator visible to the service",
                    var found => $"accelerators {string.Join(", ", found)}",
                },
                identity.Protocols switch
                {
                    null => "protocols unknown; this service predates the handshake field",
                    { Count: 0 } => "protocols none reported",
                    var served => $"protocols {string.Join(", ", served)}",
                },
            ],
            DaemonHealthStatus.AuthRequired =>
            [
                $"authentication required; set {InferenceEngineOptions.ApiKeyVariable} to inspect service health",
            ],
            DaemonHealthStatus.Unrecognized =>
            [
                "another process answered at this endpoint (not Rodel.Inference)",
            ],
            _ =>
            [
                "not answering · start it with: Start-Service RodelInference",
            ],
        };
    }
}
