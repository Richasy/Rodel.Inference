// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>Reports what this machine can run.</summary>
internal static partial class DoctorCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var glyphs = reporter.Glyphs;

        reporter.Blank();
        reporter.Section("Machine", $"{Environment.ProcessorCount} logical processors {glyphs.Separator} "
            + $"{System.Runtime.InteropServices.RuntimeInformation.OSArchitecture}");
        reporter.Rich($"[grey]{Markup.Escape(System.Runtime.InteropServices.RuntimeInformation.OSDescription)}[/]");

        reporter.Blank();
        reporter.Section("Store", $"{context.Store.List().Count} model(s) {glyphs.Separator} "
            + $"{context.Store.Blobs.List().Count} blob(s)");
        reporter.Columns(
        [
            ConsoleRow.Of(ConsoleCell.Left("models"), ConsoleCell.Left($"[grey]{Markup.Escape(ConsoleLayout.Ellipsis(context.Paths.Models.ToString(), reporter.Width - 18))}[/]")),
            ConsoleRow.Of(ConsoleCell.Left("runtimes"), ConsoleCell.Left($"[grey]{Markup.Escape(ConsoleLayout.Ellipsis(context.Paths.Runtimes.ToString(), reporter.Width - 18))}[/]")),
        ]);

        // Both, and which one this process would use. A service and a foreground run write to
        // different places because they run as different accounts, and a doctor run is always the
        // user's — so printing only its own path would point at the wrong file exactly when the
        // service is the thing being diagnosed.
        reporter.Blank();
        reporter.Section("Logs", null);
        reporter.Columns(
        [
            ConsoleRow.Of(ConsoleCell.Left("service"), ConsoleCell.Left($"[grey]{Markup.Escape(Describe(LogPaths.FileFor(isService: true)))}[/]")),
            ConsoleRow.Of(ConsoleCell.Left("this user"), ConsoleCell.Left($"[grey]{Markup.Escape(Describe(LogPaths.FileFor(isService: false)))}[/]")),
        ]);

        // Reachability is measured rather than inferred from locale or address: it answers the
        // question that actually matters, and guessing at a user's location would be presumptuous.
        reporter.Blank();
        reporter.Section("Registries", Markup.Escape(ProxyProbe.Describe(context.HuggingFace.Endpoint).ToString()));

        var registries = new List<ConsoleRow>();
        foreach (var source in context.Sources)
        {
            var latency = await source.ProbeAsync(cancellationToken).ConfigureAwait(false);
            registries.Add(ConsoleRow.Of(
                ConsoleCell.Left(latency is null
                    ? $"[red]{glyphs.Bad}[/] {Markup.Escape(source.Id.ToString())}"
                    : $"[green]{glyphs.Ok}[/] {Markup.Escape(source.Id.ToString())}"),
                ConsoleCell.Right(latency is { } elapsed
                    ? $"[grey]{elapsed.TotalMilliseconds:F0} ms[/]"
                    : "[red]unreachable[/]")));
        }

        reporter.Columns(registries);
        reporter.Path(context.HuggingFace.ToString());

        // Read without touching the network: doctor reports the state of this machine, and a
        // refresh here would report the state of a machine that had just refreshed.
        reporter.Blank();
        var index = context.Index.GetOffline();
        reporter.Section("Index", Markup.Escape(index.ToString()));
        reporter.Path(context.ModelIndexEndpoint.ToString());
        if (index.IsStale || index.Origin is IndexOrigin.Snapshot or IndexOrigin.None)
        {
            reporter.Rich($"[yellow]{glyphs.Warn}[/] refresh it with  [blue]rin index refresh[/]");
        }

        reporter.Blank();
        reporter.Section("Backend", null);
        var accelerators = AcceleratorProbe.Detect();

        // What the hardware offers, for the line that reports it.
        var detected = LlamaCppPayloadResolver.Resolve(
            accelerators,
            architecture: AcceleratorProbe.ProcessArchitecture);

        // What a load would actually try, which is the single stated variant when one is pinned.
        // Resolving these two the same way is how `doctor` came to report a backend the loader
        // would not have used — the disagreement ADR 0025 already records once.
        var candidates = context.Backend.ResolveCandidates(accelerators);

        reporter.Columns(
        [
            ConsoleRow.Of(
                ConsoleCell.Left("accelerators"),
                ConsoleCell.Left(accelerators.Count == 0
                    ? "[grey]none detected[/]"
                    : Markup.Escape(string.Join(", ", accelerators)))),
            ConsoleRow.Of(
                ConsoleCell.Left("candidates"),
                ConsoleCell.Left($"[grey]{Markup.Escape(string.Join(", ", detected))}[/]")),
            ConsoleRow.Of(
                ConsoleCell.Left("selected"),
                ConsoleCell.Left($"[grey]{Markup.Escape(BackendCommand.DescribeSelection(context.Backend))}[/]")),
        ]);

        var runtime = new LlamaCppRuntime(context.Payloads, context.Backend);
        var backend = await ReportBackendAsync(
            runtime,
            context.Backend,
            reporter,
            accelerators,
            candidates,
            cancellationToken).ConfigureAwait(false);

        // Devices come from the installed payload rather than from a vendor library, so the free
        // figures are the ones the loader itself will see.
        reporter.Blank();
        reporter.Section("Devices", null);
        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false);
        ReportDevices(reporter, hardware, accelerators, candidates, backend, context.Payloads.ListInstalled().Count);

        if (hardware is not null)
        {
            ReportWhatRuns(runtime, index.Index, hardware);
        }

        ReportNeuralProcessors();

        Console.WriteLine();

        if (OperatingSystem.IsWindows())
        {
            await ReportServiceAsync(cancellationToken).ConfigureAwait(false);
        }

        return 0;
    }

    internal static async ValueTask<BackendSelection?> ReportBackendAsync(
        LlamaCppRuntime runtime,
        LlamaCppRuntimeOptions options,
        ConsoleReporter reporter,
        IReadOnlyCollection<AcceleratorKind> accelerators,
        IReadOnlyList<LlamaCppPayloadId> candidates,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(reporter);
        ArgumentNullException.ThrowIfNull(accelerators);
        ArgumentNullException.ThrowIfNull(candidates);

        var glyphs = reporter.Glyphs;

        try
        {
            var selection = await runtime
                .TrySelectInstalledAsync(candidates, cancellationToken)
                .ConfigureAwait(false);

            if (selection is null)
            {
                reporter.Rich(options.Build is { Length: > 0 } pinned
                    ? $"[yellow]{glyphs.Warn}[/] llama.cpp {Markup.Escape(pinned)} is pinned but not installed yet; "
                        + "fetched on first run or with [blue]rin backend use[/]"
                    : "[grey]not installed yet; a backend is fetched the first time a model runs[/]");
                return null;
            }

            var payload = selection.Payload;

            // Three words, three meanings. A local build is not "unverified": it is a directory the
            // user compiled, with no release digest that could ever be compared against (ADR 0012).
            var verified = selection.Origin is BackendOrigin.LocalBuild
                ? "[yellow]local; your own build, so there is nothing to compare against[/]"
                : Payloads.PayloadRecord.Read(payload.Directory)?.Assets.FirstOrDefault()?.Digest
                    is { Length: > 0 } digest
                    ? $"[grey]{Markup.Escape(ConsoleLayout.Ellipsis(digest, reporter.Width - 18))}[/]"
                    : "[yellow]unknown; installed before payloads were verified[/]";

            reporter.Rich($"[green]{glyphs.Ok}[/] llama.cpp {Markup.Escape(payload.Build)} "
                + $"[grey]{Markup.Escape(payload.Id.ToString())}[/]");
            reporter.Columns(
            [
                ConsoleRow.Of(
                    ConsoleCell.Left("at"),
                    ConsoleCell.Left($"[grey]{Markup.Escape(ConsoleLayout.Ellipsis(payload.Directory, reporter.Width - 18))}[/]")),
                ConsoleRow.Of(ConsoleCell.Left("verified"), ConsoleCell.Left(verified)),
            ]);

            if (selection.Origin is not BackendOrigin.LocalBuild
                && !payload.Id.IsAccelerated
                && accelerators.Count > 0)
            {
                // The failure ollama #14258 and #15918 describe, said out loud. An accelerator is
                // present and this backend cannot use it, which costs an order of magnitude and is
                // otherwise indistinguishable from the machine simply being slow.
                //
                // Never claimed for a local build: its identifier says nothing about what it
                // supports, and the Devices section below answers the same question from a probe
                // rather than from a name.
                reporter.Rich($"[red]{glyphs.Bad}[/] this build has no accelerator support although "
                    + $"{Markup.Escape(string.Join(", ", accelerators))} was detected");
                reporter.Rich("[grey]models will run in system memory[/]  [blue]rin backend ls[/]");
            }

            return selection;
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or DirectoryNotFoundException or FileNotFoundException)
        {
            // Named, not swallowed. A local directory that has been deleted or cannot be queried is
            // one of the states a person needs doctor for most.
            reporter.Rich($"[red]{glyphs.Bad}[/] {Markup.Escape(failure.Message)}");
            return null;
        }
    }

    private static void ReportDevices(
        ConsoleReporter reporter,
        HardwareProfile? hardware,
        IReadOnlyCollection<AcceleratorKind> accelerators,
        IReadOnlyList<LlamaCppPayloadId> candidates,
        BackendSelection? backend,
        int installedPayloadCount)
    {
        var glyphs = reporter.Glyphs;

        if (hardware is null || hardware.Devices.Count == 0)
        {
            // Detected-but-blind is a different situation from having no accelerator, and the
            // remedies are opposite: one is a driver problem, the other is simply a CPU machine.
            // Saying "runs in system memory" to somebody holding a working GPU is confidently wrong.
            if (accelerators.Count == 0)
            {
                reporter.Rich("[grey]none detected; this machine runs models in system memory[/]");
            }
            else if (backend is null && installedPayloadCount == 0)
            {
                reporter.Rich($"[grey]{Markup.Escape(string.Join(", ", accelerators))} detected; "
                    + "devices will be probed once a backend is installed[/]");
            }
            else if (backend is { Origin: not BackendOrigin.LocalBuild }
                && !backend.Payload.Id.IsAccelerated)
            {
                // A third case, created by being able to choose a build: a CPU payload enumerates
                // nothing because that is what it is, not because a driver is too old. Offering the
                // driver explanation here would send somebody to update a driver that is fine.
                reporter.Rich($"[red]{glyphs.Bad}[/] {Markup.Escape(string.Join(", ", accelerators))} "
                    + $"detected, but {Markup.Escape(backend.Payload.Build)} is a "
                    + $"{Markup.Escape(backend.Payload.Id.ToString())} build with no accelerator support");
                reporter.Rich("[grey]pick one that has it[/]  [blue]rin backend ls[/]");
            }
            else
            {
                reporter.Rich($"[red]{glyphs.Bad}[/] {Markup.Escape(string.Join(", ", accelerators))} detected, "
                    + $"but the {Markup.Escape(hardware?.BackendId ?? candidates[0].ToString())} payload enumerates none");

                // Only true when nothing was stated. A pinned build is used verbatim, so promising
                // that another candidate will be tried would describe behaviour that cannot happen.
                reporter.Rich(backend?.IsExplicit == true
                    ? "[grey]usually a driver older than the backend's CUDA version; this build was "
                        + "chosen explicitly, so no other candidate is tried[/]"
                    : "[grey]usually a driver older than the backend's CUDA version; "
                        + $"the next candidate is tried on the next run: {Markup.Escape(string.Join(", ", candidates.Skip(1)))}[/]");
            }

            return;
        }

        var devices = new List<ConsoleRow>();
        foreach (var device in hardware.Devices)
        {
            devices.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(device.Id)),
                ConsoleCell.Left(Markup.Escape(device.Name)),
                ConsoleCell.Right(ConsoleReporter.Format((long)device.FreeMemoryBytes)),
                ConsoleCell.Left($"[grey]free of {ConsoleReporter.Format((long)device.TotalMemoryBytes)}"
                    + (device.IsIntegrated ? $" {glyphs.Separator} integrated" : string.Empty) + "[/]")));
        }

        reporter.Columns(devices);
    }

    /// <summary>Describes a log file: where it is, and whether there is anything in it yet.</summary>
    /// <param name="path">The file to describe.</param>
    /// <returns>The path, with its size when it exists.</returns>
    private static string Describe(string path)
    {
        var file = new FileInfo(path);
        return file.Exists
            ? $"{path} ({ConsoleReporter.Format(file.Length)})"
            : $"{path} (not written yet)";
    }
}
