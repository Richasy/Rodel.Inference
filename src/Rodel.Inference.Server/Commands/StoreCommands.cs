using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>Lists what the store holds.</summary>
internal static class ListCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        var references = context.Store.List();
        if (references.Count == 0)
        {
            Console.WriteLine("No models stored. Pull one with:");
            Console.WriteLine("  rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");
            return 0;
        }

        Console.WriteLine($"{"NAME",-44} {"SIZE",9}  {"REVISION",-10} LICENCE");

        foreach (var reference in references.OrderBy(r => r.ToString(), StringComparer.Ordinal))
        {
            var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
            if (manifest is null)
            {
                continue;
            }

            var revision = manifest.Revision.Length > 8 ? manifest.Revision[..8] : manifest.Revision;

            Console.WriteLine(
                $"{reference,-44} {ConsoleReporter.Format(manifest.TotalSizeBytes),9}  "
                + $"{revision,-10} {manifest.License ?? "not declared"}");
        }

        return 0;
    }
}

/// <summary>Removes a model, and any content no other name still needs.</summary>
internal static class RemoveCommand
{
    public static async Task<int> ExecuteAsync(string modelReference, CancellationToken cancellationToken)
    {
        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            Console.WriteLine($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        var removed = await context.Store.RemoveAsync(reference, cancellationToken).ConfigureAwait(false);
        if (removed.Count == 0)
        {
            // Zero removed blobs is ambiguous on its own: either the name was unknown, or its
            // content is still reachable from another name.
            var stillKnown = context.Store.List().Any(r => r.ToString() == reference.ToString());
            Console.WriteLine(stillKnown
                ? $"Removed '{reference}'. Its content is shared and was kept."
                : $"'{reference}' is not stored.");

            return 0;
        }

        Console.WriteLine($"Removed '{reference}' and {removed.Count} blob(s).");
        return 0;
    }
}

/// <summary>Reports what this machine can run.</summary>
internal static class DoctorCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        Console.WriteLine();
        Console.WriteLine("  Machine");
        Console.WriteLine($"    {Environment.ProcessorCount} logical processors · "
            + $"{System.Runtime.InteropServices.RuntimeInformation.OSArchitecture} · "
            + $"{System.Runtime.InteropServices.RuntimeInformation.OSDescription}");

        Console.WriteLine("  Store");
        Console.WriteLine($"    models    {context.Paths.Models}");
        Console.WriteLine($"    runtimes  {context.Paths.Runtimes}");
        Console.WriteLine($"    {context.Store.List().Count} model(s), "
            + $"{context.Store.Blobs.List().Count} blob(s)");

        // Both, and which one this process would use. A service and a foreground run write to
        // different places because they run as different accounts, and a doctor run is always the
        // user's — so printing only its own path would point at the wrong file exactly when the
        // service is the thing being diagnosed.
        Console.WriteLine("  Logs");
        var serviceLog = LogPaths.FileFor(isService: true);
        var userLog = LogPaths.FileFor(isService: false);
        Console.WriteLine($"    service   {Describe(serviceLog)}");
        Console.WriteLine($"    this user {Describe(userLog)}");

        // Reachability is measured rather than inferred from locale or address: it answers the
        // question that actually matters, and guessing at a user's location would be presumptuous.
        Console.WriteLine("  Registries");
        Console.WriteLine($"    huggingface  {context.HuggingFace}");
        Console.WriteLine($"    proxy        {ProxyProbe.Describe(context.HuggingFace.Endpoint)}");
        foreach (var source in context.Sources)
        {
            var latency = await source.ProbeAsync(cancellationToken).ConfigureAwait(false);
            Console.WriteLine(latency is { } elapsed
                ? $"    {source.Id,-12} {elapsed.TotalMilliseconds,6:F0} ms"
                : $"    {source.Id,-12} unreachable");
        }

        // Read without touching the network: doctor reports the state of this machine, and a
        // refresh here would report the state of a machine that had just refreshed.
        Console.WriteLine("  Index");
        var index = context.Index.GetOffline();
        Console.WriteLine($"    {index}");
        Console.WriteLine($"    from {context.ModelIndexEndpoint}");
        if (index.IsStale || index.Origin is IndexOrigin.Snapshot or IndexOrigin.None)
        {
            Console.WriteLine("    refresh it with: rin index refresh");
        }

        Console.WriteLine("  Backend");
        var accelerators = Runtime.LlamaCpp.AcceleratorProbe.Detect();
        var candidates = Runtime.LlamaCpp.LlamaCppPayloadResolver.Resolve(
            accelerators,
            architecture: Runtime.LlamaCpp.AcceleratorProbe.ProcessArchitecture);

        Console.WriteLine($"    accelerators {(accelerators.Count == 0 ? "none detected" : string.Join(", ", accelerators))}");
        Console.WriteLine($"    candidates   {string.Join(", ", candidates)}");
        Console.WriteLine($"    selected     {BackendCommand.DescribeSelection(context.Backend)}");

        // The build a load would actually launch, resolved exactly the way a load resolves it.
        // This used to ask upstream what the newest build was and then look for that, so a machine
        // holding a working payload was told "not installed yet" two lines above device data that
        // could only have come from the payload it had just called absent.
        var backendRuntime = new Runtime.LlamaCpp.LlamaCppRuntime(context.Payloads, context.Backend);

        Runtime.LlamaCpp.BackendSelection? backend = null;

        try
        {
            var selection = await backendRuntime
                .SelectBackendAsync(candidates, cancellationToken)
                .ConfigureAwait(false);

            backend = selection;
            var payload = selection.Payload;
            Console.WriteLine($"    llama.cpp {payload.Build} · {payload.Id}");
            Console.WriteLine($"    at {payload.Directory}");

            // Three words, three meanings. A local build is not "unverified": it is a directory the
            // user compiled, with no release digest that could ever be compared against (ADR 0012).
            Console.WriteLine(selection.Origin is Runtime.LlamaCpp.BackendOrigin.LocalBuild
                ? "    verified  local; your own build, so there is nothing to compare against"
                : Payloads.PayloadRecord.Read(payload.Directory)?.Assets.FirstOrDefault()?.Digest
                    is { Length: > 0 } digest
                    ? $"    verified  {digest}"
                    : "    verified  unknown; installed before payloads were verified");

            if (selection.Origin is not Runtime.LlamaCpp.BackendOrigin.LocalBuild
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
                Console.WriteLine($"    x this build has no accelerator support although "
                    + $"{string.Join(", ", accelerators)} was detected;");
                Console.WriteLine("      models will run in system memory · rin backend ls");
            }
        }
        catch (Exception failure) when (failure is HttpRequestException or InvalidOperationException
            or DirectoryNotFoundException or FileNotFoundException)
        {
            // Named, not swallowed. A pinned build that cannot be obtained and a local directory
            // that has been deleted are the two states a person needs doctor for most.
            Console.WriteLine($"    x {failure.Message}");
        }

        // Devices come from the installed payload rather than from a vendor library, so the free
        // figures are the ones the loader itself will see.
        Console.WriteLine("  Devices");
        var runtime = new Runtime.LlamaCpp.LlamaCppRuntime(
            context.Payloads,
            context.Backend);

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false);
        if (hardware is null || hardware.Devices.Count == 0)
        {
            // Detected-but-blind is a different situation from having no accelerator, and the
            // remedies are opposite: one is a driver problem, the other is simply a CPU machine.
            // Saying "runs in system memory" to somebody holding a working GPU is confidently wrong.
            if (accelerators.Count == 0)
            {
                Console.WriteLine("    none detected; this machine runs models in system memory");
            }
            else if (backend is { Origin: not Runtime.LlamaCpp.BackendOrigin.LocalBuild }
                && !backend.Payload.Id.IsAccelerated)
            {
                // A third case, created by being able to choose a build: a CPU payload enumerates
                // nothing because that is what it is, not because a driver is too old. Offering the
                // driver explanation here would send somebody to update a driver that is fine.
                Console.WriteLine($"    {string.Join(", ", accelerators)} detected, but "
                    + $"{backend.Payload.Build} is a {backend.Payload.Id} build and has no");
                Console.WriteLine("    accelerator support · pick one that does: rin backend ls");
            }
            else
            {
                Console.WriteLine($"    {string.Join(", ", accelerators)} detected, but the "
                    + $"{hardware?.BackendId ?? candidates[0].ToString()} payload enumerates none");
                Console.WriteLine("    usually a driver older than the backend's CUDA version;");

                // Only true when nothing was stated. A pinned build is used verbatim, so promising
                // that another candidate will be tried would describe behaviour that cannot happen.
                Console.WriteLine(backend?.IsExplicit == true
                    ? "    this build was chosen explicitly, so no other candidate is tried"
                    : "    the next candidate is tried on the next run: "
                        + string.Join(", ", candidates.Skip(1)));
            }
        }
        else
        {
            foreach (var device in hardware.Devices)
            {
                Console.WriteLine($"    {device.Id,-10} {device.Name} · "
                    + $"{ConsoleReporter.Format((long)device.FreeMemoryBytes)} free of "
                    + $"{ConsoleReporter.Format((long)device.TotalMemoryBytes)}"
                    + (device.IsIntegrated ? " · integrated" : string.Empty));
            }
        }

        if (hardware is not null)
        {
            ReportWhatRuns(runtime, index.Index, hardware);
        }

        ReportNeuralProcessors();

        Console.WriteLine();

        if (OperatingSystem.IsWindows())
        {
            await ReportServiceAsync(context, cancellationToken).ConfigureAwait(false);
        }

        return 0;
    }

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

    /// <summary>Describes a log file: where it is, and whether there is anything in it yet.</summary>    /// <param name="path">The file to describe.</param>
    /// <returns>The path, with its size when it exists.</returns>
    private static string Describe(string path)
    {
        var file = new FileInfo(path);
        return file.Exists
            ? $"{path} ({ConsoleReporter.Format(file.Length)})"
            : $"{path} (not written yet)";
    }

    /// <summary>
    /// Reports what this machine can actually run, from the index and the devices present.
    /// </summary>    /// <remarks>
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
        var survey = MachineFitPlanner.Take(runtime, index, hardware, Context);

        var where = survey.Placement is FitPlacement.Device
            ? $"fully on device at {Context} context"
            : $"in system memory at {Context} context · no accelerator visible";

        Console.WriteLine();
        Console.WriteLine($"  Runs on this machine · {where}");

        if (survey.Fits.Count == 0)
        {
            Console.WriteLine("    nothing in the index fits on this machine");
        }
        else
        {
            // The runnable form, not the short name. A recommendation the reader cannot act on is
            // worse than none, and under ADR 0002 D3 a short name does not run.
            foreach (var fit in survey.Fits.Take(10))
            {
                Console.WriteLine();
                Console.WriteLine($"    {fit.Alias}  ·  {fit.Quantization}  ·  "
                    + $"{ConsoleReporter.Format(fit.DownloadBytes)} to fetch, "
                    + $"{ConsoleReporter.Format((long)fit.FootprintBytes)} loaded");
                Console.WriteLine($"      rin run {fit.Reference}:{fit.Quantization}");
            }

            if (survey.Fits.Count > 10)
            {
                Console.WriteLine();
                Console.WriteLine($"    and {survey.Fits.Count - 10} more · rin search <text>");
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
    /// Reports the Windows service, and whether it still agrees with this user about the store.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is why there is no <c>rin service status</c>: the question "is the service installed and
    /// working" is a question about the state of this machine, which is what this command already
    /// answers.
    /// </para>
    /// <para>
    /// The drift check is the part that earns its place. A service is pinned to absolute paths when
    /// it is installed, so a user who later moves their store has a service quietly serving the old
    /// one. Nobody being able to tell which setting is in effect is the single most reported
    /// configuration failure upstream — ollama
    /// <see href="https://github.com/ollama/ollama/issues/14347">#14347</see> is somebody who
    /// configured everything correctly and had no way to see why it had no effect.
    /// </para>
    /// </remarks>
    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static async Task ReportServiceAsync(CommandContext context, CancellationToken cancellationToken)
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

        Console.WriteLine($"    endpoint {registered}");

        var identity = await ReadIdentityAsync(registered, cancellationToken).ConfigureAwait(false);
        if (identity is null)
        {
            Console.WriteLine("    not answering · start it with: Start-Service RodelInference");
            Console.WriteLine();
            return;
        }

        // What the service can see, not what this session can see. They are different questions:
        // a service runs in session 0, and an accelerator that this console enumerates is not
        // automatically one the service reached.
        Console.WriteLine(identity.Accelerators switch
        {
            null => "    accelerators unknown; the service has not finished probing",
            { Count: 0 } => "    running on CPU: no accelerator visible to the service",
            var found => $"    accelerators {string.Join(", ", found)}",
        });

        // Printed because a check nobody can see is one that can silently stop being true. It also
        // answers the question a user with a mixed toolchain actually has, which is whether the
        // service that is running is new enough for the client they want to point at it.
        Console.WriteLine(identity.Protocols switch
        {
            null => "    protocols unknown; this service predates the handshake field",
            { Count: 0 } => "    protocols none reported",
            var served => $"    protocols {string.Join(", ", served)}",
        });

        Console.WriteLine();
    }

    private static async Task<DaemonIdentity?> ReadIdentityAsync(Uri endpoint, CancellationToken cancellationToken)
    {
        try
        {
            using var client = LoopbackHttp.For(endpoint, TimeSpan.FromSeconds(5));
            var stream = await client
                .GetStreamAsync(new Uri(endpoint, "health"), cancellationToken)
                .ConfigureAwait(false);

            await using (stream.ConfigureAwait(false))
            {
                return await System.Text.Json.JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Identity, cancellationToken)
                    .ConfigureAwait(false);
            }
        }
        catch (Exception failure) when (failure is HttpRequestException
            or System.Text.Json.JsonException
            or IOException
            or TaskCanceledException)
        {
            return null;
        }
    }
}
