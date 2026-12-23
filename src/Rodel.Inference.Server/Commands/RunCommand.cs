// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>Streams one turn, printing it, and reports how it ended.</summary>
/// <param name="history">The conversation so far, ending with the user's turn.</param>
/// <param name="capture">Collects the answer text so it can be added to the history.</param>
/// <param name="cancellationToken">Cancels generation.</param>
/// <returns>What the turn cost, and whether it should be dropped from the history.</returns>
internal delegate Task<TurnOutcome> ChatExchange(
    IReadOnlyList<ChatMessage> history,
    System.Text.StringBuilder? capture,
    CancellationToken cancellationToken);

/// <summary>How one turn ended, and what it cost.</summary>
/// <param name="Failed">True when the turn should be dropped from the history.</param>
/// <param name="Usage">
/// What the backend reported, or null when the turn ended before saying. A turn that failed
/// mid-stream and a turn stopped with Ctrl+C are the same statement here — both may have produced
/// tokens nobody can now count — which is why they are one case rather than two.
/// </param>
internal readonly record struct TurnOutcome(bool Failed, InferenceUsage? Usage)
{
    /// <summary>A turn that ended without an answer and without counts.</summary>
    public static TurnOutcome Broken => new(Failed: true, Usage: null);

    /// <summary>A turn that answered.</summary>
    /// <param name="usage">What it reported, if anything.</param>
    /// <returns>The outcome.</returns>
    public static TurnOutcome Answered(InferenceUsage? usage) => new(Failed: false, Usage: usage);
}

/// <summary>What inspecting the model told the run.</summary>
/// <param name="Estimate">The predicted footprint, or null when the model could not be described.</param>
/// <param name="Capabilities">
/// What the model declares. Carried out of the plan because the spinner's label depends on it and
/// the plan is the only place the header is read — inspecting a second time would be a second
/// answer to one question.
/// </param>
internal readonly record struct RunPlan(MemoryEstimate? Estimate, ModelCapabilities Capabilities);

/// <summary>
/// Prepares a model and holds a conversation with it.
/// </summary>
/// <remarks>
/// One command carries the whole first-run path: probe, fetch a backend, resolve and download the
/// model, show the plan, launch a worker, and start a session. Splitting it would make the first
/// conversation a multi-step ritual, which is exactly the friction this project exists to remove.
/// </remarks>
internal static class RunCommand
{
    public static async Task<int> ExecuteAsync(
        string modelReference,
        int? contextLength,
        int? gpuLayers,
        string? prompt,
        bool local,
        ThinkingDisplay thinking,
        string? modelsDirectory,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        using var context = await CommandContext
            .CreateAsync(
                modelsDirectory,
                payloadProgress: reporter.PayloadProgress(),
                cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // Looked for before the name is parsed as a model reference, because a profile name is
        // what the caller typed and the reference is what it stands for. A document that exists
        // and does not parse stops the run rather than falling through to "no such model", which
        // would be a true statement about a file the author is looking at.
        ProfileParseError? unreadable = null;
        var profile = ProfileStore.IsValidName(modelReference)
            ? await context.Profiles
                .ReadAsync(modelReference, error => unreadable = error, cancellationToken)
                .ConfigureAwait(false)
            : null;

        if (unreadable is { } parseFailure)
        {
            reporter.Failure($"profile '{modelReference}' could not be read");
            reporter.Detail(parseFailure.Describe(context.Profiles.GetPath(modelReference)));
            return 1;
        }

        if (!ModelReference.TryParse(profile?.Model ?? modelReference, out var reference))
        {
            reporter.Failure(profile is null
                ? $"'{modelReference}' is not a profile or a valid model reference."
                : $"profile '{profile.Name}' names '{profile.Model}', which is not a valid reference.");
            reporter.Detail("Expected [source:]owner/repository[:quantization], for example");
            reporter.Detail("  hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");
            return 2;
        }

        // A path the account cannot write to is reported before anything is fetched. Discovering it
        // after a multi-gigabyte download, or as a crash loop, is the failure ollama #2147 records.
        if (StorePaths.CheckWritable(context.Paths.Models.Path) is { } problem)
        {
            reporter.Failure($"models directory is not usable: {problem}");
            reporter.Detail(context.Paths.Models.ToString());
            reporter.Detail("change it with: rin config set --models-dir <path>");
            return 1;
        }

        if (StorePaths.CheckNativeSafety(context.Paths.Models.Path) is { } risk)
        {
            reporter.Warning($"models path {risk}");
        }

        Console.WriteLine();

        var prepared = await ModelAcquisition
            .AcquireAsync(
                context,
                reporter,
                reference,
                "run",
                acceptLicense: false,
                cancellationToken)
            .ConfigureAwait(false);

        if (prepared is null)
        {
            return 1;
        }

        var (manifest, _, _, _) = prepared;
        var artifacts = ModelAcquisition.Artifacts(context, manifest);

        if (artifacts.Format == ModelArtifactFormat.AudioCppDirectory)
        {
            reporter.Failure(
                "'rin run' serves chat models; this is a speech-synthesis model. "
                + "Use 'rin speak' for speech synthesis.");
            return 1;
        }

        // The ordered list is command line, then profile, then the backend's default. A profile's
        // options do not force a private worker the way a pinned flag does, because the service
        // resolves the same profile and therefore built its worker the same way — the identity is
        // the name, not a comparison of values, which ADR 0010 refused for good reason.
        var options = ProfileApplication.WithOverrides(
            profile?.Load ?? new ModelLoadOptions(),
            contextLength,
            gpuLayers);
        try
        {
            (artifacts, options) = await DraftModelResolver.ResolveAsync(context.Store, artifacts, options, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception error) when (error is ArgumentException or ModelLoadException)
        {
            reporter.Failure(error.Message);
            return 1;
        }

        if (artifacts.Format == ModelArtifactFormat.OnnxGenAiDirectory
            && OnnxGenAiRuntime.DescribeUnsupportedLoadOptions(options) is { } unsupported)
        {
            reporter.Failure(unsupported);
            return 1;
        }

        var model = new ModelId { Name = reference.ToString(), Digest = manifest.ModelDigest };

        // What the service is asked for, and what it echoes back. A profile is served under its own
        // name, because that name is what carries the settings.
        var servedAs = profile?.Name ?? model.Name;

        var runtimes = context.CreateRuntimes();

        RunPlan plan;
        try
        {
            plan = artifacts.Format == ModelArtifactFormat.OnnxGenAiDirectory
            ? await ShowOnnxPlanAsync(runtimes[artifacts.Format], reporter, artifacts, options, cancellationToken)
                .ConfigureAwait(false)
            : await ShowPlanAsync(
                    (LlamaCppRuntime)runtimes[ModelArtifactFormat.Gguf],
                    reporter,
                    manifest,
                    artifacts,
                    options,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ArgumentException invalid)
        {
            reporter.Failure(invalid.Message);
            return 1;
        }

        if (profile is { } selected)
        {
            reporter.Blank();
            reporter.Section("Profile", Markup.Escape(selected.Name));
            reporter.Note(Markup.Escape(Summarise(selected)));
        }

        // Chosen from the model rather than from the stream: the spinner's whole life is the window
        // before the first event arrives, so a label derived from a ReasoningDelta could only ever
        // be applied after there was nothing left to label.
        var spinnerLabel = ThinkingDisplayPolicy.SpinnerLabel(plan.Capabilities);

        // Looked for only when it could be used. A run that pinned a load option is going to own its
        // worker whatever the answer, so asking would be a round trip whose result is discarded.
        var attachable = local || contextLength is not null || gpuLayers is not null
            ? null
            : await AttachedRun.FindServiceAsync(servedAs, cancellationToken).ConfigureAwait(false);

        try
        {
            var placement = RunPlacementPolicy.Decide(
                local,
                contextLength,
                gpuLayers,
                attachable?.Endpoint,
                serviceHasModel: attachable is not null);

            reporter.Blank();
            reporter.Section("Worker", placement.Target is RunTarget.Attached ? "attached" : "private");
            reporter.Note(Markup.Escape(placement.Explanation));

            if (placement.Target is RunTarget.Attached && attachable is not null)
            {
                await AttachedRun
                    .ShowResidencyAsync(reporter, attachable.Endpoint!, servedAs, cancellationToken)
                    .ConfigureAwait(false);

                Console.WriteLine();

                var chat = await attachable.GetChatClientAsync(servedAs, cancellationToken)
                    .ConfigureAwait(false);

                var attached = AttachedRun.Exchange(chat, thinking, spinnerLabel);
                return prompt is null
                    ? await ChatLoopAsync(attached, cancellationToken).ConfigureAwait(false)
                    : await SinglePromptAsync(attached, prompt, cancellationToken).ConfigureAwait(false);
            }

            return await RunPrivatelyAsync(
                runtimes,
                reporter,
                model,
                artifacts,
                options,
                profile,
                prompt,
                plan.Estimate,
                thinking,
                spinnerLabel,
                cancellationToken)
                .ConfigureAwait(false);
        }
        finally
        {
            if (attachable is not null)
            {
                await attachable.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Says in one line what a profile brings to the run.
    /// </summary>
    /// <remarks>
    /// Printed because the alternative is a conversation shaped by instructions the person having
    /// it cannot see. The prompt itself is not shown — it can be pages — but its presence is.
    /// </remarks>
    private static string Summarise(InferenceProfile profile)
    {
        var parts = new List<string> { profile.Model };

        if (profile.System is { Length: > 0 })
        {
            parts.Add("system prompt");
        }

        if (profile.Messages.Count > 0)
        {
            parts.Add($"{profile.Messages.Count}-message prefix");
        }

        if (profile.Load.ContextLength is { } ctx)
        {
            parts.Add($"ctx {ctx}");
        }

        if (profile.Sampling is not null)
        {
            parts.Add("sampling defaults");
        }

        return string.Join(" · ", parts) + $"  (rin profile show {profile.Name})";
    }

    /// <summary>
    /// Holds the conversation in a worker this process owns and stops.
    /// </summary>
    /// <remarks>
    /// Unchanged from before a service could be attached to, and deliberately so: this is the path
    /// that loads a model for the first time, and the plan, the admission decision and the measured
    /// allocation are most worth showing exactly then.
    /// </remarks>
    private static async Task<int> RunPrivatelyAsync(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        ConsoleReporter reporter,
        ModelId model,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        InferenceProfile? profile,
        string? prompt,
        MemoryEstimate? predicted,
        ThinkingDisplay thinking,
        string spinnerLabel,
        CancellationToken cancellationToken)
    {
        // The scheduler owns the worker's lifetime, and the run holds a lease on it. Even with one
        // model on the command line this is the path that runs: it is what applies the keep-alive,
        // and what retries with one setting reduced when a pinned load does not start. It spans both
        // backends, so an ONNX model routes to the ONNX runtime by its format.
        await using var scheduler = new ModelScheduler(runtimes);

        ModelLease lease;
        var startedAt = DateTimeOffset.UtcNow;
        try
        {
            lease = await scheduler.AcquireAsync(model, artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException ex)
        {
            reporter.Failure(ex.Message);
            if (ex.Error.Detail is { Length: > 0 } detail)
            {
                reporter.Detail(detail);
            }

            return 1;
        }
        catch (Exception ex) when (ex is InvalidOperationException or TimeoutException)
        {
            reporter.Failure(ex.Message);
            return 1;
        }

        using (lease)
        {
            var worker = lease.Worker;
            reporter.Success($"ready in {(DateTimeOffset.UtcNow - startedAt).TotalSeconds:F1}s");

            // Only when the scheduler did something worth knowing about. On a plain load that fits,
            // the line would repeat what the plan above already said.
            if (lease.Plan.Outcome != AdmissionOutcome.Load || !lease.Plan.FitsAfterPlan)
            {
                reporter.Detail(lease.Plan.Explanation);
            }

            // The prediction is only worth as much as its agreement with reality, and the worker has
            // just reported what it really allocated. Showing both is what makes a wrong estimate
            // visible instead of it silently costing throughput.
            var metrics = await worker.CollectMetricsAsync(cancellationToken).ConfigureAwait(false);
            ShowMeasured(reporter, metrics, predicted);

            Console.WriteLine();

            Task<TurnOutcome> exchange(IReadOnlyList<ChatMessage> history, System.Text.StringBuilder? capture, CancellationToken token) =>
                StreamAsync(
                    worker,
                    profile is null
                        ? new InferenceRequest(history)
                        : ProfileApplication.Apply(profile, new InferenceRequest(history)),
                    thinking,
                    spinnerLabel,
                    token,
                    capture);

            return prompt is null
                ? await ChatLoopAsync(exchange, cancellationToken).ConfigureAwait(false)
                : await SinglePromptAsync(exchange, prompt, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Reports what the worker actually allocated, against what was predicted.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The difference is printed rather than hidden. An estimator that is quietly wrong is what
    /// spilled a tenth of a model to the CPU in ollama #17099, and the only way that is ever noticed
    /// is if the two numbers are shown next to each other.
    /// </para>
    /// <para>
    /// <b>Both predicted quantities are named.</b> The measurement is device memory, so the
    /// like-for-like comparison is against the predicted device share — but the plan above printed
    /// the <em>total</em>, and reporting only the share under one unqualified word "predicted" put
    /// two different numbers on screen with nothing to tell them apart. They differ exactly when the
    /// plan predicted a spill, which is also when the share is clamped to the device budget and can
    /// therefore never report more error than the budget is worth: the total is what shows how far
    /// out the estimate really was.
    /// </para>
    /// </remarks>
    private static void ShowMeasured(ConsoleReporter reporter, WorkerMetrics metrics, MemoryEstimate? predicted)
    {
        if (metrics.DeviceMemoryBytes.Count == 0)
        {
            return;
        }

        var measured = metrics.DeviceMemoryBytes.Values.Aggregate(0UL, (sum, bytes) => sum + bytes);

        reporter.Blank();
        reporter.Section("Measured", Predictions(predicted));

        var rows = new List<ConsoleRow>();
        foreach (var (device, bytes) in metrics.DeviceMemoryBytes.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(device)),
                ConsoleCell.Right(ConsoleReporter.Format((long)bytes)),
                ConsoleCell.Left("[grey]held[/]")));
        }

        if (predicted is { DeviceBytes: > 0, IsComplete: true, IsPlacementKnown: true } estimate)
        {
            // Stated as a signed difference rather than as two numbers to subtract. An estimator
            // that is quietly wrong is what spilled a tenth of a model to the CPU in ollama #17099,
            // and it is only ever noticed if the gap is put in front of the reader.
            var over = measured > estimate.DeviceBytes;
            var difference = over ? measured - estimate.DeviceBytes : estimate.DeviceBytes - measured;
            var share = difference * 100.0 / estimate.DeviceBytes;

            // A prediction within a tenth is agreement; naming it as a discrepancy would train the
            // reader to ignore the line that matters when it is genuinely wrong.
            var colour = share < 10 ? "grey" : "yellow";
            var against = estimate.FitsFullyOnDevices ? "predicted" : "predicted on device";
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left("[bold]difference[/]"),
                ConsoleCell.Right($"[{colour}]{(over ? "+" : "-")}{ConsoleReporter.Format((long)difference)}[/]"),
                ConsoleCell.Left($"[grey]{share:F0}% {(over ? "more" : "less")} than {against}[/]")));
        }

        reporter.Columns(rows);
    }

    /// <summary>
    /// Names what was predicted, distinguishing the total from the share expected on device.
    /// </summary>
    /// <param name="predicted">The prediction, or null when none could be made.</param>
    /// <returns>The heading's metadata, or null when there is nothing to report.</returns>
    private static string? Predictions(MemoryEstimate? predicted) => predicted switch
    {
        null or { DeviceBytes: 0 } or { IsPlacementKnown: false } => null,
        { IsComplete: false } floor => $"lower bound {ConsoleReporter.Format((long)floor.TotalBytes)}",
        { FitsFullyOnDevices: true, HostProjectorBytes: 0 } fits => $"predicted {ConsoleReporter.Format((long)fits.TotalBytes)}",
        var split => $"predicted {ConsoleReporter.Format((long)split.TotalBytes)} total, "
            + $"{ConsoleReporter.Format((long)split.DeviceBytes)} of it on device",
    };

    /// <summary>
    /// Shows what the load is predicted to cost, and what would fit when it does not.
    /// </summary>
    /// <remarks>
    /// The plan is shown but never enforced. `llama-server` fits unset parameters itself and its
    /// view is better informed than ours, so refusing to launch on our own prediction would block a
    /// load that would have worked. Advice, not a gate.
    /// </remarks>
    /// <returns>The prediction and the model's declared capabilities.</returns>
    /// <summary>
    /// Shows an ONNX Runtime GenAI model's plan as a documented lower bound.
    /// </summary>
    /// <remarks>
    /// The ONNX estimate is incomplete (the compute working set is not priced), so this prints a
    /// floor and no fits / does-not-fit verdict — the run proceeds and the worker places what it can.
    /// The failure colour is never spent on a prediction the run does not enforce.
    /// </remarks>
    private static async Task<RunPlan> ShowOnnxPlanAsync(
        IInferenceRuntime runtime,
        ConsoleReporter reporter,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        var glyphs = reporter.Glyphs;

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or FileNotFoundException or DirectoryNotFoundException)
        {
            reporter.Blank();
            reporter.Section("Plan", null);
            reporter.Rich($"[yellow]{glyphs.Warn}[/] [grey]not predictable: {Markup.Escape(ex.Message)}[/]");
            return new RunPlan(null, ModelCapabilities.None);
        }

        var hardware = await runtime.ProbeModelHardwareAsync(artifacts, cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");
        var estimate = runtime.EstimateMemory(info, options, hardware);

        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;
        var context = options.ContextLength is > 0 ? options.ContextLength.Value : info.TrainedContextLength;

        reporter.Blank();
        reporter.Section("Plan (lower bound)", $"onnx runtime genai {glyphs.Separator} "
            + $"{Markup.Escape(info.Architecture)} {glyphs.Separator} {MemoryView.Layers(info)} "
            + $"{glyphs.Separator} ctx {context}");
        MemoryView.Write(reporter, estimate, capacity, device is null ? "host memory" : $"free on {device.Id}");

        reporter.Blank();
        reporter.Rich($"[grey]{glyphs.Warn} lower bound only: the ONNX compute working set is not "
            + "priced, so no fit verdict is claimed; the worker places what it can.[/]");
        return new RunPlan(estimate, info.Capabilities);
    }

    private static async Task<RunPlan> ShowPlanAsync(
        LlamaCppRuntime runtime,
        ConsoleReporter reporter,
        ModelManifest manifest,
        ModelArtifacts artifacts,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        var glyphs = reporter.Glyphs;

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is GgufFormatException or IOException)
        {
            // A model this reader cannot describe can still be one the worker loads, so this
            // degrades to the size we do know rather than failing the run. No capabilities either,
            // which the spinner reads as "generating" — the honest word for a model nothing here
            // could ask about.
            reporter.Blank();
            reporter.Section("Plan", ConsoleReporter.Format(manifest.TotalSizeBytes));
            reporter.Rich($"[yellow]{glyphs.Warn}[/] [grey]not predictable: {Markup.Escape(ex.Message)}[/]");
            return new RunPlan(null, ModelCapabilities.None);
        }

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");

        // An accelerator that is present and about to go unused costs an order of magnitude and is
        // otherwise indistinguishable from the machine being slow — ollama #14258 and #15918. The
        // daemon logs it; an interactive run has no log the reader is watching, and this is exactly
        // the person who needs to know.
        if (hardware.Devices.Count == 0
            && Runtime.LlamaCpp.AcceleratorProbe.Detect() is { Count: > 0 } accelerators)
        {
            reporter.Detail($"{string.Join(", ", accelerators)} detected but unusable by this "
                + "backend · rin backend ls");
        }

        var plan = ModelFitPlanner.Plan(runtime, info, options, hardware);
        var device = hardware.Devices.Count > 0 ? hardware.Devices[0] : null;
        var capacity = device?.FreeMemoryBytes ?? hardware.FreeSystemMemoryBytes;
        if (!plan.Estimate.IsComplete || !plan.Estimate.IsPlacementKnown)
        {
            reporter.Blank();
            reporter.Section("Memory lower bound", Markup.Escape(info.Architecture));
            reporter.Note("The backend cannot predict the full footprint of these options. No fit verdict or eviction is based on this estimate.");
            if (options.MoeExpertCache is { } cache)
            {
                var budget = cache.AutoFit
                    ? (cache.CacheMiB is { } fitMiB ? $"auto-fit ({fitMiB} MiB)" : "auto-fit")
                    : $"{cache.CacheMiB} MiB";
                reporter.Note($"MoE GPU cache budget: {budget}. The worker reports its actual allocation after loading.");
            }
            MemoryView.Write(reporter, plan.Estimate, capacity, "known allocations only");
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        var context = LlamaCppMemoryEstimator.ResolveContextLength(info, options);

        reporter.Blank();
        reporter.Section("Plan", $"{Markup.Escape(info.Architecture)} {glyphs.Separator} "
            + $"{MemoryView.Layers(info)} {glyphs.Separator} ctx {context}");

        // The same picture rin fit draws, from the same estimate. A user who priced this model
        // before running it should recognise it rather than have to re-read it.
        MemoryView.Write(reporter, plan.Estimate, capacity,
            device is null ? "host memory" : $"free on {device.Id}");

        reporter.Blank();
        if (plan.Fits)
        {
            reporter.Success($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers on device");
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        reporter.Warning($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers fit on device, "
            + $"{ConsoleReporter.Format((long)plan.Estimate.SpilledHostBytes)} spills to host memory");

        if (plan.Remedies.Count == 0)
        {
            return new RunPlan(plan.Estimate, info.Capabilities);
        }

        reporter.Blank();
        reporter.Section("What you can do", null);
        reporter.Columns(
        [
            .. plan.Remedies.Select(remedy => ConsoleRow.Of(
                ConsoleCell.Left($"[blue]{Markup.Escape(remedy.Summary)}[/]"),
                ConsoleCell.Right(ConsoleReporter.Format((long)remedy.Estimate.DeviceBytes)),
                ConsoleCell.Left($"[grey]{Markup.Escape(remedy.Cost)}[/]"))),
        ]);

        return new RunPlan(plan.Estimate, info.Capabilities);
    }

    /// <summary>
    /// Answers one prompt and leaves.
    /// </summary>
    /// <remarks>
    /// No session summary here. This is not a conversation — there is nothing to accumulate over —
    /// and the answer is routinely the input to something else, where a summary appended to it is
    /// decoration in a file being read as content.
    /// </remarks>
    private static async Task<int> SinglePromptAsync(
        ChatExchange exchange,
        string prompt,
        CancellationToken cancellationToken)
    {
        var outcome = await exchange(
            [ChatMessage.FromText(ChatRole.User, prompt)],
            null,
            cancellationToken).ConfigureAwait(false);

        Console.WriteLine();
        return outcome.Failed ? 1 : 0;
    }

    /// <summary>
    /// Reads, sends and prints turns until the user leaves.
    /// </summary>
    /// <remarks>
    /// <para>
    /// One loop for both placements. Only the exchange differs — whether a turn goes to a worker
    /// this process owns or to a service that owns it — and keeping the loop single is what stops
    /// the two paths growing different histories, different exit words or different failure
    /// handling.
    /// </para>
    /// <para>
    /// <b>The summary is printed on the way out, whichever way that is.</b> Leaving with
    /// <c>/exit</c>, closing standard input and interrupting with Ctrl+C all end the conversation,
    /// and only the first would reach a summary written after the loop: cancellation surfaces as an
    /// exception from the exchange and would otherwise unwind past every remaining statement to the
    /// process exit code. That is llama.cpp
    /// <see href="https://github.com/ggml-org/llama.cpp/issues/1021">#1021</see> — the run's
    /// statistics simply never appearing for the users who stop it — so the exception is caught here
    /// and becomes the loop's last turn rather than its disappearance.
    /// </para>
    /// </remarks>
    private static async Task<int> ChatLoopAsync(ChatExchange exchange, CancellationToken cancellationToken)
    {
        var history = new List<ChatMessage>();
        var interactive = !Console.IsOutputRedirected;
        var console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(Console.Out),
            Ansi = interactive ? AnsiSupport.Detect : AnsiSupport.No,
            ColorSystem = ColorSystemSupport.Detect,
        });

        var glyphs = ConsoleLayout.GlyphsFor(console);

        // Colour is emphasis, never meaning: a terminal that shows none still gets three marks.
        var prompt = ConsoleLayout.PromptMarkup(
            glyphs,
            colour: interactive && console.Profile.Capabilities.ColorSystem != ColorSystem.NoColors);

        var session = SessionUsage.Empty;

        while (!cancellationToken.IsCancellationRequested)
        {
            // The prompt is the one place the two halves of a turn meet, so it carries the spacing
            // for both: nothing above it, because the answer already ended with a blank line, and
            // a blank line below it so the question and the answer are not run together. The loop
            // used to write two blank lines after an answer and none before it, which is tight
            // where a reader needs the separation and loose where they do not.
            // The trailing space is what a terminal prompt needs and what a redirected transcript
            // must not have: this repository's own rule is that piped output carries no trailing
            // whitespace, and a prompt is the one line that would otherwise always break it.
            console.Markup(interactive ? prompt + " " : prompt);
            var line = Console.ReadLine();

            if (line is null)
            {
                // Ctrl+C or a closed standard input while the prompt was on screen, so the cursor
                // is sitting after it. Without this the summary is printed onto the prompt line —
                // found by running the command through a real terminal, where it read
                // "❯❯❯   Session".
                Console.WriteLine();
                break;
            }

            if (line is "/exit" or "/quit")
            {
                break;
            }

            if (line.Length == 0)
            {
                continue;
            }

            Console.WriteLine();

            history.Add(ChatMessage.FromText(ChatRole.User, line));

            var reply = new System.Text.StringBuilder();

            TurnOutcome outcome;
            try
            {
                outcome = await exchange(history, reply, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // The turn really happened and really cost something; what it cost arrives on a
                // trailing frame that a cancelled stream never delivers. Recorded as a turn with no
                // counts so the summary can say the total is short, rather than silently omitted.
                outcome = TurnOutcome.Broken;
            }

            session = session.Add(outcome.Usage);

            Console.WriteLine();

            if (outcome.Failed)
            {
                // Dropping the failed turn keeps the history consistent with what the model saw.
                history.RemoveAt(history.Count - 1);
                continue;
            }

            history.Add(ChatMessage.FromText(ChatRole.Assistant, reply.ToString()));
        }

        SessionUsageView.Write(new ConsoleReporter(Console.Out, interactive), session, interactive);

        return 0;
    }

    /// <summary>
    /// Streams one turn from a worker this process owns.
    /// </summary>
    /// <param name="worker">The worker holding the model.</param>
    /// <param name="request">The turn to send.</param>
    /// <param name="thinking">What to do with the model's reasoning.</param>
    /// <param name="spinnerLabel">What the spinner says while nothing has arrived.</param>
    /// <param name="cancellationToken">Cancels generation.</param>
    /// <param name="capture">Collects the answer text for the history.</param>
    /// <returns>What the turn cost, and whether it should be dropped.</returns>
    /// <remarks>
    /// Internal rather than private so the mapping from canonical events to a turn's cost can be
    /// asserted against a scripted worker. This switch is where a case that silently discards its
    /// payload hides — the model's reasoning reached this method and stopped for exactly that
    /// reason — and the counts were reaching it and stopping in the same way.
    /// </remarks>
    internal static async Task<TurnOutcome> StreamAsync(
        IInferenceWorker worker,
        InferenceRequest request,
        ThinkingDisplay thinking,
        string spinnerLabel,
        CancellationToken cancellationToken,
        System.Text.StringBuilder? capture = null)
    {
        using var writer = AnswerWriter.ForConsole(thinking, spinnerLabel);
        writer.Begin();

        InferenceUsage? usage = null;

        try
        {
            await foreach (var evt in worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                switch (evt)
                {
                    case InferenceEvent.ReasoningDelta reasoning:
                        // The payload was previously discarded here, by a case with no variable at
                        // all, so the model's reasoning reached the CLI and stopped. It is a
                        // separate channel from the answer and is never added to the capture: the
                        // history holds what the assistant said, not what it thought.
                        writer.Reasoning(reasoning.Text);
                        break;

                    case InferenceEvent.TextDelta delta:
                        writer.Text(delta.Text);

                        // The capture is always the raw Markdown, never the rendering: it becomes
                        // the assistant's turn in the history, and the model has to be shown what
                        // it wrote.
                        capture?.Append(delta.Text);
                        break;

                    case InferenceEvent.ToolCallStarted started:
                        writer.Tool(started.ToolName);
                        break;

                    // Both carry the same counts — the standalone event is emitted first and the
                    // terminal one repeats it — so the last of them to arrive wins rather than
                    // being added twice. Neither was read here at all before, which left the whole
                    // measurement reaching the command line and stopping.
                    case InferenceEvent.UsageReported reported:
                        usage = reported.Usage;
                        break;

                    case InferenceEvent.Completed completed:
                        usage = completed.Usage ?? usage;
                        break;

                    case InferenceEvent.Failed failure:
                        writer.Complete();
                        Console.WriteLine($"  x {failure.Error.Kind}: {failure.Error.Message}");

                        // The backend's own explanation, not just the classification. Dropping it
                        // is the defect the pitfalls file records against the server's error
                        // writer: a caller was told "'…' failed to start." while the worker had
                        // already said which release asset was missing.
                        if (failure.Error.Detail is { Length: > 0 } detail)
                        {
                            Console.WriteLine($"    {detail}");
                        }

                        return TurnOutcome.Broken;
                }
            }
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            // The worker died part-way through its answer, so the connection carrying the stream is
            // severed rather than closed. Nothing turns that into a canonical event, and left
            // uncaught it escapes the chat loop as an unhandled exception — a stack trace instead
            // of an answer, and a fourth way out of a conversation that skips everything printed on
            // the way. The attached path has always ended the turn rather than the session here;
            // this is the same conversation to the person having it.
            writer.Complete();
            Console.WriteLine($"  x the worker stopped answering: {failure.Message}");
            return TurnOutcome.Broken;
        }

        writer.Complete();

        return TurnOutcome.Answered(usage);
    }
}
