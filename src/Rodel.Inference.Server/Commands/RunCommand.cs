using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>Streams one turn, printing it, and reports whether it failed.</summary>
/// <param name="history">The conversation so far, ending with the user's turn.</param>
/// <param name="capture">Collects the answer text so it can be added to the history.</param>
/// <param name="cancellationToken">Cancels generation.</param>
/// <returns>True when the turn failed and should be dropped from the history.</returns>
internal delegate Task<bool> ChatExchange(
    IReadOnlyList<ChatMessage> history,
    System.Text.StringBuilder? capture,
    CancellationToken cancellationToken);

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
        string? modelsDirectory,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            reporter.Failure($"'{modelReference}' is not a valid model reference.");
            reporter.Detail("Expected [source:]owner/repository[:quantization], for example");
            reporter.Detail("  hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");
            return 2;
        }

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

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

        var prepared = await PrepareAsync(context, reporter, reference, cancellationToken).ConfigureAwait(false);
        if (prepared is null)
        {
            return 1;
        }

        var (manifest, modelPath, projectorPath) = prepared.Value;

        var options = new ModelLoadOptions { ContextLength = contextLength, GpuLayers = gpuLayers };
        var model = new ModelId { Name = reference.ToString(), Digest = manifest.GetModelLayer().Digest };

        var runtime = new LlamaCppRuntime(
            context.Payloads,
            new LlamaCppRuntimeOptions { PayloadRootPath = context.Paths.Runtimes.Path });

        var predicted = await ShowPlanAsync(runtime, reporter, manifest, modelPath, options, cancellationToken)
            .ConfigureAwait(false);

        // Looked for only when it could be used. A run that pinned a load option is going to own its
        // worker whatever the answer, so asking would be a round trip whose result is discarded.
        var attachable = local || contextLength is not null || gpuLayers is not null
            ? null
            : await AttachedRun.FindServiceAsync(model.Name, cancellationToken).ConfigureAwait(false);

        try
        {
            var placement = RunPlacementPolicy.Decide(
                local,
                contextLength,
                gpuLayers,
                attachable?.Endpoint,
                serviceHasModel: attachable is not null);

            reporter.Section("Worker");
            reporter.Detail(placement.Explanation);

            if (placement.Target is RunTarget.Attached && attachable is not null)
            {
                await AttachedRun
                    .ShowResidencyAsync(reporter, attachable.Endpoint!, model.Name, cancellationToken)
                    .ConfigureAwait(false);

                Console.WriteLine();

                var chat = await attachable.GetChatClientAsync(model.Name, cancellationToken)
                    .ConfigureAwait(false);

                var attached = AttachedRun.Exchange(chat);
                return prompt is null
                    ? await ChatLoopAsync(attached, cancellationToken).ConfigureAwait(false)
                    : await SinglePromptAsync(attached, prompt, cancellationToken).ConfigureAwait(false);
            }

            return await RunPrivatelyAsync(
                runtime, reporter, model, modelPath, options, prompt, predicted, cancellationToken)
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
    /// Holds the conversation in a worker this process owns and stops.
    /// </summary>
    /// <remarks>
    /// Unchanged from before a service could be attached to, and deliberately so: this is the path
    /// that loads a model for the first time, and the plan, the admission decision and the measured
    /// allocation are most worth showing exactly then.
    /// </remarks>
    private static async Task<int> RunPrivatelyAsync(
        LlamaCppRuntime runtime,
        ConsoleReporter reporter,
        ModelId model,
        string modelPath,
        ModelLoadOptions options,
        string? prompt,
        ulong predicted,
        CancellationToken cancellationToken)
    {
        // The scheduler owns the worker's lifetime, and the run holds a lease on it. Even with one
        // model on the command line this is the path that runs: it is what applies the keep-alive,
        // and what retries with one setting reduced when a pinned load does not start.
        await using var scheduler = new ModelScheduler(runtime);

        ModelLease lease;
        var startedAt = DateTimeOffset.UtcNow;
        try
        {
            lease = await scheduler.AcquireAsync(model, modelPath, options, cancellationToken)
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
            reporter.Detail($"ready in {(DateTimeOffset.UtcNow - startedAt).TotalSeconds:F1}s");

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

            ChatExchange exchange = (history, capture, token) =>
                StreamAsync(worker, new InferenceRequest(history), token, capture);

            return prompt is null
                ? await ChatLoopAsync(exchange, cancellationToken).ConfigureAwait(false)
                : await SinglePromptAsync(exchange, prompt, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Reports what the worker actually allocated, against what was predicted.
    /// </summary>
    /// <remarks>
    /// The difference is printed rather than hidden. An estimator that is quietly wrong is what
    /// spilled a tenth of a model to the CPU in ollama #17099, and the only way that is ever noticed
    /// is if the two numbers are shown next to each other.
    /// </remarks>
    private static void ShowMeasured(ConsoleReporter reporter, WorkerMetrics metrics, ulong predicted)
    {
        if (metrics.DeviceMemoryBytes.Count == 0)
        {
            return;
        }

        var measured = metrics.DeviceMemoryBytes.Values.Aggregate(0UL, (sum, bytes) => sum + bytes);

        foreach (var (device, bytes) in metrics.DeviceMemoryBytes.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            reporter.Detail($"{device} holds {ConsoleReporter.Format((long)bytes)}");
        }

        if (predicted == 0)
        {
            return;
        }

        var difference = measured > predicted ? measured - predicted : predicted - measured;
        var direction = measured > predicted ? "more" : "less";
        reporter.Detail($"predicted {ConsoleReporter.Format((long)predicted)} on device · "
            + $"{ConsoleReporter.Format((long)difference)} {direction} than predicted");
    }

    /// <summary>
    /// Shows what the load is predicted to cost, and what would fit when it does not.
    /// </summary>
    /// <remarks>
    /// The plan is shown but never enforced. `llama-server` fits unset parameters itself and its
    /// view is better informed than ours, so refusing to launch on our own prediction would block a
    /// load that would have worked. Advice, not a gate.
    /// </remarks>
    /// <returns>The device bytes predicted, or zero when no prediction could be made.</returns>
    private static async Task<ulong> ShowPlanAsync(
        LlamaCppRuntime runtime,
        ConsoleReporter reporter,
        ModelManifest manifest,
        string modelPath,
        ModelLoadOptions options,
        CancellationToken cancellationToken)
    {
        reporter.Section("Plan");

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(modelPath, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is GgufFormatException or IOException)
        {
            // A model this reader cannot describe can still be one the worker loads, so this
            // degrades to the size we do know rather than failing the run.
            reporter.Detail($"weights {ConsoleReporter.Format(manifest.TotalSizeBytes)} · "
                + $"not predictable: {ex.Message}");
            return 0;
        }

        var hardware = await runtime.ProbeHardwareAsync(cancellationToken).ConfigureAwait(false)
            ?? new HardwareProfile([], 0, 0, "unknown");

        var plan = ModelFitPlanner.Plan(runtime, info, options, hardware);
        var context = LlamaCppMemoryEstimator.ResolveContextLength(info, options);

        reporter.Detail($"{info.Architecture} · {info.BlockCount} layers · ctx {context}");
        reporter.Detail($"weights {ConsoleReporter.Format((long)plan.Estimate.WeightsBytes)} + "
            + $"KV {ConsoleReporter.Format((long)plan.Estimate.KvCacheBytes)} + "
            + $"compute {ConsoleReporter.Format((long)plan.Estimate.ComputeBufferBytes)} = "
            + $"{ConsoleReporter.Format((long)plan.Estimate.TotalBytes)}");

        if (plan.Fits)
        {
            reporter.Detail($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers on device");
            return plan.Estimate.DeviceBytes;
        }

        reporter.Detail($"{plan.Estimate.GpuLayers}/{info.BlockCount} layers fit on device, "
            + $"{ConsoleReporter.Format((long)plan.Estimate.HostBytes)} spills to host memory");

        if (plan.Remedies.Count == 0)
        {
            return plan.Estimate.DeviceBytes;
        }

        reporter.Section("What you can do");
        foreach (var remedy in plan.Remedies)
        {
            reporter.Detail($"{remedy.Summary,-22} {ConsoleReporter.Format((long)remedy.Estimate.DeviceBytes),9}  "
                + remedy.Cost);
        }

        return plan.Estimate.DeviceBytes;
    }

    private static async Task<(ModelManifest Manifest, string ModelPath, string? ProjectorPath)?> PrepareAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        CancellationToken cancellationToken)
    {
        // A model already in the store needs no network at all, which is what makes the second run
        // instant even offline.
        var stored = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (stored is not null && context.Store.Blobs.Contains(stored.GetModelLayer().Digest))
        {
            reporter.Section("Model");
            reporter.Detail($"{stored.Repository} @ {Short(stored.Revision)} · "
                + $"{stored.Quantization ?? "unknown"} · {ConsoleReporter.Format(stored.TotalSizeBytes)} · "
                + $"{stored.License ?? "licence not declared"}");
            reporter.Detail("already in the store");

            return (
                stored,
                context.Store.Blobs.GetPath(stored.GetModelLayer().Digest),
                stored.ProjectorLayer is { } layer ? context.Store.Blobs.GetPath(layer.Digest) : null);
        }

        reporter.Section("Model");

        ModelResolution? resolution;
        IndexState? index;
        try
        {
            (resolution, index) = await context.ResolveAsync(reference, cancellationToken).ConfigureAwait(false);
        }
        catch (InvalidOperationException ex)
        {
            reporter.Failure(ex.Message);
            return null;
        }

        // Where the short name came from, and how old that answer is. A stale index presented as
        // current is the failure ADR 0002 D3 forbids, and the age is the only thing that
        // distinguishes them.
        if (index is not null)
        {
            reporter.Detail($"index · {index}");
            if (index.Failure is { } failure)
            {
                reporter.Detail($"index refresh failed: {failure}");
            }
        }

        if (resolution is null)
        {
            reporter.Failure($"'{reference}' was not found in any configured registry.");
            return null;
        }

        var artifact = resolution.Artifact;

        // Provenance is shown before anything is downloaded: the immutable revision, what it was
        // quantized from, and the licence, so the user can see what is about to run.
        reporter.Detail($"{artifact.Repository} @ {Short(artifact.Revision)} · {resolution.File.Path}");
        reporter.Detail($"{ConsoleReporter.Format(resolution.File.SizeBytes)} · "
            + $"{artifact.License ?? "licence not declared"} · "
            + $"base {artifact.BaseModel ?? "none declared"}");

        var layers = new List<(ModelLayerRole, ModelFile)> { (ModelLayerRole.Model, resolution.File) };
        if (resolution.Projector is { } projector)
        {
            layers.Add((ModelLayerRole.Projector, projector));
        }

        var progress = new Progress<DownloadProgress>(reporter.Report);

        ModelManifest manifest;
        try
        {
            manifest = await context.Downloader
                .FetchModelAsync(
                    resolution.Source,
                    artifact,
                    layers,
                    reference.Tag ?? InferQuantization(resolution.File.Path),
                    progress,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException or InvalidOperationException)
        {
            reporter.EndProgress();
            reporter.Failure(ex.Message);
            return null;
        }

        reporter.EndProgress();
        reporter.Detail("sha256 verified");

        await context.Store.WriteAsync(reference, manifest, cancellationToken).ConfigureAwait(false);

        return (
            manifest,
            context.Store.Blobs.GetPath(manifest.GetModelLayer().Digest),
            manifest.ProjectorLayer is { } stored2 ? context.Store.Blobs.GetPath(stored2.Digest) : null);
    }

    private static async Task<int> SinglePromptAsync(
        ChatExchange exchange,
        string prompt,
        CancellationToken cancellationToken)
    {
        var failed = await exchange(
            [ChatMessage.FromText(ChatRole.User, prompt)],
            null,
            cancellationToken).ConfigureAwait(false);

        Console.WriteLine();
        return failed ? 1 : 0;
    }

    /// <summary>
    /// Reads, sends and prints turns until the user leaves.
    /// </summary>
    /// <remarks>
    /// One loop for both placements. Only the exchange differs — whether a turn goes to a worker
    /// this process owns or to a service that owns it — and keeping the loop single is what stops
    /// the two paths growing different histories, different exit words or different failure
    /// handling.
    /// </remarks>
    private static async Task<int> ChatLoopAsync(ChatExchange exchange, CancellationToken cancellationToken)
    {
        var history = new List<ChatMessage>();

        while (!cancellationToken.IsCancellationRequested)
        {
            Console.Write(">>> ");
            var line = Console.ReadLine();

            if (line is null || line is "/exit" or "/quit")
            {
                return 0;
            }

            if (line.Length == 0)
            {
                continue;
            }

            history.Add(ChatMessage.FromText(ChatRole.User, line));

            var reply = new System.Text.StringBuilder();
            var failed = await exchange(history, reply, cancellationToken).ConfigureAwait(false);

            Console.WriteLine();
            Console.WriteLine();

            if (failed)
            {
                // Dropping the failed turn keeps the history consistent with what the model saw.
                history.RemoveAt(history.Count - 1);
                continue;
            }

            history.Add(ChatMessage.FromText(ChatRole.Assistant, reply.ToString()));
        }

        return 0;
    }

    private static async Task<bool> StreamAsync(
        IInferenceWorker worker,
        InferenceRequest request,
        CancellationToken cancellationToken,
        System.Text.StringBuilder? capture = null)
    {
        var thinking = false;

        await foreach (var evt in worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
        {
            switch (evt)
            {
                case InferenceEvent.ReasoningDelta:
                    // Reasoning is acknowledged but not printed: it is a separate channel, and
                    // interleaving it with the answer is what the split exists to prevent.
                    if (!thinking)
                    {
                        thinking = true;
                        Console.Write("(thinking) ");
                    }

                    break;

                case InferenceEvent.TextDelta delta:
                    if (thinking)
                    {
                        thinking = false;
                        Console.Write('\r');
                    }

                    Console.Write(delta.Text);
                    capture?.Append(delta.Text);
                    break;

                case InferenceEvent.ToolCallStarted started:
                    Console.Write($"[tool: {started.ToolName}]");
                    break;

                case InferenceEvent.Failed failure:
                    Console.WriteLine();
                    Console.WriteLine($"  x {failure.Error.Kind}: {failure.Error.Message}");
                    return true;
            }
        }

        return false;
    }

    private static string Short(string revision) =>
        revision.Length > 8 ? revision[..8] : revision;

    private static string? InferQuantization(string path)
    {
        var name = Path.GetFileNameWithoutExtension(path);
        var separator = name.LastIndexOf('-');
        return separator > 0 ? name[(separator + 1)..] : null;
    }
}
