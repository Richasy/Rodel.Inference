using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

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

        reporter.Section("Plan");
        reporter.Detail($"context {contextLength?.ToString() ?? "auto"} · "
            + $"layers {gpuLayers?.ToString() ?? "auto"} · "
            + $"weights {ConsoleReporter.Format(manifest.TotalSizeBytes)}");

        var options = new ModelLoadOptions { ContextLength = contextLength, GpuLayers = gpuLayers };
        var model = new ModelId { Name = reference.ToString(), Digest = manifest.GetModelLayer().Digest };

        var runtime = new LlamaCppRuntime(
            context.Payloads,
            new LlamaCppRuntimeOptions { PayloadRootPath = context.Payloads.GetInstallDirectory(default, "x") });

        reporter.Section("Worker");

        IInferenceWorker worker;
        var startedAt = DateTimeOffset.UtcNow;
        try
        {
            worker = await runtime
                .StartWorkerAsync(model, modelPath, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is InvalidOperationException or TimeoutException)
        {
            reporter.Failure(ex.Message);
            return 1;
        }

        await using (worker.ConfigureAwait(false))
        {
            reporter.Detail($"ready in {(DateTimeOffset.UtcNow - startedAt).TotalSeconds:F1}s");
            Console.WriteLine();

            return prompt is null
                ? await ChatLoopAsync(worker, cancellationToken).ConfigureAwait(false)
                : await SinglePromptAsync(worker, prompt, cancellationToken).ConfigureAwait(false);
        }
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
        try
        {
            resolution = await context.Resolver.ResolveAsync(reference, cancellationToken).ConfigureAwait(false);
        }
        catch (InvalidOperationException ex)
        {
            reporter.Failure(ex.Message);
            return null;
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
        IInferenceWorker worker,
        string prompt,
        CancellationToken cancellationToken)
    {
        var request = new InferenceRequest([ChatMessage.FromText(ChatRole.User, prompt)]);
        var failed = await StreamAsync(worker, request, cancellationToken).ConfigureAwait(false);
        Console.WriteLine();
        return failed ? 1 : 0;
    }

    private static async Task<int> ChatLoopAsync(IInferenceWorker worker, CancellationToken cancellationToken)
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
            var failed = await StreamAsync(
                worker,
                new InferenceRequest(history),
                cancellationToken,
                reply).ConfigureAwait(false);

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
