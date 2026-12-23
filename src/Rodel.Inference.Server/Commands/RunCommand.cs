// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.Onnx;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Injectable seams allowing headless tests to verify <see cref="RunCommand"/> placement ordering
/// without live downloads, global environment mutation, or native worker launches.
/// </summary>
internal sealed class RunCommandEnvironment
{
    public required TextWriter Output { get; init; }

    public required bool Interactive { get; init; }

    public required Func<string, CancellationToken, Task<AttachedDiscovery>> DiscoverServiceAsync { get; init; }

    public required Func<ConsoleReporter, Uri, string, string?, CancellationToken, Task> ShowResidencyAsync { get; init; }

    public required Func<string, string?> CheckWritable { get; init; }

    public required Func<CommandContext, ConsoleReporter, ModelReference, CancellationToken, Task<AcquiredModel?>> AcquireModelAsync { get; init; }

    public required Func<CommandContext, IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime>> CreateRuntimes { get; init; }

    public required Func<string?> GetApiKey { get; init; }

    public static RunCommandEnvironment CreateDefault() => new()
    {
        Output = Console.Out,
        Interactive = !Console.IsOutputRedirected,
        DiscoverServiceAsync = (servedAs, token) =>
            AttachedRun.DiscoverAsync(servedAs, options: null, token),
        ShowResidencyAsync = (reporter, endpoint, model, apiKey, token) =>
            AttachedRun.ShowResidencyAsync(reporter, endpoint, model, apiKey, token),
        CheckWritable = StorePaths.CheckWritable,
        AcquireModelAsync = (context, reporter, reference, token) =>
            ModelAcquisition.AcquireAsync(
                context,
                reporter,
                reference,
                "run",
                acceptLicense: false,
                token),
        CreateRuntimes = context => context.CreateRuntimes(),
        GetApiKey = () => CommandContext.Trimmed(
            Environment.GetEnvironmentVariable(InferenceEngineOptions.ApiKeyVariable)),
    };
}

/// <summary>
/// Prepares a model and holds a conversation with it.
/// </summary>
/// <remarks>
/// Explicit placement constraints and service discovery run before any local acquisition,
/// writable-store check or hardware probe so attaching to a running service performs zero local
/// downloads and creates zero local workers.
/// </remarks>
internal static partial class RunCommand
{
    public static Task<int> ExecuteAsync(
        string modelReference,
        int? contextLength,
        int? gpuLayers,
        string? prompt,
        bool local,
        ThinkingDisplay thinking,
        string? modelsDirectory,
        CancellationToken cancellationToken) =>
        ExecuteCoreAsync(
            modelReference,
            contextLength,
            gpuLayers,
            prompt,
            local,
            thinking,
            modelsDirectory,
            RunCommandEnvironment.CreateDefault(),
            cancellationToken);

    internal static async Task<int> ExecuteCoreAsync(
        string modelReference,
        int? contextLength,
        int? gpuLayers,
        string? prompt,
        bool local,
        ThinkingDisplay thinking,
        string? modelsDirectory,
        RunCommandEnvironment environment,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(environment);

        var reporter = new ConsoleReporter(environment.Output, environment.Interactive);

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

        // What the service is asked for, and what it echoes back. A profile is served under its own
        // name, because that name is what carries the settings.
        var servedAs = profile?.Name ?? reference.ToString();

        // Resolve explicit placement constraints and discover an eligible service BEFORE any local
        // writable-store check, download or hardware probe. An attached run performs zero local
        // downloads and needs neither a writable store nor a local backend.
        Uri? discoveredEndpoint = null;
        var canAttach = !local && contextLength is null && gpuLayers is null;

        if (canAttach)
        {
            await using var discovery = await environment
                .DiscoverServiceAsync(servedAs, cancellationToken)
                .ConfigureAwait(false);

            if (discovery.Status is AttachedDiscoveryStatus.Failed)
            {
                reporter.Failure(discovery.FailureMessage ?? "Could not attach to the configured service.");
                if (discovery.FailureDetail is { Length: > 0 } detail)
                {
                    reporter.Detail(detail);
                }

                return 1;
            }

            if (discovery.Status is AttachedDiscoveryStatus.Attached)
            {
                return await RunAttachedAsync(
                    context,
                    reporter,
                    environment,
                    reference,
                    servedAs,
                    profile,
                    discovery,
                    prompt,
                    thinking,
                    cancellationToken).ConfigureAwait(false);
            }

            if (discovery.Status is AttachedDiscoveryStatus.ServiceDoesNotServeModel)
            {
                discoveredEndpoint = discovery.Endpoint;
            }
        }

        // A path the account cannot write to is reported before anything is fetched. Discovering it
        // after a multi-gigabyte download, or as a crash loop, is the failure ollama #2147 records.
        if (environment.CheckWritable(context.Paths.Models.Path) is { } problem)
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

        environment.Output.WriteLine();

        var prepared = await environment
            .AcquireModelAsync(context, reporter, reference, cancellationToken)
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
            (artifacts, options) = await DraftModelResolver
                .ResolveAsync(context.Store, artifacts, options, cancellationToken)
                .ConfigureAwait(false);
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
        var runtimes = environment.CreateRuntimes(context);

        RunPlan plan;
        try
        {
            plan = await ShowFormatPlanAsync(
                runtimes,
                reporter,
                manifest,
                artifacts,
                options,
                cancellationToken).ConfigureAwait(false);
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

        var placement = RunPlacementPolicy.Decide(
            local,
            contextLength,
            gpuLayers,
            discoveredEndpoint,
            serviceHasModel: false);

        reporter.Blank();
        reporter.Section("Worker", "private");
        reporter.Note(Markup.Escape(placement.Explanation));

        return await RunPrivatelyAsync(
            runtimes,
            reporter,
            environment.Output,
            environment.Interactive,
            model,
            artifacts,
            options,
            profile,
            prompt,
            plan.Estimate,
            thinking,
            spinnerLabel,
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task<int> RunAttachedAsync(
        CommandContext context,
        ConsoleReporter reporter,
        RunCommandEnvironment environment,
        ModelReference reference,
        string servedAs,
        InferenceProfile? profile,
        AttachedDiscovery discovery,
        string? prompt,
        ThinkingDisplay thinking,
        CancellationToken cancellationToken)
    {
        environment.Output.WriteLine();

        // Still show local fit info when matching artifacts are already present locally, while
        // keeping attached execution free of mandatory local downloads or hardware probes.
        var plan = await TryShowLocalAttachedPlanAsync(
            context,
            reporter,
            reference,
            profile,
            environment.CreateRuntimes,
            cancellationToken).ConfigureAwait(false);

        if (profile is { } selected)
        {
            reporter.Blank();
            reporter.Section("Profile", Markup.Escape(selected.Name));
            reporter.Note(Markup.Escape(Summarise(selected)));
        }

        var spinnerLabel = ThinkingDisplayPolicy.SpinnerLabel(plan.Capabilities);
        var placement = RunPlacementPolicy.Decide(
            local: false,
            contextLength: null,
            gpuLayers: null,
            discovery.Endpoint,
            serviceHasModel: true);

        reporter.Blank();
        reporter.Section("Worker", "attached");
        reporter.Note(Markup.Escape(placement.Explanation));

        await environment
            .ShowResidencyAsync(reporter, discovery.Endpoint!, servedAs, environment.GetApiKey(), cancellationToken)
            .ConfigureAwait(false);

        environment.Output.WriteLine();

        var attached = AttachedRun.Exchange(
            discovery.ChatClient!,
            thinking,
            spinnerLabel,
            environment.Output,
            environment.Interactive);

        return prompt is null
            ? await ChatLoopAsync(attached, environment.Output, environment.Interactive, cancellationToken).ConfigureAwait(false)
            : await SinglePromptAsync(attached, prompt, environment.Output, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Says in one line what a profile brings to the run.
    /// </summary>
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
    private static async Task<int> RunPrivatelyAsync(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        ConsoleReporter reporter,
        TextWriter output,
        bool interactive,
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

            output.WriteLine();

            Task<TurnOutcome> Exchange(
                IReadOnlyList<ChatMessage> history,
                System.Text.StringBuilder? capture,
                CancellationToken token) =>
                StreamCoreAsync(
                    worker,
                    profile is null
                        ? new InferenceRequest(history)
                        : ProfileApplication.Apply(profile, new InferenceRequest(history)),
                    thinking,
                    spinnerLabel,
                    output,
                    interactive,
                    capture,
                    token);

            return prompt is null
                ? await ChatLoopAsync(Exchange, output, interactive, cancellationToken).ConfigureAwait(false)
                : await SinglePromptAsync(Exchange, prompt, output, cancellationToken).ConfigureAwait(false);
        }
    }
}
