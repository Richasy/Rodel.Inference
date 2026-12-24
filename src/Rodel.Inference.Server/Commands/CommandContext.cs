// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

using Rodel.Inference.Core;
using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Server;

/// <summary>Shared services and paths the commands operate on.</summary>
internal sealed class CommandContext : IDisposable
{
    private CommandContext(
        StorePaths paths,
        ResolvedRegistry huggingFace,
        ResolvedRegistry modelIndex,
        StoreConfiguration? configuration,
        IProgress<PayloadProgress>? payloadProgress)
    {
        Paths = paths;
        HuggingFace = huggingFace;
        ModelIndexEndpoint = modelIndex;
        PayloadProgress = payloadProgress;

        // Plain, on purpose. A plain client already follows the Windows system proxy, HTTPS_PROXY
        // and NO_PROXY; configuring one here would duplicate the framework and give one question
        // two answers.
        Http = new HttpClient();
        Http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");
        Http.Timeout = TimeSpan.FromMinutes(30);

        Store = new ModelStore(paths.Models.Path);
        Profiles = new ProfileStore(paths.Models.Path);
        Sources = [new HuggingFaceSource(Http, huggingFace.Endpoint), new ModelScopeSource(Http)];
        Downloader = new ModelDownloader(Http, Store.Blobs);
        Payloads = new LlamaCppPayloadStore(Http, paths.LlamaCppPayloads);
        AudioCppPayloads = new AudioCppPayloadStore(Http, paths.AudioCppPayloads);
        OnnxPayloads = new OnnxPayloadStore(Http, paths.OnnxPayloads);
        OnnxGenAiPayloads = new OnnxGenAiPayloadStore(Http, paths.OnnxPayloads);
        Index = new ModelIndexCache(Http, modelIndex.Endpoint, paths.Runtimes.Path);

        // Built once and handed to every runtime this process creates. The alternative is each
        // command constructing its own options, which is how the settings came to be honoured
        // nowhere: LlamaCppRuntimeOptions.Build existed, and not one of the five construction sites
        // ever set it.
        Backend = new LlamaCppRuntimeOptions
        {
            PayloadRootPath = paths.LlamaCppPayloads,
            Build = Trimmed(configuration?.LlamaCppBuild),
            LocalPath = Trimmed(configuration?.LlamaCppPath),
            Variant = Trimmed(configuration?.LlamaCppVariant),
            PayloadProgress = payloadProgress,
        };
    }

    /// <summary>Told about a payload transfer, or null when nothing is watching.</summary>
    public IProgress<PayloadProgress>? PayloadProgress { get; }

    /// <summary>Reads a configured value, treating blank as absent.</summary>
    internal static string? Trimmed(string? value) =>
        string.IsNullOrWhiteSpace(value) ? null : value.Trim();

    public StorePaths Paths { get; }

    /// <summary>Where Hugging Face is reached, and what decided it.</summary>
    public ResolvedRegistry HuggingFace { get; }

    /// <summary>Where the model index is fetched from, and what decided it.</summary>
    public ResolvedRegistry ModelIndexEndpoint { get; }

    public ModelStore Store { get; }

    /// <summary>
    /// The profiles on this machine, stored beside the models so the service can read them too.
    /// </summary>
    public ProfileStore Profiles { get; }

    public IReadOnlyList<IModelSource> Sources { get; }

    public ModelDownloader Downloader { get; }

    public LlamaCppPayloadStore Payloads { get; }

    public AudioCppPayloadStore AudioCppPayloads { get; }

    /// <summary>The backend settings every runtime in this process is built from.</summary>
    public LlamaCppRuntimeOptions Backend { get; }

    /// <summary>
    /// Builds the llama.cpp backend runtime, the one that serves GGUF models.
    /// </summary>
    /// <param name="loggerFactory">Where the backend reports worker lifecycle, or null for none.</param>
    /// <returns>The runtime.</returns>
    public LlamaCppRuntime CreateLlamaRuntime(ILoggerFactory? loggerFactory = null) =>
        new(Payloads, Backend, logger: loggerFactory?.CreateLogger("Rodel.Inference.Backend"));

    /// <summary>
    /// Builds the ONNX Runtime GenAI backend runtime, the one that serves ONNX model directories.
    /// </summary>
    /// <param name="loggerFactory">Where the backend reports worker lifecycle, or null for none.</param>
    /// <returns>The runtime.</returns>
    /// <remarks>
    /// The worker is the standalone <c>rin-onnx-worker</c> when it is beside this executable, and a
    /// self-relaunch of <c>rin.exe</c> otherwise — a fall-back only this executable is allowed,
    /// because its <c>Program</c> routes the worker switch. An Embedded consumer resolves the worker
    /// differently, and never self-hosts.
    /// </remarks>
    public OnnxGenAiRuntime CreateOnnxRuntime(ILoggerFactory? loggerFactory = null) =>
        new(
            OnnxGenAiPayloads,
            new OnnxGenAiRuntimeOptions
            {
                Launch = OnnxGenAiWorkerLocator.Resolve(allowSelfHost: true),
                PayloadProgress = PayloadProgress,
            },
            loggerFactory?.CreateLogger("Rodel.Inference.OnnxBackend"));

    /// <summary>Builds the audio.cpp speech-synthesis backend runtime.</summary>
    public AudioCppRuntime CreateAudioCppRuntime(ILoggerFactory? loggerFactory = null) =>
        new(
            AudioCppPayloads,
            new AudioCppRuntimeOptions { PayloadProgress = PayloadProgress },
            loggerFactory?.CreateLogger("Rodel.Inference.AudioBackend"));

    /// <summary>
    /// Builds the backend runtime registry: one runtime per on-disk format, from one source of truth.
    /// </summary>
    /// <param name="loggerFactory">Where the backends report worker lifecycle, or null for none.</param>
    /// <returns>The registry, to hand to a <see cref="ModelScheduler"/>.</returns>
    public IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> CreateRuntimes(
        ILoggerFactory? loggerFactory = null) =>
        new Dictionary<ModelArtifactFormat, IInferenceRuntime>
        {
            [ModelArtifactFormat.Gguf] = CreateLlamaRuntime(loggerFactory),
            [ModelArtifactFormat.OnnxGenAiDirectory] = CreateOnnxRuntime(loggerFactory),
            [ModelArtifactFormat.AudioCppDirectory] = CreateAudioCppRuntime(loggerFactory),
        };

    /// <summary>
    /// Selects the backend runtime that serves a resolved artifact set.
    /// </summary>
    /// <param name="runtimes">The registry from <see cref="CreateRuntimes"/>.</param>
    /// <param name="format">The artifacts' format.</param>
    /// <returns>The runtime for that format.</returns>
    public static IInferenceRuntime SelectRuntime(
        IReadOnlyDictionary<ModelArtifactFormat, IInferenceRuntime> runtimes,
        ModelArtifactFormat format)
    {
        ArgumentNullException.ThrowIfNull(runtimes);
        return runtimes[format];
    }

    /// <summary>Where ONNX Runtime payloads are installed.</summary>
    /// <remarks>
    /// The same directory as the llama.cpp payloads. Two backends' native payloads are the same
    /// kind of thing, they are governed by the same integrity rules, and a second configurable
    /// location would be a second answer to a question that already has one.
    /// </remarks>
    public OnnxPayloadStore OnnxPayloads { get; }

    /// <summary>Where ONNX Runtime GenAI composite payload tuples are installed.</summary>
    /// <remarks>
    /// Shares the ONNX runtimes root with <see cref="OnnxPayloads"/> but installs under a distinct
    /// <c>onnxgenai-</c> prefix, so the two do not disturb each other and <c>rin probe --install</c>
    /// is unaffected.
    /// </remarks>
    public OnnxGenAiPayloadStore OnnxGenAiPayloads { get; }

    /// <summary>The model index, cached on disk and refreshed when it expires.</summary>
    public ModelIndexCache Index { get; }

    /// <summary>
    /// The shared client, for callers that need to fetch something the services here do not cover.
    /// </summary>
    /// <remarks>
    /// Plain, like every other client that leaves this machine: it already follows the Windows
    /// system proxy, <c>HTTPS_PROXY</c> and <c>NO_PROXY</c>.
    /// </remarks>
    public HttpClient Http { get; }

    /// <summary>
    /// Resolves a qualified reference against the registries.
    /// </summary>
    /// <remarks>
    /// The index is not consulted, and cannot be: resolution takes a qualified reference only, so a
    /// registry outage, a stale crawl or a firewall cannot stop a user who named a repository. Short
    /// names are refused by the command layer, which has an index to name alternatives from.
    /// </remarks>
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, or null when no registry has the repository.</returns>
    public async Task<ModelResolution?> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        var resolver = new ModelResolver(Sources);
        return await resolver.ResolveAsync(reference, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Creates a context with paths resolved from every configured source.
    /// </summary>
    /// <param name="modelsOverride">A command-line models path, if given.</param>
    /// <param name="runtimesOverride">A command-line runtimes path, if given.</param>
    /// <param name="payloadProgress">
    /// Told about a backend transfer as it proceeds. A foreground command passes a console; the
    /// daemon passes nothing, because a service has nobody to draw a bar for.
    /// </param>
    /// <param name="cancellationToken">Cancels reading the configuration file.</param>
    /// <returns>The context.</returns>
    public static async ValueTask<CommandContext> CreateAsync(
        string? modelsOverride = null,
        string? runtimesOverride = null,
        IProgress<PayloadProgress>? payloadProgress = null,
        CancellationToken cancellationToken = default)
    {
        var configuration = await StorePaths
            .LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        return new CommandContext(
            StorePaths.Resolve(modelsOverride, runtimesOverride, configuration),
            RegistryEndpoints.HuggingFace(configuration),
            RegistryEndpoints.ModelIndex(configuration),
            configuration,
            payloadProgress);
    }

    public void Dispose() => Http.Dispose();
}
