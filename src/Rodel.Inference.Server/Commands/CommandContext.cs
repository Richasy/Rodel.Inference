using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Server;

/// <summary>Shared services and paths the commands operate on.</summary>
internal sealed class CommandContext : IDisposable
{
    private readonly HttpClient _http;

    private CommandContext(StorePaths paths, ResolvedRegistry huggingFace, ResolvedRegistry modelIndex)
    {
        Paths = paths;
        HuggingFace = huggingFace;
        ModelIndexEndpoint = modelIndex;

        // Plain, on purpose. A plain client already follows the Windows system proxy, HTTPS_PROXY
        // and NO_PROXY; configuring one here would duplicate the framework and give one question
        // two answers.
        _http = new HttpClient();
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");
        _http.Timeout = TimeSpan.FromMinutes(30);

        Store = new ModelStore(paths.Models.Path);
        Sources = [new HuggingFaceSource(_http, huggingFace.Endpoint), new ModelScopeSource(_http)];
        Downloader = new ModelDownloader(_http, Store.Blobs);
        Payloads = new LlamaCppPayloadStore(_http, paths.LlamaCppPayloads);
        OnnxPayloads = new OnnxPayloadStore(_http, paths.OnnxPayloads);
        Index = new ModelIndexCache(_http, modelIndex.Endpoint, paths.Runtimes.Path);
    }

    public StorePaths Paths { get; }

    /// <summary>Where Hugging Face is reached, and what decided it.</summary>
    public ResolvedRegistry HuggingFace { get; }

    /// <summary>Where the model index is fetched from, and what decided it.</summary>
    public ResolvedRegistry ModelIndexEndpoint { get; }

    public ModelStore Store { get; }

    public IReadOnlyList<IModelSource> Sources { get; }

    public ModelDownloader Downloader { get; }

    public LlamaCppPayloadStore Payloads { get; }

    /// <summary>Where ONNX Runtime payloads are installed.</summary>
    /// <remarks>
    /// The same directory as the llama.cpp payloads. Two backends' native payloads are the same
    /// kind of thing, they are governed by the same integrity rules, and a second configurable
    /// location would be a second answer to a question that already has one.
    /// </remarks>
    public OnnxPayloadStore OnnxPayloads { get; }

    /// <summary>The model index, cached on disk and refreshed when it expires.</summary>
    public ModelIndexCache Index { get; }

    /// <summary>
    /// The shared client, for callers that need to fetch something the services here do not cover.
    /// </summary>
    /// <remarks>
    /// Plain, like every other client that leaves this machine: it already follows the Windows
    /// system proxy, <c>HTTPS_PROXY</c> and <c>NO_PROXY</c>.
    /// </remarks>
    public HttpClient Http => _http;

    /// <summary>
    /// Resolves a reference, consulting the index only when the reference needs it.
    /// </summary>
    /// <remarks>
    /// A qualified reference never touches the index, so a registry outage or a firewall cannot
    /// stop a user who named a repository directly. An alias does need it, and the refresh there is
    /// interval-guarded and non-fatal: a failure falls back to the cached copy and then to the
    /// snapshot built into this release.
    /// </remarks>
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, and the index state when one was consulted.</returns>
    public async Task<(ModelResolution? Resolution, IndexState? Index)> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (reference.IsQualified)
        {
            var direct = new ModelResolver(Sources);
            return (await direct.ResolveAsync(reference, cancellationToken).ConfigureAwait(false), null);
        }

        var state = await Index.GetAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        var resolver = new ModelResolver(Sources, state.Index);

        return (await resolver.ResolveAsync(reference, cancellationToken).ConfigureAwait(false), state);
    }

    /// <summary>
    /// Creates a context with paths resolved from every configured source.
    /// </summary>
    /// <param name="modelsOverride">A command-line models path, if given.</param>
    /// <param name="runtimesOverride">A command-line runtimes path, if given.</param>
    /// <param name="cancellationToken">Cancels reading the configuration file.</param>
    /// <returns>The context.</returns>
    public static async ValueTask<CommandContext> CreateAsync(
        string? modelsOverride = null,
        string? runtimesOverride = null,
        CancellationToken cancellationToken = default)
    {
        var configuration = await StorePaths
            .LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        return new CommandContext(
            StorePaths.Resolve(modelsOverride, runtimesOverride, configuration),
            RegistryEndpoints.HuggingFace(configuration),
            RegistryEndpoints.ModelIndex(configuration));
    }

    public void Dispose() => _http.Dispose();
}
