using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>Shared services and paths the commands operate on.</summary>
internal sealed class CommandContext : IDisposable
{
    private readonly HttpClient _http;

    private CommandContext(StorePaths paths)
    {
        Paths = paths;

        _http = new HttpClient();
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");
        _http.Timeout = TimeSpan.FromMinutes(30);

        Store = new ModelStore(paths.Models.Path);
        Sources = [new HuggingFaceSource(_http), new ModelScopeSource(_http)];
        Resolver = new ModelResolver(Sources);
        Downloader = new ModelDownloader(_http, Store.Blobs);
        Payloads = new LlamaCppPayloadStore(_http, paths.Runtimes.Path);
    }

    public StorePaths Paths { get; }

    public ModelStore Store { get; }

    public IReadOnlyList<IModelSource> Sources { get; }

    public ModelResolver Resolver { get; }

    public ModelDownloader Downloader { get; }

    public LlamaCppPayloadStore Payloads { get; }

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

        return new CommandContext(StorePaths.Resolve(modelsOverride, runtimesOverride, configuration));
    }

    public void Dispose() => _http.Dispose();
}
