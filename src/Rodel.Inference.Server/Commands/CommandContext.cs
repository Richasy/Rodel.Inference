using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>Shared services and paths the commands operate on.</summary>
internal sealed class CommandContext : IDisposable
{
    private readonly HttpClient _http;

    public CommandContext(string? rootPath = null)
    {
        RootPath = rootPath ?? DefaultRootPath();

        _http = new HttpClient();
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");
        _http.Timeout = TimeSpan.FromMinutes(30);

        Store = new ModelStore(Path.Combine(RootPath, "models"));
        Sources = [new HuggingFaceSource(_http), new ModelScopeSource(_http)];
        Resolver = new ModelResolver(Sources);
        Downloader = new ModelDownloader(_http, Store.Blobs);
        Payloads = new LlamaCppPayloadStore(_http, Path.Combine(RootPath, "runtimes", "llama"));
    }

    public string RootPath { get; }

    public ModelStore Store { get; }

    public IReadOnlyList<IModelSource> Sources { get; }

    public ModelResolver Resolver { get; }

    public ModelDownloader Downloader { get; }

    public LlamaCppPayloadStore Payloads { get; }

    /// <summary>
    /// The default store location.
    /// </summary>
    /// <remarks>
    /// Local application data rather than the user profile root: these are caches measured in
    /// gigabytes, and on Windows the roaming profile must not carry them across machines.
    /// </remarks>
    public static string DefaultRootPath() =>
        Environment.GetEnvironmentVariable("RODEL_INFERENCE_HOME")
        ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Rodel.Inference");

    public void Dispose() => _http.Dispose();
}
