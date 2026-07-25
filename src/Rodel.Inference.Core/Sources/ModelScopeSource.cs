using System.Net;
using System.Net.Http.Json;

namespace Rodel.Inference.Core;

/// <summary>
/// ModelScope, the registry commonly used where Hugging Face is impractical.
/// </summary>
/// <remarks>
/// ModelScope publishes no stability contract for this API — search is <c>PUT /api/v1/models</c>
/// while <c>POST</c> returns 401, which is undocumented. The adapter is therefore deliberately thin
/// and replaceable, and because discovery runs through a CI-built index, an upstream API change
/// breaks one scheduled job rather than every installed client. See ADR 0002 D4.
/// </remarks>
public sealed class ModelScopeSource : IModelSource
{
    private static readonly Uri DefaultEndpoint = new("https://modelscope.cn/");

    private readonly HttpClient _http;
    private readonly Uri _endpoint;

    /// <summary>Creates a source over the given client.</summary>
    /// <param name="http">Client used for all requests.</param>
    /// <param name="endpoint">Registry endpoint; defaults to the public registry.</param>
    public ModelScopeSource(HttpClient http, Uri? endpoint = null)
    {
        ArgumentNullException.ThrowIfNull(http);
        _http = http;
        _endpoint = endpoint ?? DefaultEndpoint;
    }

    /// <inheritdoc />
    public ModelSourceId Id => ModelSourceId.ModelScope;

    /// <inheritdoc />
    public async ValueTask<ModelArtifact?> GetArtifactAsync(
        string repository,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        using var modelResponse = await _http
            .GetAsync(new Uri(_endpoint, $"api/v1/models/{repository}"), cancellationToken)
            .ConfigureAwait(false);

        if (modelResponse.StatusCode is HttpStatusCode.NotFound)
        {
            return null;
        }

        modelResponse.EnsureSuccessStatusCode();

        var model = await modelResponse.Content
            .ReadFromJsonAsync(RegistryJsonContext.Default.ModelScopeEnvelopeDtoModelScopeModelDto, cancellationToken)
            .ConfigureAwait(false);

        if (model?.Data is null)
        {
            return null;
        }

        using var filesResponse = await _http
            .GetAsync(
                new Uri(_endpoint, $"api/v1/models/{repository}/repo/files?Revision=master&Root="),
                cancellationToken)
            .ConfigureAwait(false);

        filesResponse.EnsureSuccessStatusCode();

        var listing = await filesResponse.Content
            .ReadFromJsonAsync(RegistryJsonContext.Default.ModelScopeEnvelopeDtoModelScopeFilesDto, cancellationToken)
            .ConfigureAwait(false);

        var files = new List<ModelFile>();
        var revision = model.Data.Revision;

        foreach (var file in listing?.Data?.Files ?? [])
        {
            if (file.Path is null || string.Equals(file.Type, "tree", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            files.Add(new ModelFile(file.Path, file.Size, Normalize(file.Sha256)));

            // The repository revision is not on the model record, so take it from the file listing,
            // where every entry carries the commit it was published at.
            revision ??= file.Revision;
        }

        var baseModel = string.IsNullOrWhiteSpace(model.Data.BaseModel) ? null : model.Data.BaseModel;

        return new ModelArtifact(
            Id,
            repository,
            revision ?? "master",
            baseModel,
            // ModelScope records the base repository but not the kind of relation. A repository
            // that declares a base and ships GGUF is treated as a quantization; the structural
            // filter's terminal-base and name-extension tests do the real separation.
            baseModel is null ? ModelRelation.None : ModelRelation.Quantized,
            string.IsNullOrWhiteSpace(model.Data.License) ? null : model.Data.License,
            model.Data.Downloads,
            files);
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(
        string query,
        int limit = 20,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(query);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);

        var request = new ModelScopeSearchRequestDto { PageSize = limit, PageNumber = 1, Name = query };

        using var content = JsonContent.Create(request, RegistryJsonContext.Default.ModelScopeSearchRequestDto);
        using var message = new HttpRequestMessage(HttpMethod.Put, new Uri(_endpoint, "api/v1/models"))
        {
            Content = content,
        };

        using var response = await _http.SendAsync(message, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        var payload = await response.Content
            .ReadFromJsonAsync(RegistryJsonContext.Default.ModelScopeEnvelopeDtoModelScopeSearchDataDto, cancellationToken)
            .ConfigureAwait(false);

        var results = new List<ModelSearchResult>();
        foreach (var model in payload?.Data?.Models ?? [])
        {
            if (model.Path is null || model.Name is null)
            {
                continue;
            }

            results.Add(new ModelSearchResult(Id, $"{model.Path}/{model.Name}", model.Downloads));
        }

        return results;
    }

    /// <inheritdoc />
    public Uri GetDownloadUri(string repository, string revision, string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        ArgumentException.ThrowIfNullOrWhiteSpace(revision);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        return new Uri(
            _endpoint,
            $"api/v1/models/{repository}/repo?Revision={Uri.EscapeDataString(revision)}&FilePath={Uri.EscapeDataString(filePath)}");
    }

    /// <inheritdoc />
    public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
        RegistryProbe.MeasureAsync(_http, new Uri(_endpoint, "api/v1/models/Qwen/Qwen3.6-27B"), cancellationToken);

    private static string? Normalize(string? digest) =>
        string.IsNullOrEmpty(digest) ? null : digest.ToLowerInvariant();
}
