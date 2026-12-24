// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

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

        var queryRevision = string.IsNullOrWhiteSpace(model.Data.Revision)
            ? "master"
            : model.Data.Revision;

        using var filesResponse = await _http
            .GetAsync(
                new Uri(
                    _endpoint,
                    $"api/v1/models/{repository}/repo/files?Revision={Uri.EscapeDataString(queryRevision)}&Recursive=true"),
                cancellationToken)
            .ConfigureAwait(false);

        filesResponse.EnsureSuccessStatusCode();

        var listing = await filesResponse.Content
            .ReadFromJsonAsync(RegistryJsonContext.Default.ModelScopeEnvelopeDtoModelScopeFilesDto, cancellationToken)
            .ConfigureAwait(false);

        var files = new List<ModelFile>();
        var committer = listing?.Data?.LatestCommitter;
        var revision = !string.IsNullOrWhiteSpace(committer?.Id)
            ? committer.Id
            : !string.IsNullOrWhiteSpace(committer?.ShortId)
                ? committer.ShortId
                : null;

        foreach (var file in listing?.Data?.Files ?? [])
        {
            if (file.Path is null || string.Equals(file.Type, "tree", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            files.Add(new ModelFile(file.Path, file.Size, Normalize(file.Sha256)));

            // When LatestCommitter carries no commit id, fall back to the first non-empty file revision.
            if (revision is null && !string.IsNullOrWhiteSpace(file.Revision))
            {
                revision = file.Revision;
            }
        }

        var (baseModel, relation) = ReadBaseModel(model.Data);

        return new ModelArtifact(
            Id,
            repository,
            revision ?? queryRevision,
            baseModel,
            relation,
            string.IsNullOrWhiteSpace(model.Data.License) ? null : model.Data.License,
            model.Data.Downloads,
            files);
    }

    /// <inheritdoc />
    public async ValueTask<string?> GetBaseModelAsync(
        string repository,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        using var response = await _http
            .GetAsync(new Uri(_endpoint, $"api/v1/models/{repository}"), cancellationToken)
            .ConfigureAwait(false);

        if (response.StatusCode is HttpStatusCode.NotFound)
        {
            return null;
        }

        response.EnsureSuccessStatusCode();

        var model = await response.Content
            .ReadFromJsonAsync(RegistryJsonContext.Default.ModelScopeEnvelopeDtoModelScopeModelDto, cancellationToken)
            .ConfigureAwait(false);

        return model?.Data is null ? null : ReadBaseModel(model.Data).BaseModel;
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<ModelListing>> ListAsync(
        int limit,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);

        // "DownloadsCount" is the only sort key this endpoint accepts for popularity; "Downloads"
        // and "downloads" are both rejected outright.
        var request = new ModelScopeSearchRequestDto
        {
            PageSize = limit,
            PageNumber = 1,
            Name = "GGUF",
            SortBy = "DownloadsCount",
        };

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

        var listings = new List<ModelListing>();
        foreach (var model in payload?.Data?.Models ?? [])
        {
            if (model.Path is null || model.Name is null)
            {
                continue;
            }

            var (baseModel, relation) = ReadBaseModel(model);
            listings.Add(new ModelListing(
                Id,
                $"{model.Path}/{model.Name}",
                model.Downloads,
                baseModel,
                relation));
        }

        return listings;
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
    public ValueTask<string> ReadTextFileAsync(
        string repository,
        string revision,
        string filePath,
        CancellationToken cancellationToken = default) =>
        ModelSourceFile.ReadTextAsync(
            _http,
            GetDownloadUri(repository, revision, filePath),
            cancellationToken);

    /// <inheritdoc />
    public ValueTask<byte[]?> ReadFilePrefixAsync(
        string repository,
        string revision,
        string filePath,
        int maxBytes = 65_536,
        CancellationToken cancellationToken = default) =>
        ModelSourceFile.ReadPrefixAsync(
            _http,
            GetDownloadUri(repository, revision, filePath),
            maxBytes,
            cancellationToken);

    /// <inheritdoc />
    public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
        RegistryProbe.MeasureAsync(_http, new Uri(_endpoint, "api/v1/models/Qwen/Qwen3.6-27B"), cancellationToken);

    /// <summary>
    /// Reads the declared base model and the relation to it.
    /// </summary>
    /// <remarks>
    /// ModelScope does record the kind of relation, in <c>BaseModelRelation</c>, using the same
    /// vocabulary Hugging Face puts in its tags. The two registries therefore reach the same verdict
    /// for the same repository, which is what ADR 0002 D4 claims and what makes the structural
    /// filter registry-neutral.
    /// </remarks>
    /// <param name="model">The registry's model record.</param>
    /// <returns>The declared base, and how this repository relates to it.</returns>
    private static (string? BaseModel, ModelRelation Relation) ReadBaseModel(ModelScopeModelDto model)
    {
        var declared = model.BaseModel;

        var baseModel = declared.ValueKind switch
        {
            JsonValueKind.String => declared.GetString(),
            JsonValueKind.Array when declared.GetArrayLength() == 1 => declared[0].GetString(),
            _ => null,
        };

        if (string.IsNullOrWhiteSpace(baseModel))
        {
            var declaredMany = declared.ValueKind is JsonValueKind.Array && declared.GetArrayLength() > 1;
            return (null, declaredMany ? ModelRelation.Merge : ModelRelation.None);
        }

        var relation = model.BaseModelRelation switch
        {
            "quantized" => ModelRelation.Quantized,
            "finetune" => ModelRelation.FineTune,
            "adapter" => ModelRelation.Adapter,
            "merge" => ModelRelation.Merge,
            _ => ModelRelation.Unknown,
        };

        return (baseModel, relation);
    }

    private static string? Normalize(string? digest) =>
        string.IsNullOrEmpty(digest) ? null : digest.ToLowerInvariant();
}
