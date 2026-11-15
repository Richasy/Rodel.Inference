// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace Rodel.Inference.Core;

/// <summary>The Hugging Face Hub.</summary>
public sealed class HuggingFaceSource : IModelSource
{
    private static readonly Uri DefaultEndpoint = new("https://huggingface.co/");

    private readonly HttpClient _http;
    private readonly Uri _endpoint;

    /// <summary>Creates a source over the given client.</summary>
    /// <param name="http">Client used for all requests.</param>
    /// <param name="endpoint">Registry endpoint; defaults to the public hub.</param>
    public HuggingFaceSource(HttpClient http, Uri? endpoint = null)
    {
        ArgumentNullException.ThrowIfNull(http);
        _http = http;
        _endpoint = endpoint ?? DefaultEndpoint;
    }

    /// <inheritdoc />
    public ModelSourceId Id => ModelSourceId.HuggingFace;

    /// <inheritdoc />
    public async ValueTask<ModelArtifact?> GetArtifactAsync(
        string repository,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        var model = await GetJsonAsync(
            new Uri(_endpoint, $"api/models/{repository}"),
            RegistryJsonContext.Default.HuggingFaceModelDto,
            cancellationToken).ConfigureAwait(false);

        if (model is null)
        {
            return null;
        }

        // The tree is read at the immutable commit the model endpoint just reported, never at the
        // mutable 'main'. Reading 'main' would describe files a subsequent push could change under
        // a revision the manifest claims is fixed; download URLs use this same revision below.
        var revision = model.Sha ?? "main";
        var tree = await GetJsonAsync(
            new Uri(_endpoint, $"api/models/{repository}/tree/{revision}?recursive=true"),
            RegistryJsonContext.Default.ListHuggingFaceTreeEntryDto,
            cancellationToken).ConfigureAwait(false);

        var files = new List<ModelFile>();
        foreach (var entry in tree ?? [])
        {
            if (entry.Path is null || !string.Equals(entry.Type, "file", StringComparison.Ordinal))
            {
                continue;
            }

            // An LFS-backed file reports the real content size and SHA-256 under lfs; the outer size
            // and oid for such an entry describe the pointer file, not the payload. A non-LFS file
            // has no lfs block, so its content is addressed by the ordinary Git blob SHA-1 in oid.
            var size = entry.Lfs?.Size ?? entry.Size;
            files.Add(new ModelFile(entry.Path, size, Normalize(entry.Lfs?.Oid))
            {
                Sha1 = entry.Lfs is null ? Normalize(entry.Oid) : null,
            });
        }

        var (baseModel, relation) = ReadBaseModel(model);

        return new ModelArtifact(
            Id,
            model.Id ?? repository,
            revision,
            baseModel,
            relation,
            model.CardData?.License,
            model.Downloads,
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

        var uri = new Uri(
            _endpoint,
            $"api/models?search={Uri.EscapeDataString(query)}&filter=gguf&sort=downloads&direction=-1&limit={limit}");

        var results = await GetJsonAsync(
            uri,
            RegistryJsonContext.Default.ListHuggingFaceModelDto,
            cancellationToken).ConfigureAwait(false);

        return [.. (results ?? [])
            .Where(m => m.Id is not null)
            .Select(m => new ModelSearchResult(Id, m.Id!, m.Downloads))];
    }

    /// <inheritdoc />
    public async ValueTask<string?> GetBaseModelAsync(
        string repository,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        var model = await GetJsonAsync(
            new Uri(_endpoint, $"api/models/{repository}"),
            RegistryJsonContext.Default.HuggingFaceModelDto,
            cancellationToken).ConfigureAwait(false);

        return model is null ? null : ReadBaseModel(model).BaseModel;
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<ModelListing>> ListAsync(
        int limit,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);

        // full=true is what carries the tags, and the tags are where the base-model relation lives.
        var uri = new Uri(
            _endpoint,
            $"api/models?filter=gguf&sort=downloads&direction=-1&limit={limit}&full=true");

        var results = await GetJsonAsync(
            uri,
            RegistryJsonContext.Default.ListHuggingFaceModelDto,
            cancellationToken).ConfigureAwait(false);

        var listings = new List<ModelListing>();
        foreach (var model in results ?? [])
        {
            if (model.Id is null)
            {
                continue;
            }

            var (baseModel, relation) = ReadBaseModel(model);
            listings.Add(new ModelListing(Id, model.Id, model.Downloads, baseModel, relation));
        }

        return listings;
    }

    /// <inheritdoc />
    public Uri GetDownloadUri(string repository, string revision, string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        ArgumentException.ThrowIfNullOrWhiteSpace(revision);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        return new Uri(_endpoint, $"{repository}/resolve/{revision}/{filePath}");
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
    public ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default) =>
        RegistryProbe.MeasureAsync(_http, new Uri(_endpoint, "api/models?limit=1"), cancellationToken);

    /// <summary>
    /// Reads the declared base model and the relation to it.
    /// </summary>
    /// <remarks>
    /// The relation lives in a <c>base_model:{relation}:{repo}</c> tag rather than in
    /// <c>cardData</c>, which carries only the repository. The tag is the only place the registry
    /// distinguishes a quantization from a fine-tune, and that distinction is what admission turns
    /// on. A merge declares an array of bases, which is read as <see cref="ModelRelation.Merge"/>.
    /// </remarks>
    private static (string? BaseModel, ModelRelation Relation) ReadBaseModel(HuggingFaceModelDto model)
    {
        foreach (var tag in model.Tags ?? [])
        {
            if (!tag.StartsWith("base_model:", StringComparison.Ordinal))
            {
                continue;
            }

            var rest = tag["base_model:".Length..];
            var separator = rest.IndexOf(':', StringComparison.Ordinal);
            if (separator <= 0)
            {
                // "base_model:{repo}" with no relation segment.
                continue;
            }

            var relation = rest[..separator] switch
            {
                "quantized" => ModelRelation.Quantized,
                "finetune" => ModelRelation.FineTune,
                "adapter" => ModelRelation.Adapter,
                "merge" => ModelRelation.Merge,
                _ => ModelRelation.Unknown,
            };

            return (rest[(separator + 1)..], relation);
        }

        var card = model.CardData?.BaseModel;
        return card?.ValueKind switch
        {
            JsonValueKind.String => (card.Value.GetString(), ModelRelation.Unknown),
            JsonValueKind.Array when card.Value.GetArrayLength() > 1 => (null, ModelRelation.Merge),
            JsonValueKind.Array when card.Value.GetArrayLength() == 1 =>
                (card.Value[0].GetString(), ModelRelation.Unknown),
            _ => (null, ModelRelation.None),
        };
    }

    private static string? Normalize(string? digest) =>
        string.IsNullOrEmpty(digest) ? null : digest.ToLowerInvariant();

    private async ValueTask<T?> GetJsonAsync<T>(
        Uri uri,
        System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo,
        CancellationToken cancellationToken)
    {
        using var response = await _http.GetAsync(uri, cancellationToken).ConfigureAwait(false);
        if (response.StatusCode is HttpStatusCode.NotFound)
        {
            return default;
        }

        response.EnsureSuccessStatusCode();
        return await response.Content
            .ReadFromJsonAsync(typeInfo, cancellationToken)
            .ConfigureAwait(false);
    }
}

/// <summary>Shared latency probe used by the registry sources.</summary>
internal static class RegistryProbe
{
    internal static async ValueTask<TimeSpan?> MeasureAsync(
        HttpClient http,
        Uri uri,
        CancellationToken cancellationToken)
    {
        var started = Stopwatch.GetTimestamp();
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            using var response = await http
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);

            return response.IsSuccessStatusCode ? Stopwatch.GetElapsedTime(started) : null;
        }
        catch (HttpRequestException)
        {
            return null;
        }
        catch (TaskCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            // A probe timeout means unreachable, which is the answer the caller wants rather than
            // an exception to handle.
            return null;
        }
    }
}
