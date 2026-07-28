using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Payloads;

/// <summary>One downloadable file published on a release.</summary>
/// <param name="Name">The asset's file name.</param>
/// <param name="Url">Where the bytes are served from.</param>
/// <param name="SizeBytes">The size the release API declared.</param>
/// <param name="Digest">
/// The content digest the release API published, as <c>sha256:…</c>, or null when it published none.
/// </param>
/// <remarks>
/// The digest is the whole basis for verifying a payload. It is served by the release API rather
/// than by the CDN the archive comes from, which is what makes it a second channel and not merely a
/// hash whoever replaced the archive would also control. Measured as populated on every asset
/// checked on both <c>ggml-org/llama.cpp</c> and <c>microsoft/onnxruntime-genai</c>, including
/// releases four months old.
/// </remarks>
public sealed record ReleaseAsset(string Name, Uri Url, long SizeBytes, string? Digest);

/// <summary>A release, and the assets it publishes.</summary>
/// <param name="Tag">The release tag.</param>
/// <param name="Assets">Its downloadable assets.</param>
public sealed record Release(string Tag, IReadOnlyList<ReleaseAsset> Assets)
{
    /// <summary>
    /// Finds an asset by exact name.
    /// </summary>
    /// <param name="name">The asset file name.</param>
    /// <returns>The asset, or null when the release publishes no such file.</returns>
    public ReleaseAsset? Find(string name)
    {
        ArgumentNullException.ThrowIfNull(name);

        foreach (var asset in Assets)
        {
            if (string.Equals(asset.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return asset;
            }
        }

        return null;
    }

    /// <summary>Asset names, for an error that lists what the release actually has.</summary>
    /// <returns>The names, comma separated.</returns>
    public string DescribeAssets() => string.Join(", ", Assets.Select(asset => asset.Name));
}

internal sealed class ReleaseDto
{
    [JsonPropertyName("tag_name")]
    public string? TagName { get; set; }

    [JsonPropertyName("assets")]
    public List<ReleaseAssetDto>? Assets { get; set; }
}

internal sealed class ReleaseAssetDto
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("browser_download_url")]
    public string? BrowserDownloadUrl { get; set; }

    [JsonPropertyName("size")]
    public long Size { get; set; }

    [JsonPropertyName("digest")]
    public string? Digest { get; set; }
}

[JsonSerializable(typeof(ReleaseDto))]
[JsonSerializable(typeof(PayloadRecord))]
internal sealed partial class PayloadJsonContext : JsonSerializerContext;

/// <summary>
/// Reads a project's GitHub releases.
/// </summary>
/// <remarks>
/// One instance per upstream repository. The endpoint is a constructor argument rather than a
/// constant because this is the point of the shared layer: two backends fetch payloads from two
/// repositories and must not disagree about how a release is read or how an asset is verified.
/// </remarks>
public sealed class ReleaseCatalog
{
    private readonly HttpClient _http;
    private readonly string _endpoint;
    private readonly string _project;

    /// <summary>Creates a catalog over one upstream repository's releases.</summary>
    /// <param name="http">Client used for requests. Must send a user agent; GitHub requires one.</param>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    public ReleaseCatalog(HttpClient http, string repository)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        _http = http;
        _project = repository;
        _endpoint = $"https://api.github.com/repos/{repository}/releases";
    }

    /// <summary>
    /// Reads the newest release.
    /// </summary>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The release.</returns>
    public ValueTask<Release> GetLatestAsync(CancellationToken cancellationToken = default) =>
        GetAsync("latest", cancellationToken);

    /// <summary>
    /// Reads a release by tag.
    /// </summary>
    /// <param name="tag">The release tag.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The release.</returns>
    public ValueTask<Release> GetByTagAsync(string tag, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(tag);
        return GetAsync($"tags/{tag}", cancellationToken);
    }

    private async ValueTask<Release> GetAsync(string selector, CancellationToken cancellationToken)
    {
        using var response = await _http
            .GetAsync(new Uri($"{_endpoint}/{selector}"), cancellationToken)
            .ConfigureAwait(false);

        response.EnsureSuccessStatusCode();

        var dto = await response.Content
            .ReadFromJsonAsync(PayloadJsonContext.Default.ReleaseDto, cancellationToken)
            .ConfigureAwait(false)
            ?? throw new InvalidOperationException($"The {_project} release feed returned no content.");

        var tag = dto.TagName
            ?? throw new InvalidOperationException($"The {_project} release feed returned no tag name.");

        var assets = new List<ReleaseAsset>();
        foreach (var asset in dto.Assets ?? [])
        {
            if (asset.Name is { Length: > 0 } name && asset.BrowserDownloadUrl is { Length: > 0 } url)
            {
                assets.Add(new ReleaseAsset(name, new Uri(url), asset.Size, asset.Digest));
            }
        }

        return new Release(tag, assets);
    }
}

/// <summary>
/// What was installed, and what it was checked against.
/// </summary>
/// <remarks>
/// Written beside the payload because verification that leaves no trace cannot be observed, and a
/// security check nobody can see is one that can silently stop happening — Foundry Local
/// <a href="https://github.com/microsoft/Foundry-Local/issues/906">#906</a> is a cache holding wrong
/// bytes that reported healthy at every step and failed only at load. <c>rin doctor</c> reads this
/// back, so "the backend was verified" is a fact on screen rather than a claim in a document.
/// </remarks>
public sealed class PayloadRecord
{
    /// <summary>The file recording what a payload was verified against.</summary>
    /// <remarks>
    /// Prefixed so it cannot collide with anything upstream ships inside an archive.
    /// </remarks>
    public const string FileName = "rin-payload.json";

    /// <summary>The release assets that were installed.</summary>
    /// <remarks>
    /// A list because a payload is not always one archive. The ONNX Runtime backend composes one
    /// from two — the generator library and the runtime it calls — and a record naming only the
    /// first would describe half of what is going to be executed.
    /// </remarks>
    [JsonPropertyName("assets")]
    public List<PayloadAssetRecord> Assets { get; set; } = [];

    /// <summary>When it was installed.</summary>
    [JsonPropertyName("installed_at")]
    public DateTimeOffset InstalledAt { get; set; }

    /// <summary>The single asset a record written before payloads could be composed named.</summary>
    /// <remarks>
    /// Read but never written. Without it a payload that <em>was</em> verified would start reporting
    /// as unrecorded the moment the shape changed, which is a security check going quiet — the one
    /// failure this record exists to prevent. Writes always use <see cref="Assets"/>, so the legacy
    /// spelling disappears from a directory as soon as anything reinstalls into it.
    /// </remarks>
    [JsonPropertyName("asset")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LegacyAsset { get; set; }

    /// <summary>The digest a record written before payloads could be composed named.</summary>
    [JsonPropertyName("digest")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LegacyDigest { get; set; }

    /// <summary>The size a record written before payloads could be composed named.</summary>
    [JsonPropertyName("size_bytes")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public long LegacySizeBytes { get; set; }

    /// <summary>
    /// Records what was installed, beside what was installed.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <param name="assets">The verified assets and the digests they were checked against.</param>
    /// <param name="cancellationToken">Cancels the write.</param>
    /// <returns>A task that completes when the attempt has finished.</returns>
    /// <remarks>
    /// Failure to write is swallowed on purpose. The payload is installed and verified either way,
    /// and being unable to leave a note about it is a reporting gap rather than a reason to discard
    /// a download that just succeeded.
    /// </remarks>
    public static async ValueTask WriteAsync(
        string directory,
        IReadOnlyList<PayloadAssetRecord> assets,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(assets);

        try
        {
            var file = new FileStream(
                Path.Combine(directory, FileName),
                FileMode.Create,
                FileAccess.Write,
                FileShare.None);

            await using (file.ConfigureAwait(false))
            {
                await JsonSerializer.SerializeAsync(
                    file,
                    new PayloadRecord { Assets = [.. assets], InstalledAt = DateTimeOffset.UtcNow },
                    PayloadJsonContext.Default.PayloadRecord,
                    cancellationToken).ConfigureAwait(false);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }

    /// <summary>
    /// Reads what a payload was verified against, if the record survives.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <returns>The record, or null when there is none.</returns>
    /// <remarks>
    /// Absent for a payload installed before verification existed, and absent if the file was
    /// removed. Both mean "cannot say", which is reported as itself rather than as "unverified" —
    /// the same distinction the service makes between an empty accelerator list and a missing one.
    /// </remarks>
    public static PayloadRecord? Read(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        var path = Path.Combine(directory, FileName);
        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            using var file = File.OpenRead(path);
            var record = JsonSerializer.Deserialize(file, PayloadJsonContext.Default.PayloadRecord);
            if (record is { Assets.Count: 0, LegacyAsset: { Length: > 0 } asset })
            {
                record.Assets =
                [
                    new PayloadAssetRecord
                    {
                        Asset = asset,
                        Digest = record.LegacyDigest,
                        SizeBytes = record.LegacySizeBytes,
                    },
                ];
            }

            return record;
        }
        catch (Exception failure) when (failure is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}

/// <summary>One archive a payload was composed from.</summary>
public sealed class PayloadAssetRecord
{
    /// <summary>The release asset that was installed.</summary>
    [JsonPropertyName("asset")]
    public string? Asset { get; set; }

    /// <summary>The digest the release API published, and the archive was checked against.</summary>
    [JsonPropertyName("digest")]
    public string? Digest { get; set; }

    /// <summary>The archive's size in bytes.</summary>
    [JsonPropertyName("size_bytes")]
    public long SizeBytes { get; set; }
}
