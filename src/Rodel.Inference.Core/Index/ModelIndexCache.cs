// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace Rodel.Inference.Core;

/// <summary>Where the index a client is using came from.</summary>
public enum IndexOrigin
{
    /// <summary>Nothing was available; the index is empty.</summary>
    None,

    /// <summary>The snapshot compiled into this build.</summary>
    Snapshot,

    /// <summary>A copy cached on disk by an earlier refresh.</summary>
    Cache,

    /// <summary>Freshly fetched from the publisher.</summary>
    Network,
}

/// <summary>An index, where it came from, and how old it is.</summary>
/// <param name="Index">The index itself.</param>
/// <param name="Origin">What supplied it.</param>
/// <param name="Age">How long ago the crawl behind it ran.</param>
/// <param name="Failure">Why a refresh did not happen, when one was attempted and failed.</param>
public sealed record IndexState(
    ModelIndex Index,
    IndexOrigin Origin,
    TimeSpan Age,
    string? Failure)
{
    /// <summary>Whether the index is older than the interval it is refreshed on.</summary>
    public bool IsStale => Age > ModelIndexCache.RefreshInterval;

    /// <inheritdoc />
    public override string ToString() => Origin switch
    {
        IndexOrigin.None => "no model index available",
        IndexOrigin.Snapshot => $"{Index.Models.Count} models · built into this release · {Describe(Age)} old",
        IndexOrigin.Cache => $"{Index.Models.Count} models · cached · {Describe(Age)} old",
        _ => $"{Index.Models.Count} models · refreshed just now",
    };

    private static string Describe(TimeSpan age) => age.TotalDays >= 1
        ? $"{(int)age.TotalDays} day(s)"
        : age.TotalHours >= 1
            ? $"{(int)age.TotalHours} hour(s)"
            : $"{Math.Max(1, (int)age.TotalMinutes)} minute(s)";
}

/// <summary>
/// Supplies the model index, from the network when it can and from disk when it cannot.
/// </summary>
/// <remarks>
/// <para>
/// <b>A failed refresh is never fatal.</b> ollama
/// <see href="https://github.com/ollama/ollama/issues/8873">#8873</see> (78 reactions, 191
/// comments) is a registry incident during which users could not run models that were already on
/// their disks, because every run re-validated against the network. Foundry Local
/// <see href="https://github.com/microsoft/Foundry-Local/issues/341">#341</see> is the same shape
/// on an aeroplane, and LM Studio
/// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1315">#1315</see> is a
/// discovery pane that shows nothing at all when its live query returns nothing. Discovery here
/// degrades to an older answer; it never becomes an error.
/// </para>
/// <para>
/// <b>The age is always disclosed.</b> A stale recommendation presented as current is worse than
/// no recommendation, and the caller cannot tell the difference unless it is told.
/// </para>
/// <para>
/// The cache lives under the runtimes root rather than beside the models. A Windows service runs as
/// <c>LocalService</c> with write access granted there and deliberately withheld from the model
/// store (ADR 0009), so this is the directory in which a refresh can actually land.
/// </para>
/// </remarks>
public sealed class ModelIndexCache
{
    /// <summary>How old a cached index may be before a refresh is attempted.</summary>
    public static readonly TimeSpan RefreshInterval = TimeSpan.FromHours(12);

    private const string CacheFileName = "model-index.json";
    private const string ETagFileName = "model-index.etag";
    private const string ValidatedFileName = "model-index.validated";

    private readonly HttpClient _http;
    private readonly Uri _endpoint;
    private readonly string _directory;
    private readonly TimeProvider _time;
    private DateTimeOffset? _lastValidatedAt;

    /// <summary>Creates a cache.</summary>
    /// <param name="http">Client used to refresh.</param>
    /// <param name="endpoint">Where the published index is fetched from.</param>
    /// <param name="directory">Directory the cached copy lives in.</param>
    /// <param name="time">Clock, so staleness is testable.</param>
    public ModelIndexCache(HttpClient http, Uri endpoint, string directory, TimeProvider? time = null)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(endpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        _http = http;
        _endpoint = endpoint;
        _directory = directory;
        _time = time ?? TimeProvider.System;
    }

    /// <summary>Where the published index is fetched from by default.</summary>
    public static Uri DefaultEndpoint { get; } =
        new("https://github.com/Richasy/Rodel.Inference/releases/download/model-index/model-index.json");

    /// <summary>
    /// Returns the best index available, refreshing first when the cached one has expired.
    /// </summary>
    /// <param name="force">Refresh even when the cached copy is still fresh.</param>
    /// <param name="cancellationToken">Cancels the refresh; reading from disk still completes.</param>
    /// <returns>The index, its origin, its age, and why a refresh failed if one did.</returns>
    public async Task<IndexState> GetAsync(bool force = false, CancellationToken cancellationToken = default)
    {
        var cached = ReadCached();

        if (!force && cached is not null && IsFresh(cached))
        {
            return new IndexState(cached, IndexOrigin.Cache, Age(cached), null);
        }

        string? failure;
        try
        {
            var refreshed = await RefreshAsync(cancellationToken).ConfigureAwait(false);
            if (refreshed is not null)
            {
                return new IndexState(refreshed, IndexOrigin.Network, Age(refreshed), null);
            }

            // Not modified: record validation freshness so subsequent calls do not hit the network
            // again until RefreshInterval elapses, while keeping Age honest to GeneratedAt.
            if (cached is not null)
            {
                RecordValidatedAt(_time.GetUtcNow());
                return new IndexState(cached, IndexOrigin.Cache, Age(cached), null);
            }

            failure = "the publisher reported no change but nothing is cached";
        }
        catch (Exception error) when (error is HttpRequestException or JsonException or IOException
            or UnauthorizedAccessException
            || (error is OperationCanceledException && !cancellationToken.IsCancellationRequested))
        {
            failure = error.Message;
        }

        if (cached is not null)
        {
            return new IndexState(cached, IndexOrigin.Cache, Age(cached), failure);
        }

        var snapshot = EmbeddedModelIndex.Load();
        return snapshot is null
            ? new IndexState(ModelIndex.Empty, IndexOrigin.None, TimeSpan.Zero, failure)
            : new IndexState(snapshot, IndexOrigin.Snapshot, Age(snapshot), failure);
    }

    /// <summary>
    /// Returns an index without touching the network at all.
    /// </summary>
    /// <returns>The cached copy, the built-in snapshot, or an empty index.</returns>
    public IndexState GetOffline()
    {
        var cached = ReadCached();
        if (cached is not null)
        {
            return new IndexState(cached, IndexOrigin.Cache, Age(cached), null);
        }

        var snapshot = EmbeddedModelIndex.Load();
        return snapshot is null
            ? new IndexState(ModelIndex.Empty, IndexOrigin.None, TimeSpan.Zero, null)
            : new IndexState(snapshot, IndexOrigin.Snapshot, Age(snapshot), null);
    }

    /// <summary>
    /// Fetches the index, sending the stored entity tag so an unchanged document costs nothing.
    /// </summary>
    /// <returns>The new index, or null when the publisher reported no change.</returns>
    private async Task<ModelIndex?> RefreshAsync(CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, _endpoint);

        if (ReadETag() is { Length: > 0 } etag
            && EntityTagHeaderValue.TryParse(etag, out var parsed))
        {
            request.Headers.IfNoneMatch.Add(parsed);
        }

        using var response = await _http.SendAsync(request, cancellationToken).ConfigureAwait(false);
        if (response.StatusCode is HttpStatusCode.NotModified)
        {
            return null;
        }

        response.EnsureSuccessStatusCode();

        var payload = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        var index = JsonSerializer.Deserialize(payload, ModelIndexJsonContext.Default.ModelIndex)
            ?? throw new JsonException("The published index was empty.");

        if (index.SchemaVersion > ModelIndex.CurrentSchemaVersion)
        {
            throw new JsonException(
                $"The published index is schema version {index.SchemaVersion}; this build reads "
                + $"version {ModelIndex.CurrentSchemaVersion}. Update rin.");
        }

        Write(payload, response.Headers.ETag?.ToString());
        RecordValidatedAt(_time.GetUtcNow());
        return index;
    }

    private bool IsFresh(ModelIndex cached)
    {
        var validatedAt = ReadValidatedAt();
        var freshnessAnchor = validatedAt is { } checkedAt && checkedAt > cached.GeneratedAt
            ? checkedAt
            : cached.GeneratedAt;

        var sinceAnchor = _time.GetUtcNow() - freshnessAnchor;
        if (sinceAnchor < TimeSpan.Zero)
        {
            sinceAnchor = TimeSpan.Zero;
        }

        return sinceAnchor <= RefreshInterval;
    }

    private TimeSpan Age(ModelIndex index)
    {
        var age = _time.GetUtcNow() - index.GeneratedAt;
        return age < TimeSpan.Zero ? TimeSpan.Zero : age;
    }

    private DateTimeOffset? ReadValidatedAt()
    {
        var path = Path.Combine(_directory, ValidatedFileName);
        try
        {
            if (File.Exists(path)
                && DateTimeOffset.TryParse(
                    File.ReadAllText(path).Trim(),
                    System.Globalization.CultureInfo.InvariantCulture,
                    System.Globalization.DateTimeStyles.RoundtripKind,
                    out var parsed))
            {
                return parsed;
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return _lastValidatedAt;
        }

        return _lastValidatedAt;
    }

    private void RecordValidatedAt(DateTimeOffset validatedAt)
    {
        _lastValidatedAt = validatedAt;
        try
        {
            Directory.CreateDirectory(_directory);
            var target = Path.Combine(_directory, ValidatedFileName);
            var temporary = target + ".partial";
            File.WriteAllText(temporary, validatedAt.ToString("O", System.Globalization.CultureInfo.InvariantCulture));
            File.Move(temporary, target, overwrite: true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Caching is an optimisation; in-memory _lastValidatedAt still protects this instance.
        }
    }

    private ModelIndex? ReadCached()
    {
        var path = Path.Combine(_directory, CacheFileName);
        try
        {
            return File.Exists(path)
                ? JsonSerializer.Deserialize(File.ReadAllBytes(path), ModelIndexJsonContext.Default.ModelIndex)
                : null;
        }
        catch (Exception error) when (error is JsonException or IOException or UnauthorizedAccessException)
        {
            // A cache that cannot be read is a cache that is not there. It is replaced on the next
            // successful refresh, and refusing to start over a damaged cache would be the network
            // dependency this class exists to avoid, wearing a local disguise.
            return null;
        }
    }

    private string? ReadETag()
    {
        var path = Path.Combine(_directory, ETagFileName);
        try
        {
            return File.Exists(path) ? File.ReadAllText(path).Trim() : null;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private void Write(byte[] payload, string? etag)
    {
        try
        {
            Directory.CreateDirectory(_directory);

            // Written through a temporary file so an interrupted write cannot leave a half-document
            // that the next run has to recognise as damaged.
            var target = Path.Combine(_directory, CacheFileName);
            var temporary = target + ".partial";

            File.WriteAllBytes(temporary, payload);
            File.Move(temporary, target, overwrite: true);

            var etagPath = Path.Combine(_directory, ETagFileName);
            if (string.IsNullOrEmpty(etag))
            {
                File.Delete(etagPath);
            }
            else
            {
                File.WriteAllText(etagPath, etag);
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Caching is an optimisation. A read-only directory costs a refresh next time, not this
            // answer.
        }
    }
}
