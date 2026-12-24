// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace Rodel.Inference.Core;

internal enum DaemonResidencyStatus
{
    Loaded,
    Empty,
    AuthRequired,
    Unavailable,
}

internal sealed record DaemonResidencyObservation(
    DaemonResidencyStatus Status,
    Uri Endpoint,
    IReadOnlyList<ResidentModelReport> Models,
    HttpStatusCode? StatusCode = null,
    string? Detail = null);

/// <summary>
/// Shared strict reader for daemon <c>/ps</c> residency responses, enforcing one overall
/// <see cref="TimeProvider"/>-backed request + body deadline across CLI and tray surfaces.
/// </summary>
internal static class DaemonResidencyReader
{
    internal static async ValueTask<DaemonResidencyObservation> ReadAsync(
        HttpClient http,
        Uri endpoint,
        string? apiKey,
        TimeSpan? overallTimeout,
        TimeSpan? bodyReadTimeout,
        TimeProvider? timeProvider,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(endpoint);

        if (overallTimeout is { } overallLimit && overallLimit <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(overallTimeout), "Overall timeout must be positive.");
        }

        if (bodyReadTimeout is { } bodyLimit && bodyLimit <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(bodyReadTimeout), "Body-read timeout must be positive.");
        }

        cancellationToken.ThrowIfCancellationRequested();

        var normalized = DaemonEndpoint.Normalize(endpoint);
        var clock = timeProvider ?? TimeProvider.System;

        using var overallTimer = overallTimeout is { } limit
            ? new CancellationTokenSource(limit, clock)
            : null;
        using var overallCts = overallTimer is not null
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, overallTimer.Token)
            : null;
        var overallToken = overallCts?.Token ?? cancellationToken;

        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(normalized, "ps"));
            if (apiKey is { Length: > 0 })
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
            }

            using var response = await http
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, overallToken)
                .ConfigureAwait(false);

            if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
            {
                return new DaemonResidencyObservation(
                    DaemonResidencyStatus.AuthRequired,
                    normalized,
                    [],
                    StatusCode: response.StatusCode,
                    Detail: $"HTTP {(int)response.StatusCode} ({response.StatusCode})");
            }

            if (!response.IsSuccessStatusCode)
            {
                return new DaemonResidencyObservation(
                    DaemonResidencyStatus.Unavailable,
                    normalized,
                    [],
                    StatusCode: response.StatusCode,
                    Detail: $"HTTP {(int)response.StatusCode} ({response.StatusCode})");
            }

            using var bodyTimer = bodyReadTimeout is { } readLimit
                ? new CancellationTokenSource(readLimit, clock)
                : null;
            using var bodyCts = bodyTimer is not null
                ? CancellationTokenSource.CreateLinkedTokenSource(overallToken, bodyTimer.Token)
                : null;
            var bodyToken = bodyCts?.Token ?? overallToken;

            await using var stream = await response.Content
                .ReadAsStreamAsync(bodyToken)
                .ConfigureAwait(false);

            using var document = await JsonDocument
                .ParseAsync(stream, cancellationToken: bodyToken)
                .ConfigureAwait(false);

            if (!TryParseStrict(document.RootElement, out var models, out var parseError))
            {
                return new DaemonResidencyObservation(
                    DaemonResidencyStatus.Unavailable,
                    normalized,
                    [],
                    StatusCode: response.StatusCode,
                    Detail: parseError);
            }

            return models.Count == 0
                ? new DaemonResidencyObservation(
                    DaemonResidencyStatus.Empty,
                    normalized,
                    [],
                    StatusCode: response.StatusCode)
                : new DaemonResidencyObservation(
                    DaemonResidencyStatus.Loaded,
                    normalized,
                    models,
                    StatusCode: response.StatusCode);
        }
        catch (Exception failure) when (failure is JsonException
            || (failure is InvalidOperationException and not ObjectDisposedException))
        {
            return new DaemonResidencyObservation(
                DaemonResidencyStatus.Unavailable,
                normalized,
                [],
                Detail: failure.Message);
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            return new DaemonResidencyObservation(
                DaemonResidencyStatus.Unavailable,
                normalized,
                [],
                Detail: failure.Message);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return new DaemonResidencyObservation(
                DaemonResidencyStatus.Unavailable,
                normalized,
                [],
                Detail: "Timed out waiting for daemon residency response.");
        }
    }

    internal static bool TryParseStrict(
        JsonElement root,
        out List<ResidentModelReport> models,
        out string? error)
    {
        models = [];
        error = null;

        try
        {
            if (root.ValueKind != JsonValueKind.Object)
            {
                error = "Residency response must be a JSON object.";
                return false;
            }

            if (!root.TryGetProperty("models", out var modelsElement))
            {
                error = "Residency response is missing the required 'models' array.";
                return false;
            }

            if (modelsElement.ValueKind != JsonValueKind.Array)
            {
                error = "Residency response 'models' field must be an array.";
                return false;
            }

            var parsed = new List<ResidentModelReport>(modelsElement.GetArrayLength());
            foreach (var item in modelsElement.EnumerateArray())
            {
                if (!TryParseResident(item, out var report, out error))
                {
                    return false;
                }

                parsed.Add(report);
            }

            models = parsed;
            return true;
        }
        catch (Exception failure) when (failure is InvalidOperationException or JsonException)
        {
            models = [];
            error = $"Residency response contains malformed JSON string data: {failure.Message}";
            return false;
        }
    }

    private static bool TryParseResident(
        JsonElement item,
        out ResidentModelReport report,
        out string? error)
    {
        report = null!;
        error = null;

        if (item.ValueKind != JsonValueKind.Object)
        {
            error = "Residency response contains a non-object entry in 'models'.";
            return false;
        }

        if (!item.TryGetProperty("model", out var modelElement)
            || modelElement.ValueKind != JsonValueKind.String)
        {
            error = "Residency model entry is missing a valid 'model' name.";
            return false;
        }

        var modelName = modelElement.GetString();
        if (string.IsNullOrWhiteSpace(modelName))
        {
            error = "Residency model entry is missing a valid 'model' name.";
            return false;
        }

        string? digest = null;
        if (item.TryGetProperty("digest", out var digestElement) && digestElement.ValueKind != JsonValueKind.Null)
        {
            if (digestElement.ValueKind != JsonValueKind.String)
            {
                error = "Residency model entry 'digest' must be a string or null.";
                return false;
            }

            digest = digestElement.GetString();
        }

        var deviceMemory = new Dictionary<string, ulong>(StringComparer.Ordinal);
        if (item.TryGetProperty("device_memory_bytes", out var memoryElement))
        {
            if (memoryElement.ValueKind != JsonValueKind.Object)
            {
                error = "Residency model entry 'device_memory_bytes' must be an object.";
                return false;
            }

            foreach (var property in memoryElement.EnumerateObject())
            {
                if (property.Value.ValueKind != JsonValueKind.Number
                    || !property.Value.TryGetUInt64(out var bytes))
                {
                    error = "Residency model entry 'device_memory_bytes' must contain non-negative integer byte counts.";
                    return false;
                }

                deviceMemory[property.Name] = bytes;
            }
        }

        var activeRequests = 0;
        if (item.TryGetProperty("active_requests", out var activeElement))
        {
            if (activeElement.ValueKind != JsonValueKind.Number
                || !activeElement.TryGetInt32(out activeRequests)
                || activeRequests < 0)
            {
                error = "Residency model entry 'active_requests' must be a non-negative integer.";
                return false;
            }
        }

        int? contextLength = null;
        if (item.TryGetProperty("context_length", out var ctxElement) && ctxElement.ValueKind != JsonValueKind.Null)
        {
            if (ctxElement.ValueKind != JsonValueKind.Number || !ctxElement.TryGetInt32(out var ctx))
            {
                error = "Residency model entry 'context_length' must be an integer or null.";
                return false;
            }

            contextLength = ctx;
        }

        var keepAliveSeconds = 0.0;
        if (item.TryGetProperty("keep_alive_seconds", out var keepAliveElement))
        {
            if (keepAliveElement.ValueKind != JsonValueKind.Number
                || !keepAliveElement.TryGetDouble(out keepAliveSeconds)
                || !double.IsFinite(keepAliveSeconds))
            {
                error = "Residency model entry 'keep_alive_seconds' must be a finite number.";
                return false;
            }
        }

        DateTimeOffset lastUsed = default;
        if (item.TryGetProperty("last_used", out var lastUsedElement) && lastUsedElement.ValueKind != JsonValueKind.Null)
        {
            if (lastUsedElement.ValueKind != JsonValueKind.String
                || !lastUsedElement.TryGetDateTimeOffset(out lastUsed))
            {
                error = "Residency model entry 'last_used' must be an ISO-8601 timestamp.";
                return false;
            }
        }

        report = new ResidentModelReport
        {
            Model = modelName,
            Digest = digest,
            DeviceMemoryBytes = deviceMemory,
            ActiveRequests = activeRequests,
            ContextLength = contextLength,
            KeepAliveSeconds = keepAliveSeconds,
            LastUsed = lastUsed,
        };

        return true;
    }
}
