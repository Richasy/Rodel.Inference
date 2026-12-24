// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace Rodel.Inference.Core;

internal enum DaemonHealthStatus
{
    Healthy,
    AuthRequired,
    Unrecognized,
    Unreachable,
}

internal sealed record DaemonHealthObservation(
    DaemonHealthStatus Status,
    Uri Endpoint,
    DaemonIdentity? Identity = null,
    HttpStatusCode? StatusCode = null,
    string? Detail = null);

/// <summary>
/// Shared daemon health probe producing a typed observation shared across SDK, CLI, and tray.
/// </summary>
internal static class DaemonHealthProbe
{
    internal static async ValueTask<DaemonHealthObservation> ProbeAsync(
        HttpClient http,
        Uri endpoint,
        string? apiKey = null,
        TimeSpan? timeout = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(endpoint);

        var normalized = DaemonEndpoint.Normalize(endpoint);
        using var deadline = timeout is { } limit
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : null;
        if (timeout is { } timeoutLimit)
        {
            deadline!.CancelAfter(timeoutLimit);
        }

        var token = deadline?.Token ?? cancellationToken;

        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(normalized, "health"));
            if (apiKey is { Length: > 0 } key)
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
            }

            using var response = await http
                .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token)
                .ConfigureAwait(false);

            if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
            {
                return new DaemonHealthObservation(
                    DaemonHealthStatus.AuthRequired,
                    normalized,
                    StatusCode: response.StatusCode,
                    Detail: $"HTTP {(int)response.StatusCode} ({response.StatusCode})");
            }

            if (!response.IsSuccessStatusCode)
            {
                return new DaemonHealthObservation(
                    DaemonHealthStatus.Unrecognized,
                    normalized,
                    StatusCode: response.StatusCode,
                    Detail: $"HTTP {(int)response.StatusCode} ({response.StatusCode})");
            }

            await using var stream = await response.Content
                .ReadAsStreamAsync(token)
                .ConfigureAwait(false);

            var identity = await JsonSerializer
                .DeserializeAsync(stream, DaemonJson.Identity, token)
                .ConfigureAwait(false);

            return identity is { IsRodelInference: true }
                ? new DaemonHealthObservation(
                    DaemonHealthStatus.Healthy,
                    normalized,
                    Identity: identity,
                    StatusCode: response.StatusCode)
                : new DaemonHealthObservation(
                    DaemonHealthStatus.Unrecognized,
                    normalized,
                    Identity: identity,
                    StatusCode: response.StatusCode,
                    Detail: "Health response did not identify a Rodel.Inference daemon.");
        }
        catch (JsonException failure)
        {
            return new DaemonHealthObservation(
                DaemonHealthStatus.Unrecognized,
                normalized,
                Detail: failure.Message);
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            return new DaemonHealthObservation(
                DaemonHealthStatus.Unreachable,
                normalized,
                Detail: failure.Message);
        }
        catch (OperationCanceledException failure) when (!cancellationToken.IsCancellationRequested)
        {
            return new DaemonHealthObservation(
                DaemonHealthStatus.Unreachable,
                normalized,
                Detail: failure.Message);
        }
    }
}
