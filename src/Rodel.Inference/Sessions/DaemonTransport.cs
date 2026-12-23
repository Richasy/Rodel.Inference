// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference;

/// <summary>
/// Owns HTTP request construction and session-scoped authentication headers for a daemon endpoint
/// without ever mutating a caller-supplied <see cref="HttpClient"/>.
/// </summary>
internal sealed class DaemonTransport : IAsyncDisposable
{
    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly AuthenticationHeaderValue? _authorization;

    public DaemonTransport(Uri endpoint, string? apiKey, HttpClient http, bool ownsHttp)
    {
        ArgumentNullException.ThrowIfNull(endpoint);
        ArgumentNullException.ThrowIfNull(http);

        Endpoint = DaemonEndpoint.Normalize(endpoint);
        _http = http;
        _ownsHttp = ownsHttp;
        _authorization = apiKey is { Length: > 0 } key
            ? new AuthenticationHeaderValue("Bearer", key)
            : null;
    }

    public Uri Endpoint { get; }

    public async ValueTask<HttpResponseMessage> SendAsync(
        HttpMethod method,
        string relativePath,
        HttpContent? content,
        HttpCompletionOption completionOption,
        CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(method, new Uri(Endpoint, relativePath))
        {
            Content = content,
        };

        if (_authorization is not null)
        {
            request.Headers.Authorization = _authorization;
        }

        return await _http
            .SendAsync(request, completionOption, cancellationToken)
            .ConfigureAwait(false);
    }

    public static StringContent CreateJsonContent<T>(T value, JsonTypeInfo<T> typeInfo) =>
        new(JsonSerializer.Serialize(value, typeInfo), Encoding.UTF8, "application/json");

    /// <summary>
    /// Builds a safe relative lookup path for <c>GET /v1/models/{*id}</c>, escaping each segment
    /// while preserving <c>/</c> separators for qualified model references and rejecting traversal.
    /// </summary>
    public static string? BuildModelLookupPath(string model)
    {
        if (string.IsNullOrWhiteSpace(model) || model.Contains('\\', StringComparison.Ordinal))
        {
            return null;
        }

        foreach (var ch in model)
        {
            if (ch < 0x20 || ch == 0x7F)
            {
                return null;
            }
        }

        var segments = model.Split('/');
        var builder = new StringBuilder("v1/models/");

        for (var i = 0; i < segments.Length; i++)
        {
            var segment = segments[i];
            if (segment.Length == 0 || segment is "." or "..")
            {
                return null;
            }

            if (i > 0)
            {
                builder.Append('/');
            }

            builder.Append(Uri.EscapeDataString(segment));
        }

        return builder.ToString();
    }

    public ValueTask DisposeAsync()
    {
        if (_ownsHttp)
        {
            _http.Dispose();
        }

        return ValueTask.CompletedTask;
    }
}
