// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net.Http.Headers;

namespace Rodel.Inference;

/// <summary>
/// Creates proxy-disabled <see cref="HttpClient"/> instances for loopback worker traffic.
/// </summary>
/// <remarks>
/// .NET does not implicitly exempt <c>127.0.0.1</c> from <c>HTTP_PROXY</c> or <c>ALL_PROXY</c>.
/// Worker requests also use <see cref="Timeout.InfiniteTimeSpan"/> so long-running streaming or
/// synthesis calls are governed by caller cancellation rather than HttpClient's 100-second default.
/// </remarks>
internal static class WorkerLoopbackHttp
{
    internal static SocketsHttpHandler CreateHandler() => new() { UseProxy = false };

    internal static HttpClient Create() =>
        new(CreateHandler(), disposeHandler: true)
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };

    internal static HttpClient Create(int loopbackPort)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(loopbackPort, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(loopbackPort, 65535);

        return Create(new Uri($"http://127.0.0.1:{loopbackPort}/"));
    }

    internal static HttpClient Create(Uri baseAddress)
    {
        ArgumentNullException.ThrowIfNull(baseAddress);

        var client = Create();
        client.BaseAddress = baseAddress;
        return client;
    }

    internal static HttpClient Create(int loopbackPort, string bearerToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(bearerToken);

        var client = Create(loopbackPort);
        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);
        return client;
    }
}
