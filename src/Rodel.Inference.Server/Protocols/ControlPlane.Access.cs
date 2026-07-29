using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Hosting.WindowsServices;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>Deciding whether a request is allowed to reach a handler.</summary>
internal static partial class ControlPlane
{
    /// <summary>Decides whether a request carries the configured key, in either spelling.</summary>
    /// <remarks>Internal so a test can pin both spellings; the daemon calls it from middleware.</remarks>
    /// <param name="http">The request.</param>
    /// <param name="key">The configured key.</param>
    /// <returns><see langword="true"/> when the request is authorized.</returns>
    internal static bool IsAuthorized(HttpContext http, string key)
    {
        // Two spellings of one secret. The Anthropic SDKs authenticate with x-api-key and never
        // send an Authorization header, so a daemon that only reads the bearer token would answer
        // every request from an official client with 401 while the key was correct.
        if (http.Request.Headers.TryGetValue("x-api-key", out var apiKey)
            && CryptographicEquals(apiKey.ToString(), key))
        {
            return true;
        }

        var header = http.Request.Headers.Authorization.ToString();
        const string Prefix = "Bearer ";

        return header.StartsWith(Prefix, StringComparison.Ordinal)
            && CryptographicEquals(header[Prefix.Length..], key);
    }

    private static bool CryptographicEquals(string left, string right)
        => System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
            Encoding.UTF8.GetBytes(left),
            Encoding.UTF8.GetBytes(right));

    /// <summary>
    /// Refuses an unauthenticated request in the shape the route it addressed would have used.
    /// </summary>
    /// <remarks>
    /// The envelopes differ, and a rejection is exactly the response a client is least able to
    /// recover from misparsing: an Anthropic SDK handed the OpenAI shape finds no <c>error.type</c>
    /// where it looks for one.
    /// </remarks>
    /// <param name="http">The request to refuse.</param>
    /// <returns>A task that completes when the refusal has been written.</returns>
    internal static async Task WriteUnauthorizedAsync(HttpContext http)
    {
        const string Message = "A valid API key is required, as 'x-api-key' or a bearer token.";

        if (IsMessagesRoute(http))
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.Unauthorized, Message).ConfigureAwait(false);
            return;
        }

        await WriteErrorAsync(http, InferenceErrorKind.Unauthorized, Message).ConfigureAwait(false);
    }

    private static bool IsMessagesRoute(HttpContext http)
        => http.Request.Path.StartsWithSegments("/v1/messages", StringComparison.Ordinal);
}
