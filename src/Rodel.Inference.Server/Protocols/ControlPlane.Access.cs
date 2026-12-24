// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Deciding whether a request is allowed to reach a handler.</summary>
internal static partial class ControlPlane
{
    /// <summary>Rejects browser cross-site requests and loopback DNS rebinding before authorization, body parsing or scheduling.</summary>
    internal static async Task GuardRequestAsync(HttpContext http, RequestDelegate next, bool loopbackOnly, string? key)
    {
        var request = http.Request;
        if (loopbackOnly && !IsLoopbackHost(request.Host.Host))
        {
            await WriteRequestRejectionAsync(http, StatusCodes.Status403Forbidden, "A loopback listener requires a localhost or loopback IP Host header.").ConfigureAwait(false);
            return;
        }

        if (request.Headers["Sec-Fetch-Site"].ToString().Equals("cross-site", StringComparison.OrdinalIgnoreCase)
            || request.Headers.TryGetValue("Origin", out var origins) && (origins.Count != 1 || !IsSameOrigin(origins.ToString(), request)))
        {
            await WriteRequestRejectionAsync(http, StatusCodes.Status403Forbidden, "Cross-origin browser requests are not allowed. Connect through a trusted server-side client.").ConfigureAwait(false);
            return;
        }

        if (key is { Length: > 0 } && !IsAuthorized(http, key))
        {
            await WriteUnauthorizedAsync(http).ConfigureAwait(false);
            return;
        }

        if (HttpMethods.IsPost(request.Method) && !request.HasJsonContentType())
        {
            await WriteRequestRejectionAsync(http, StatusCodes.Status415UnsupportedMediaType, "POST requests require an application/json or application/*+json Content-Type.").ConfigureAwait(false);
            return;
        }

        await next(http).ConfigureAwait(false);
    }

    private static bool IsLoopbackHost(string host)
        => host.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            || IPAddress.TryParse(host.Trim('[', ']'), out var address)
            && IPAddress.IsLoopback(address.IsIPv4MappedToIPv6 ? address.MapToIPv4() : address);

    private static bool IsSameOrigin(string value, HttpRequest request)
        => Uri.TryCreate(value, UriKind.Absolute, out var origin)
            && origin.Scheme is "http" or "https"
            && origin.UserInfo.Length == 0 && origin.AbsolutePath == "/" && origin.Query.Length == 0 && origin.Fragment.Length == 0
            && origin.Scheme.Equals(request.Scheme, StringComparison.OrdinalIgnoreCase)
            && origin.Host.Trim('[', ']').Equals(request.Host.Host.Trim('[', ']'), StringComparison.OrdinalIgnoreCase)
            && origin.Port == (request.Host.Port ?? (request.IsHttps ? 443 : 80));

    private static async Task WriteRequestRejectionAsync(HttpContext http, int status, string message)
    {
        http.Response.StatusCode = status;
        var error = new InferenceError(InferenceErrorKind.InvalidRequest, message);
        if (IsMessagesRoute(http))
            await WriteJsonAsync(http, AnthropicError.Envelope(error), AnthropicJson.Failure).ConfigureAwait(false);
        else
            await WriteJsonAsync(http, OpenAiError.Envelope(error), OpenAiJson.Failure).ConfigureAwait(false);
    }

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
