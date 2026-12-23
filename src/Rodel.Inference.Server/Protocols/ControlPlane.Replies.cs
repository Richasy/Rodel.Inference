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

/// <summary>Writing an answer or a failure in the shape the addressed surface uses.</summary>
internal static partial class ControlPlane
{
    /// <summary>Where a handler records the model it resolved, so a failure can name it.</summary>
    private const string ModelKey = "rodel.model";

    /// <summary>
    /// The full explanation of a failure, for the log rather than for the caller.
    /// </summary>
    /// <remarks>
    /// The detail is folded in, and bounded. Dropping it is how a load failure came to be logged as
    /// <c>'…' failed to start.</c> while the backend had already said exactly which release asset
    /// was missing — the same defect this project already fixed once for the client-facing envelope,
    /// repeated on the channel whose entire job is to explain.
    /// </remarks>
    private static string Explain(InferenceError error)
    {
        const int Limit = 600;

        if (error.Detail is not { Length: > 0 } detail)
        {
            return error.Message;
        }

        var single = detail.ReplaceLineEndings(" ").Trim();
        return $"{error.Message} {(single.Length <= Limit ? single : single[..Limit] + "...")}";
    }

    private static async Task WriteMessagesErrorAsync(
        HttpContext http,
        InferenceErrorKind kind,
        string message)
        => await WriteMessagesErrorAsync(http, new InferenceError(kind, message)).ConfigureAwait(false);

    private static async Task WriteMessagesErrorAsync(HttpContext http, InferenceError error)
    {
        ServerLog.RequestFailed(
            Log,
            http.Request.Path.Value ?? "/",
            http.Items.TryGetValue(ModelKey, out var model) ? model as string ?? "-" : "-",
            error.Kind,
            Explain(error));

        http.Response.StatusCode = AnthropicError.StatusOf(error.Kind);
        http.Response.ContentType = "application/json";

        await JsonSerializer.SerializeAsync(
            http.Response.Body,
            AnthropicError.Envelope(error),
            AnthropicJson.Failure,
            http.RequestAborted).ConfigureAwait(false);
    }

    private static async Task WriteErrorAsync(HttpContext http, InferenceErrorKind kind, string message)
        => await WriteErrorAsync(http, new InferenceError(kind, message)).ConfigureAwait(false);

    private static async Task WriteErrorAsync(HttpContext http, InferenceError error)
    {
        ServerLog.RequestFailed(
            Log,
            http.Request.Path.Value ?? "/",
            http.Items.TryGetValue(ModelKey, out var model) ? model as string ?? "-" : "-",
            error.Kind,
            Explain(error));

        http.Response.StatusCode = OpenAiError.StatusOf(error.Kind);
        http.Response.ContentType = "application/json";

        await JsonSerializer.SerializeAsync(
            http.Response.Body,
            OpenAiError.Envelope(error),
            OpenAiJson.Failure,
            http.RequestAborted).ConfigureAwait(false);
    }

    private static async Task WriteJsonAsync<T>(
        HttpContext http,
        T value,
        System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
    {
        http.Response.ContentType = "application/json";
        await JsonSerializer.SerializeAsync(
            http.Response.Body,
            value,
            typeInfo,
            http.RequestAborted).ConfigureAwait(false);
    }
}
