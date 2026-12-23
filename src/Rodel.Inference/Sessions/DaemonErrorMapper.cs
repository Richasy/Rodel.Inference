// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Net;
using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Maps pre-stream HTTP failures, SSE stream error envelopes, and protocol violations onto
/// canonical <see cref="InferenceError"/> values and <see cref="ModelLoadException"/> instances.
/// </summary>
internal static class DaemonErrorMapper
{
    public static InferenceErrorKind MapHttpStatus(HttpStatusCode status, bool modelCollection = false) =>
        (int)status switch
        {
            400 => InferenceErrorKind.InvalidRequest,
            401 or 403 => InferenceErrorKind.Unauthorized,
            404 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.ModelNotFound,
            429 => InferenceErrorKind.Overloaded,
            502 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.WorkerCrashed,
            503 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.ModelLoadFailed,
            _ => InferenceErrorKind.Internal,
        };

    public static InferenceErrorKind MapErrorType(
        string? type,
        InferenceErrorKind fallback = InferenceErrorKind.Internal) =>
        type switch
        {
            "invalid_request_error" => InferenceErrorKind.InvalidRequest,
            "not_found_error" => InferenceErrorKind.ModelNotFound,
            "authentication_error" => InferenceErrorKind.Unauthorized,
            "rate_limit_error" or "overloaded_error" => InferenceErrorKind.Overloaded,
            "worker_crashed" => InferenceErrorKind.WorkerCrashed,
            "model_load_failed" => InferenceErrorKind.ModelLoadFailed,
            _ => fallback,
        };

    public static InferenceError FromErrorEnvelope(
        HttpStatusCode status,
        WireErrorEnvelope? envelope,
        bool modelCollection = false)
    {
        var statusKind = MapHttpStatus(status, modelCollection);
        var kind = modelCollection
            && status is HttpStatusCode.NotFound or HttpStatusCode.BadGateway or HttpStatusCode.ServiceUnavailable
            ? InferenceErrorKind.Internal
            : statusKind is not InferenceErrorKind.Internal
                ? statusKind
                : MapErrorType(envelope?.Error?.Type, statusKind);

        var message = envelope?.Error?.Message is { Length: > 0 } reported
            ? reported
            : $"The service answered {(int)status}.";

        return new InferenceError(kind, message);
    }

    public static InferenceError FromStreamError(string? type, string? message) =>
        new(
            MapErrorType(type),
            message is { Length: > 0 } reported ? reported : "The service reported a failure.");

    public static InferenceError FromMalformedStreamFrame(string detail) =>
        new(
            InferenceErrorKind.Internal,
            "The service returned a malformed stream frame.",
            detail);

    public static InferenceError FromTruncatedStream() =>
        new(
            InferenceErrorKind.WorkerCrashed,
            "The service closed the response before it was complete.");

    public static InferenceError FromTransportException(Exception failure)
    {
        ArgumentNullException.ThrowIfNull(failure);
        return new InferenceError(
            InferenceErrorKind.WorkerCrashed,
            "The connection to the service was interrupted.",
            failure.Message);
    }

    public static async ValueTask ThrowIfFailedAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken,
        bool modelCollection = false)
    {
        ArgumentNullException.ThrowIfNull(response);

        if (response.IsSuccessStatusCode)
        {
            return;
        }

        // Read the daemon's own structured error envelope when present rather than hiding it
        // behind a bare status code.
        WireErrorEnvelope? envelope = null;
        try
        {
            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                envelope = await JsonSerializer
                    .DeserializeAsync(stream, ClientWireContext.Default.WireErrorEnvelope, cancellationToken)
                    .ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is JsonException or IOException or HttpRequestException)
        {
            // Fall through to status-derived error classification.
        }

        throw new ModelLoadException(FromErrorEnvelope(response.StatusCode, envelope, modelCollection));
    }

    public static ModelLoadException InvalidModelListing(string detail) =>
        new(new InferenceError(
            InferenceErrorKind.Internal,
            "The service returned an invalid model listing.",
            detail));

    public static ModelLoadException InvalidModelLookup(string detail) =>
        new(new InferenceError(
            InferenceErrorKind.Internal,
            "The service returned an invalid model lookup response.",
            detail));

    public static ModelLoadException InvalidEmbeddings(string message) =>
        new(new InferenceError(InferenceErrorKind.Internal, message));
}
