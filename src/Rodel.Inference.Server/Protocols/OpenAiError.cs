using System.Net;

namespace Rodel.Inference.Server;

/// <summary>
/// Maps a canonical failure onto the OpenAI error envelope and an HTTP status.
/// </summary>
/// <remarks>
/// One mapping, used by every route, so a client sees the same shape whatever failed. The envelope
/// keeps <c>param</c> and <c>code</c> present-but-null rather than omitting them, because that is
/// what the specification describes and what strict client deserializers expect.
/// </remarks>
internal static class OpenAiError
{
    /// <summary>Builds the envelope for a failure.</summary>
    /// <param name="error">The canonical failure.</param>
    /// <returns>The envelope.</returns>
    /// <remarks>
    /// The diagnostic detail is folded into the message rather than dropped. Without it a caller
    /// asking an embedding model to chat is told only "Worker returned 500", when the worker said
    /// exactly what was wrong. It is bounded because a worker's detail can be a log.
    /// </remarks>
    public static ErrorEnvelopeDto Envelope(InferenceError error)
    {
        ArgumentNullException.ThrowIfNull(error);

        var message = error.Detail is { Length: > 0 } detail
            ? $"{error.Message} {Trim(detail)}"
            : error.Message;

        return new ErrorEnvelopeDto
        {
            Error = new ErrorBodyDto
            {
                Message = message,
                Type = TypeOf(error.Kind),
            },
        };
    }

    private static string Trim(string detail)
    {
        const int Limit = 400;
        var single = detail.ReplaceLineEndings(" ").Trim();
        return single.Length <= Limit ? single : single[..Limit] + "...";
    }

    /// <summary>Builds an envelope for a rejection that never reached a worker.</summary>
    /// <param name="kind">How to classify it.</param>
    /// <param name="message">What to tell the caller.</param>
    /// <returns>The envelope.</returns>
    public static ErrorEnvelopeDto Envelope(InferenceErrorKind kind, string message)
        => new() { Error = new ErrorBodyDto { Message = message, Type = TypeOf(kind) } };

    /// <summary>The HTTP status a failure is reported with.</summary>
    /// <param name="kind">The classification.</param>
    /// <returns>The status code.</returns>
    public static int StatusOf(InferenceErrorKind kind) => kind switch
    {
        InferenceErrorKind.InvalidRequest => (int)HttpStatusCode.BadRequest,
        InferenceErrorKind.ModelNotFound => (int)HttpStatusCode.NotFound,
        InferenceErrorKind.Unauthorized => (int)HttpStatusCode.Unauthorized,

        // A model that did not fit is a condition of the machine right now, not a malformed
        // request, so it is retryable rather than a client mistake.
        InferenceErrorKind.ModelLoadFailed => (int)HttpStatusCode.ServiceUnavailable,
        InferenceErrorKind.Overloaded => (int)HttpStatusCode.ServiceUnavailable,
        InferenceErrorKind.WorkerCrashed => (int)HttpStatusCode.BadGateway,
        _ => (int)HttpStatusCode.InternalServerError,
    };

    private static string TypeOf(InferenceErrorKind kind) => kind switch
    {
        InferenceErrorKind.InvalidRequest => "invalid_request_error",
        InferenceErrorKind.ModelNotFound => "not_found_error",
        InferenceErrorKind.Unauthorized => "authentication_error",
        _ => "api_error",
    };
}
