using System.Net;

namespace Rodel.Inference.Server;

/// <summary>
/// Maps a canonical failure onto the Anthropic error envelope and an HTTP status.
/// </summary>
/// <remarks>
/// <para>
/// A separate map from <see cref="OpenAiError"/> rather than a translation of it. The two
/// vocabularies overlap but do not agree: Anthropic has no 502 and no 503, and answers "temporarily
/// cannot serve this" with 529 <c>overloaded_error</c>, which the official SDKs retry with
/// exponential backoff. Reusing the OpenAI status codes here would produce a body a client cannot
/// classify and a status its retry policy ignores.
/// </para>
/// <para>
/// Statuses and type names are taken from the published error reference, not from another
/// implementation.
/// </para>
/// </remarks>
internal static class AnthropicError
{
    /// <summary>Builds the envelope for a failure.</summary>
    /// <param name="error">The canonical failure.</param>
    /// <returns>The envelope.</returns>
    /// <remarks>
    /// The diagnostic detail is folded into the message rather than dropped, bounded because a
    /// worker's detail can be a log. Without it a caller is told "the worker returned 500" when the
    /// worker had already said exactly what was wrong.
    /// </remarks>
    public static AnthropicErrorEnvelopeDto Envelope(InferenceError error)
    {
        ArgumentNullException.ThrowIfNull(error);

        var message = error.Detail is { Length: > 0 } detail
            ? $"{error.Message} {Trim(detail)}"
            : error.Message;

        return new AnthropicErrorEnvelopeDto
        {
            Error = new AnthropicErrorBodyDto { Type = TypeOf(error.Kind), Message = message },
        };
    }

    /// <summary>Builds an envelope for a rejection that never reached a worker.</summary>
    /// <param name="kind">How to classify it.</param>
    /// <param name="message">What to tell the caller.</param>
    /// <returns>The envelope.</returns>
    public static AnthropicErrorEnvelopeDto Envelope(InferenceErrorKind kind, string message)
        => new() { Error = new AnthropicErrorBodyDto { Type = TypeOf(kind), Message = message } };

    /// <summary>The HTTP status a failure is reported with.</summary>
    /// <param name="kind">The classification.</param>
    /// <returns>The status code.</returns>
    public static int StatusOf(InferenceErrorKind kind) => kind switch
    {
        InferenceErrorKind.InvalidRequest => (int)HttpStatusCode.BadRequest,
        InferenceErrorKind.ModelNotFound => (int)HttpStatusCode.NotFound,
        InferenceErrorKind.Unauthorized => (int)HttpStatusCode.Unauthorized,

        // 529 rather than 503. It is the status the specification assigns to "temporarily
        // overloaded", and the official SDKs retry it; 503 is not in the vocabulary at all and a
        // client would treat it as an unclassified transport failure.
        InferenceErrorKind.ModelLoadFailed => Overloaded,
        InferenceErrorKind.Overloaded => Overloaded,

        // A crashed worker is an internal fault of this service, which is what api_error means.
        // Anthropic has no gateway status, so 502 would again be outside the vocabulary.
        _ => (int)HttpStatusCode.InternalServerError,
    };

    private const int Overloaded = 529;

    private static string TypeOf(InferenceErrorKind kind) => kind switch
    {
        InferenceErrorKind.InvalidRequest => "invalid_request_error",
        InferenceErrorKind.ModelNotFound => "not_found_error",
        InferenceErrorKind.Unauthorized => "authentication_error",
        InferenceErrorKind.ModelLoadFailed => "overloaded_error",
        InferenceErrorKind.Overloaded => "overloaded_error",
        _ => "api_error",
    };

    private static string Trim(string detail)
    {
        const int Limit = 400;
        var single = detail.ReplaceLineEndings(" ").Trim();
        return single.Length <= Limit ? single : single[..Limit] + "...";
    }
}
