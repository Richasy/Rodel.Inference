// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>Classification of an inference failure, chosen so every adapter can map it to a status code.</summary>
public enum InferenceErrorKind
{
    /// <summary>The request was malformed or asked for an unsupported capability.</summary>
    InvalidRequest,

    /// <summary>The requested model is not present in the store.</summary>
    ModelNotFound,

    /// <summary>The model exists but could not be loaded, for example it did not fit in memory.</summary>
    ModelLoadFailed,

    /// <summary>The worker process exited unexpectedly while serving the request.</summary>
    WorkerCrashed,

    /// <summary>The server is at capacity and shed the request rather than queueing it unboundedly.</summary>
    Overloaded,

    /// <summary>The caller is not authorized.</summary>
    Unauthorized,

    /// <summary>An unclassified internal failure.</summary>
    Internal,
}

/// <summary>
/// A failure surfaced through <see cref="InferenceEvent.Failed"/>.
/// </summary>
/// <remarks>
/// Errors are part of the canonical stream rather than exceptions thrown out of the enumerator so a
/// failure that occurs mid-stream, after tokens have already been sent, stays expressible. Throwing
/// at that point would leave the wire protocol in an undefined state.
/// </remarks>
/// <param name="Kind">Classification used to derive the protocol status code.</param>
/// <param name="Message">Human-readable description, safe to return to the caller.</param>
/// <param name="Detail">Optional diagnostic context, such as worker stderr, for logs.</param>
public sealed record InferenceError(InferenceErrorKind Kind, string Message, string? Detail = null);
