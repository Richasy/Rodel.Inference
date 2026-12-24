// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// One event in the canonical inference stream.
/// </summary>
/// <remarks>
/// <para>
/// This is the single internal representation every backend produces and every wire protocol is
/// translated from. Without it, each backend would have to speak OpenAI Chat Completions, OpenAI
/// Responses and Anthropic Messages directly, which multiplies backends by protocols. With it, a
/// backend emits this stream once and each adapter renders it independently.
/// </para>
/// <para>
/// The hierarchy is closed: <see cref="InferenceEvent"/> has a private constructor, so only the
/// nested types declared here can derive from it. Adapters may therefore switch exhaustively.
/// </para>
/// </remarks>
public abstract record InferenceEvent
{
    private InferenceEvent()
    {
    }

    /// <summary>Emitted exactly once, before any content, when the worker accepts the request.</summary>
    /// <param name="ResponseId">Stable identifier echoed by every protocol adapter.</param>
    /// <param name="Model">The model that is actually serving the request.</param>
    /// <param name="CreatedAt">Server-side creation timestamp.</param>
    public sealed record Started(string ResponseId, ModelId Model, DateTimeOffset CreatedAt) : InferenceEvent;

    /// <summary>An incremental chunk of user-visible output text.</summary>
    /// <param name="Text">The delta, never the accumulated text.</param>
    public sealed record TextDelta(string Text) : InferenceEvent;

    /// <summary>
    /// An incremental chunk of model reasoning, kept separate from <see cref="TextDelta"/>.
    /// </summary>
    /// <remarks>
    /// Reasoning is a distinct channel rather than a flag on the text delta because the protocols
    /// disagree on how to surface it: Anthropic uses thinking blocks, OpenAI Responses uses reasoning
    /// items, and Chat Completions has no first-class slot at all. Merging the two channels would
    /// make the difference unrecoverable downstream.
    /// </remarks>
    /// <param name="Text">The delta, never the accumulated text.</param>
    public sealed record ReasoningDelta(string Text) : InferenceEvent;

    /// <summary>Announces a tool call before any of its arguments have been produced.</summary>
    /// <param name="CallId">Identifier correlating the subsequent argument deltas and the result.</param>
    /// <param name="Index">Position of this call within the response, for parallel tool calls.</param>
    /// <param name="ToolName">The tool the model chose to invoke.</param>
    public sealed record ToolCallStarted(string CallId, int Index, string ToolName) : InferenceEvent;

    /// <summary>
    /// An incremental chunk of a tool call's JSON arguments.
    /// </summary>
    /// <remarks>
    /// Arguments stream as fragments rather than arriving whole, because OpenAI-compatible clients
    /// expect incremental <c>function.arguments</c> deltas. Buffering until the call is complete and
    /// emitting one chunk is a common source of client incompatibility.
    /// </remarks>
    /// <param name="CallId">The call these arguments belong to.</param>
    /// <param name="ArgumentsJson">A fragment of the JSON argument object; not independently parsable.</param>
    public sealed record ToolCallArgumentsDelta(string CallId, string ArgumentsJson) : InferenceEvent;

    /// <summary>Marks a tool call as fully specified.</summary>
    /// <param name="CallId">The call that is now complete.</param>
    public sealed record ToolCallCompleted(string CallId) : InferenceEvent;

    /// <summary>Token accounting for the request.</summary>
    /// <param name="Usage">The counts observed so far, or the final counts when emitted before completion.</param>
    public sealed record UsageReported(InferenceUsage Usage) : InferenceEvent;

    /// <summary>Terminal event for a request that produced a result.</summary>
    /// <param name="Reason">Why generation stopped.</param>
    /// <param name="Usage">Final token accounting, when the worker reported it.</param>
    public sealed record Completed(InferenceFinishReason Reason, InferenceUsage? Usage) : InferenceEvent;

    /// <summary>Terminal event for a request that failed.</summary>
    /// <param name="Error">The failure, shaped so adapters can render a protocol-correct error body.</param>
    public sealed record Failed(InferenceError Error) : InferenceEvent;
}
