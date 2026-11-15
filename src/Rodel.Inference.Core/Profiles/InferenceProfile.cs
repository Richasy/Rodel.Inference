// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// A named binding of a model to the way it should be loaded and talked to.
/// </summary>
/// <remarks>
/// <para>
/// This exists because no wire protocol can say how a model is loaded. Context length, layer
/// offload and cache width are decided when a worker starts, and OpenAI Chat Completions, OpenAI
/// Responses and Anthropic Messages have no field for any of them — so a client talking to the
/// daemon could only ever get the backend's defaults. A profile is the out-of-band binding that
/// closes that gap, and its name is what a client selects it by.
/// </para>
/// <para>
/// It is also the only place a load option can live such that it means the same thing in every
/// mode. ADR 0008 D11 declined to put these on the facade because a setting honoured in Embedded
/// mode and ignored in Client mode is worse than no setting, and pointed at <c>rin serve</c> as
/// where the decision belonged — which could not make it either. Resolving one name on both sides
/// is what makes the two agree.
/// </para>
/// </remarks>
public sealed record InferenceProfile
{
    /// <summary>The name a caller selects this by, taken from the file name.</summary>
    public required string Name { get; init; }

    /// <summary>The model reference this profile runs, as written in the document.</summary>
    public required string Model { get; init; }

    /// <summary>What this profile is for. Shown when listing; never sent to the model.</summary>
    /// <remarks>
    /// Deliberately unlike a character card's <c>description</c>, which is injected into the
    /// prompt. Two fields that both describe something, only one of which the model sees, would be
    /// indistinguishable on the page.
    /// </remarks>
    public string? Description { get; init; }

    /// <summary>The system prompt, or null when the document had no body before its first message.</summary>
    public string? System { get; init; }

    /// <summary>
    /// A fixed conversation prefix inserted ahead of the caller's messages on every request.
    /// </summary>
    /// <remarks>
    /// Stateless, exactly like <see cref="System"/> — the difference is only that a user/assistant
    /// pair teaches an output format in a way a system message cannot, which is what small local
    /// models need most. It is re-inserted on every request rather than seeded once, because a
    /// client replays its whole history and does not know the prefix exists.
    /// </remarks>
    public IReadOnlyList<ChatMessage> Messages { get; init; } = [];

    /// <summary>How the worker serving this profile is built.</summary>
    public ModelLoadOptions Load { get; init; } = new();

    /// <summary>Sampling values used wherever the caller's request left a field unset.</summary>
    public SamplingOptions? Sampling { get; init; }
}

/// <summary>Why a profile document could not be read.</summary>
/// <param name="Line">The one-based line the problem is on, or zero when it is the whole document.</param>
/// <param name="Message">What is wrong, in terms of what the author wrote.</param>
public sealed record ProfileParseError(int Line, string Message)
{
    /// <summary>Renders the error with the file it came from, for a console or an HTTP body.</summary>
    /// <param name="source">The file name or path to name.</param>
    /// <returns>One sentence naming the file, the line and the problem.</returns>
    public string Describe(string source) =>
        Line > 0 ? $"{source}({Line}): {Message}" : $"{source}: {Message}";
}
