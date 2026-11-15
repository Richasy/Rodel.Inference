// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Server;

/// <summary>
/// Whether a model's reasoning is shown alongside its answer.
/// </summary>
/// <remarks>
/// <para>
/// One setting with three values rather than two boolean flags. A <c>--hide-thinking</c> beside a
/// <c>--show-thinking</c> would be two knobs on one axis that can be given together, and the rule
/// resolving that contradiction would exist only because both were offered — the shape this
/// repository already paid for once with a precedence tier.
/// </para>
/// <para>
/// The default is <see cref="Auto"/> because the two destinations want opposite things. A terminal
/// wants to see the model working; a file wants the answer, and <c>rin run model "p" &gt; answer.md</c>
/// is asking for something it can use. Anyone archiving the reasoning says so with
/// <see cref="Always"/>.
/// </para>
/// </remarks>
internal enum ThinkingDisplay
{
    /// <summary>Show it on a terminal, and never in a redirected stream.</summary>
    Auto,

    /// <summary>Show it wherever the answer goes, a redirected file included.</summary>
    Always,

    /// <summary>Never show it. The spinner then runs for the whole reasoning phase.</summary>
    Never,
}

/// <summary>Resolves what a run should do with reasoning.</summary>
internal static class ThinkingDisplayPolicy
{
    /// <summary>
    /// Decides whether reasoning content is written.
    /// </summary>
    /// <param name="mode">What the caller asked for.</param>
    /// <param name="rendering">Whether output is going to a terminal rather than being redirected.</param>
    /// <returns>True when reasoning content should be written.</returns>
    public static bool ShouldShow(ThinkingDisplay mode, bool rendering) => mode switch
    {
        ThinkingDisplay.Always => true,
        ThinkingDisplay.Never => false,
        _ => rendering,
    };

    /// <summary>
    /// Chooses the word the spinner shows while nothing has arrived yet.
    /// </summary>
    /// <param name="capabilities">What the model declares it can do.</param>
    /// <returns>The label.</returns>
    /// <remarks>
    /// Taken from the model rather than from the stream, because the spinner's whole life is the
    /// window before the first event: by the time a <c>ReasoningDelta</c> could confirm it, there is
    /// nothing left to label. <see cref="ModelCapabilities.Reasoning"/> is read from the GGUF and is
    /// already known when the request is sent.
    /// </remarks>
    public static string SpinnerLabel(ModelCapabilities capabilities) =>
        capabilities.HasFlag(ModelCapabilities.Reasoning) ? "thinking" : "generating";
}
