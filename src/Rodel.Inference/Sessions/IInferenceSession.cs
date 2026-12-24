// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// The one seam between "attached to a service" and "hosting the engine here".
/// </summary>
/// <remarks>
/// <para>
/// Both implementations yield the same canonical <see cref="InferenceEvent"/> stream, and that is
/// the whole point of the seam. Everything a consumer sees is rendered above this line, from those
/// events, by one translator — so the two modes cannot drift into behaving differently without the
/// translator itself changing. The alternative, translating the wire format straight into the
/// consumer-facing types in client mode, would have meant two independent renderings of the same
/// conversation kept in agreement by discipline alone.
/// </para>
/// <para>
/// Small on purpose. Anything that can be answered above this line belongs above it.
/// </para>
/// </remarks>
internal interface IInferenceSession : IAsyncDisposable
{
    /// <summary>Where this session is talking to, or null when it hosts the engine itself.</summary>
    Uri? Endpoint { get; }

    /// <summary>Every model this session can serve.</summary>
    /// <param name="cancellationToken">Cancels the lookup.</param>
    /// <returns>Model references, in the form a caller passes back in.</returns>
    ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// Verifies that a single target is available for the requested worker purpose without scanning
    /// the entire catalog.
    /// </summary>
    /// <param name="model">The model reference or profile name.</param>
    /// <param name="purpose">What the target will be asked to serve.</param>
    /// <param name="cancellationToken">Cancels the lookup.</param>
    /// <returns>A task that completes when the target is available.</returns>
    ValueTask EnsureAvailableAsync(
        string model,
        WorkerPurpose purpose,
        CancellationToken cancellationToken = default);

    /// <summary>Runs one request, yielding the canonical event stream.</summary>
    /// <param name="model">The model to serve it.</param>
    /// <param name="request">The conversation and its parameters.</param>
    /// <param name="cancellationToken">Cancels generation, not merely the enumeration.</param>
    /// <returns>The canonical events.</returns>
    IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>Embeds a batch of texts.</summary>
    /// <param name="model">The model to serve it.</param>
    /// <param name="request">The texts to embed.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>One vector per input, in the order asked for.</returns>
    ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>Synthesizes speech with one model.</summary>
    /// <param name="model">The model to serve it.</param>
    /// <param name="request">Text, voice and sampling controls.</param>
    /// <param name="cancellationToken">Cancels synthesis and stops worker computation.</param>
    /// <returns>Encoded audio and measured durations.</returns>
    ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        string model,
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default);
}
