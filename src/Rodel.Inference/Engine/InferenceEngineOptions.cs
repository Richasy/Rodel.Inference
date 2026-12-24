// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>How an engine is serving requests.</summary>
public enum InferenceMode
{
    /// <summary>Attached to a service that was already running.</summary>
    /// <remarks>
    /// The model is loaded once for the whole machine. Two applications open at the same time share
    /// one resident copy instead of holding one each.
    /// </remarks>
    Client,

    /// <summary>The control plane is hosted inside this process.</summary>
    /// <remarks>
    /// Inference still happens in a separate worker process. "Embedded" describes where the
    /// scheduling lives, never where the model is executed: a native fault in an inference kernel
    /// must not be able to terminate the application that embedded it.
    /// </remarks>
    Embedded,
}

/// <summary>What decided the endpoint an engine looked at.</summary>
/// <remarks>
/// The two explicit origins and the two probed ones behave differently on failure, which is the one
/// rule this whole resolution has: something a caller <em>stated</em> is never quietly worked
/// around, and something merely <em>looked for</em> is.
/// </remarks>
public enum EndpointOrigin
{
    /// <summary>Nothing named an endpoint, so the well-known one was tried.</summary>
    Default,

    /// <summary>A running daemon recorded where it could be reached.</summary>
    DaemonRegistration,

    /// <summary>An environment variable named it.</summary>
    Environment,

    /// <summary>The caller passed it to <see cref="InferenceEngineOptions"/>.</summary>
    CallerOptions,
}

/// <summary>An endpoint and the reason it has that value.</summary>
/// <param name="Endpoint">Where a client would connect.</param>
/// <param name="Origin">What decided it.</param>
/// <param name="Source">A human-readable description of the origin, such as the variable name.</param>
public sealed record ResolvedEndpoint(Uri Endpoint, EndpointOrigin Origin, string Source)
{
    /// <summary>Whether a caller stated this endpoint rather than it being looked for.</summary>
    /// <remarks>
    /// An explicit endpoint that does not answer is an error, because the alternative is an
    /// application silently hosting its own engine while its author believes it is talking to the
    /// service they configured — and paying for a second copy of the weights to find out.
    /// </remarks>
    public bool IsExplicit => Origin is EndpointOrigin.Environment or EndpointOrigin.CallerOptions;

    /// <inheritdoc />
    public override string ToString() =>
        Origin is EndpointOrigin.Default ? Endpoint.ToString() : $"{Endpoint} (from {Source})";
}

/// <summary>The mode an engine resolved, and why.</summary>
/// <param name="Mode">Which of the two paths is serving requests.</param>
/// <param name="Endpoint">The daemon this engine attached to, or null in <see cref="InferenceMode.Embedded"/>.</param>
/// <param name="Explanation">One sentence a person can act on.</param>
/// <remarks>
/// Reported rather than merely decided. No comparable SDK exposes which mode it chose — Foundry
/// Local, LM Studio, OllamaSharp and LLamaSharp all surface an endpoint at most — and the cost of
/// not knowing is specific here: an application that believes it attached to the service, but is
/// really hosting its own engine, holds a second copy of the model in memory with nothing on screen
/// to say so.
/// </remarks>
public sealed record ModeResolution(InferenceMode Mode, ResolvedEndpoint? Endpoint, string Explanation)
{
    /// <inheritdoc />
    public override string ToString() => Explanation;
}

/// <summary>How an <see cref="InferenceEngine"/> should be created.</summary>
public sealed record InferenceEngineOptions
{
    /// <summary>The environment variable naming the service to attach to.</summary>
    public const string EndpointVariable = "RODEL_INFERENCE_ENDPOINT";

    /// <summary>The environment variable holding the token a keyed service requires.</summary>
    public const string ApiKeyVariable = "RODEL_INFERENCE_API_KEY";

    /// <summary>
    /// The service to attach to.
    /// </summary>
    /// <remarks>
    /// Stating this makes attaching mandatory: if nothing answers here, creation fails rather than
    /// falling back to hosting an engine in this process.
    /// </remarks>
    public Uri? Endpoint { get; init; }

    /// <summary>
    /// Which mode to use, or null to decide by looking.
    /// </summary>
    /// <remarks>
    /// Null is the intended value and is what the two-mode promise means: attach if a service is
    /// there, host if it is not. Setting it turns off the looking — <see cref="InferenceMode.Client"/>
    /// fails when nothing answers instead of hosting, and <see cref="InferenceMode.Embedded"/> hosts
    /// without looking at all.
    /// </remarks>
    public InferenceMode? Mode { get; init; }

    /// <summary>The bearer token a service requires, when it was started with one.</summary>
    public string? ApiKey { get; init; }

    /// <summary>
    /// An HTTP client to use in <see cref="InferenceMode.Client"/>, or null to create one.
    /// </summary>
    /// <remarks>
    /// A client passed in here is not disposed with the engine. Disposing something the caller
    /// created and may still be using is the ownership mistake every comparable library avoids by
    /// disposing only what it made itself.
    /// </remarks>
    public HttpClient? HttpClient { get; init; }
}
