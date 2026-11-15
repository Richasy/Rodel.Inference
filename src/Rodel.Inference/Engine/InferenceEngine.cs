// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Local model inference for an application: one API, whether a service is running or not.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="CreateAsync"/> attaches to a service that is already running, and otherwise hosts the
/// engine in the calling process. Attaching is preferred wherever possible because it is what stops
/// two applications open at the same time from each holding their own copy of an 8B model.
/// </para>
/// <para>
/// The mode is transparent but never hidden: <see cref="Mode"/>, <see cref="Endpoint"/> and
/// <see cref="Resolution"/> say which path was taken and why. No comparable SDK reports this, and
/// the cost of not knowing is concrete — an application that believes it attached, but is really
/// hosting its own engine, pays twice for the same weights with nothing on screen to say so.
/// </para>
/// <para>
/// No service is ever started. Hosting in-process is the answer to "nothing is running", not a
/// reason to spawn a background daemon the user did not ask for; ollama
/// <a href="https://github.com/ollama/ollama/issues/8783">#8783</a> is 28 people objecting to
/// exactly that.
/// </para>
/// <example>
/// <code>
/// await using var engine = await InferenceEngine.CreateAsync();
/// var chat = await engine.GetChatClientAsync("hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");
///
/// await foreach (var update in chat.GetStreamingResponseAsync("Hello"))
/// {
///     Console.Write(update.Text);
/// }
/// </code>
/// </example>
/// </remarks>
public sealed class InferenceEngine : IAsyncDisposable
{
    /// <summary>
    /// How long the handshake waits before concluding nothing is there.
    /// </summary>
    /// <remarks>
    /// Not configurable, and it rarely matters: a service that is not running refuses the connection
    /// immediately, so this only bounds the case of an address that accepts and never answers. A
    /// knob here would be a knob for a case nobody has.
    /// </remarks>
    private static readonly TimeSpan HandshakeTimeout = TimeSpan.FromSeconds(5);

    private readonly IInferenceSession _session;

    private InferenceEngine(IInferenceSession session, ModeResolution resolution)
    {
        _session = session;
        Resolution = resolution;
    }

    /// <summary>Which path is serving requests.</summary>
    public InferenceMode Mode => Resolution.Mode;

    /// <summary>The service this engine attached to, or null when it hosts the engine itself.</summary>
    public Uri? Endpoint => Resolution.Endpoint?.Endpoint;

    /// <summary>The mode, the endpoint and the reason for both.</summary>
    public ModeResolution Resolution { get; }

    /// <summary>
    /// Creates an engine, attaching to a running service when there is one.
    /// </summary>
    /// <param name="options">How to create it; the default looks for a service and hosts one if absent.</param>
    /// <param name="cancellationToken">Cancels the handshake.</param>
    /// <returns>The engine.</returns>
    /// <exception cref="InvalidOperationException">
    /// A service was named or required and did not answer, or a configured endpoint is unusable. An
    /// endpoint somebody stated is never quietly worked around.
    /// </exception>
    public static async Task<InferenceEngine> CreateAsync(
        InferenceEngineOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new InferenceEngineOptions();

        var apiKey = options.ApiKey is { Length: > 0 } stated
            ? stated
            : Environment.GetEnvironmentVariable(InferenceEngineOptions.ApiKeyVariable);

        var borrowed = options.HttpClient;

        // Built on the first probe, once the endpoint being tried is known. A daemon on this
        // machine must not be reached through a proxy — .NET's environment proxy consults NO_PROXY
        // and nothing else, so HTTP_PROXY or ALL_PROXY would otherwise route a loopback service
        // through it — while a stated remote endpoint must keep the proxy, because reaching it is
        // what a proxy is for. Resolution produces exactly one candidate, so this happens once.
        HttpClient? created = null;
        HttpClient Client(Uri endpoint) => borrowed ?? (created ??= CreateHttpClient(endpoint));

        try
        {
            var (resolution, failure) = await EngineResolution.DecideAsync(
                options,
                Environment.GetEnvironmentVariable,
                token => DaemonRegistration.ReadAsync(cancellationToken: token),
                (endpoint, token) => ShakeHandsAsync(Client(endpoint.Endpoint), endpoint.Endpoint, apiKey, token),
                cancellationToken).ConfigureAwait(false);

            if (failure is not null || resolution is null)
            {
                Cleanup(created, borrowed);
                throw new InvalidOperationException(failure ?? "The inference mode could not be resolved.");
            }

            if (resolution.Mode is InferenceMode.Client)
            {
                var endpoint = resolution.Endpoint!.Endpoint;
                var client = ClientSession.Create(
                    endpoint,
                    apiKey,
                    Client(endpoint),
                    ownsHttp: borrowed is null);

                return new InferenceEngine(client, resolution);
            }

            var embedded = await EmbeddedSession.CreateAsync(cancellationToken).ConfigureAwait(false);

            // Created only for the handshake and not needed again. A client the caller supplied is
            // theirs and is left alone.
            if (borrowed is null)
            {
                created?.Dispose();
            }

            return new InferenceEngine(embedded, resolution);
        }
        catch when (Cleanup(created, borrowed))
        {
            throw;
        }
    }

    /// <summary>
    /// Lists the models this engine can serve.
    /// </summary>
    /// <param name="cancellationToken">Cancels the lookup.</param>
    /// <returns>Model references, in the form <see cref="GetChatClientAsync"/> takes.</returns>
    /// <remarks>
    /// The store in Embedded mode, and whatever the attached service holds in Client mode — an
    /// application should not have to know which. Only models already present are listed; nothing
    /// here starts a download, because a multi-gigabyte transfer is an explicit act.
    /// </remarks>
    public async Task<IReadOnlyList<string>> GetModelsAsync(CancellationToken cancellationToken = default)
        => await _session.ListModelsAsync(cancellationToken).ConfigureAwait(false);

    /// <summary>
    /// Produces a chat client for one model.
    /// </summary>
    /// <param name="model">A stored model reference, or an absolute GGUF file path in Embedded mode.</param>
    /// <param name="cancellationToken">Cancels the availability check.</param>
    /// <returns>A leaf client, ready to be wrapped in a <c>Microsoft.Extensions.AI</c> pipeline.</returns>
    /// <exception cref="ModelLoadException">The model is not available to this engine.</exception>
    /// <remarks>
    /// Availability is checked now rather than on the first message. A model that is not there is
    /// the most common mistake there is, and reporting it while the caller is still looking at the
    /// line that named it beats surfacing it mid-conversation.
    /// </remarks>
    public async Task<IChatClient> GetChatClientAsync(
        string model,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        if (Path.IsPathFullyQualified(model))
        {
            return await GetChatClientFromFilesAsync(new ModelArtifacts(model), cancellationToken).ConfigureAwait(false);
        }

        await EnsureAvailableAsync(model, cancellationToken).ConfigureAwait(false);
        return new InferenceChatClient(_session, model);
    }

    /// <summary>Produces an Embedded chat client for caller-owned GGUF files, without importing them into the store.</summary>
    /// <param name="artifacts">Absolute paths to existing weights and an optional projector.</param>
    /// <param name="cancellationToken">Cancels resolving and hashing the files.</param>
    /// <returns>A borrowed client using the same scheduler and worker ownership as stored models.</returns>
    /// <remarks>
    /// Files remain caller-owned and must not be changed while the client is in use. Each binding
    /// records their content identity; obtaining another client after replacement resolves new bytes.
    /// Paths are never forwarded to a daemon, which owns a different filesystem and model store.
    /// </remarks>
    public Task<IChatClient> GetChatClientFromFilesAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken = default)
        => GetChatClientFromFilesWithOptionsAsync(artifacts, new ModelLoadOptions(), cancellationToken);

    /// <summary>Produces an Embedded chat client for a stored model or absolute GGUF file with explicit worker load settings.</summary>
    /// <param name="model">A stored reference or absolute weights path.</param>
    /// <param name="options">Context size and other load settings; changing them may require a different worker.</param>
    /// <param name="cancellationToken">Cancels availability and artifact resolution.</param>
    /// <returns>A borrowed client; engine disposal still owns worker cleanup.</returns>
    public async Task<IChatClient> GetChatClientWithOptionsAsync(string model, ModelLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Purpose != WorkerPurpose.Generate)
        {
            throw new ArgumentException("Chat clients require generation load settings.", nameof(options));
        }

        if (Path.IsPathFullyQualified(model))
        {
            return await GetChatClientFromFilesWithOptionsAsync(new ModelArtifacts(model), options, cancellationToken).ConfigureAwait(false);
        }

        if (_session is not EmbeddedSession embedded)
        {
            throw new InvalidOperationException("Explicit model load settings require an Embedded engine.");
        }

        await EnsureAvailableAsync(model, cancellationToken).ConfigureAwait(false);
        var key = await embedded.RegisterModelAsync(model, options, cancellationToken).ConfigureAwait(false);
        return new InferenceChatClient(_session, key, model);
    }

    /// <summary>Produces an Embedded local-artifact client with explicit worker load settings, without importing files.</summary>
    /// <param name="artifacts">Absolute weights and optional projector paths.</param>
    /// <param name="options">Worker load settings, including the caller's context-memory budget.</param>
    /// <param name="cancellationToken">Cancels artifact resolution.</param>
    /// <returns>A borrowed client using the shared engine scheduler.</returns>
    public async Task<IChatClient> GetChatClientFromFilesWithOptionsAsync(
        ModelArtifacts artifacts, ModelLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Purpose != WorkerPurpose.Generate)
        {
            throw new ArgumentException("Chat clients require generation load settings.", nameof(options));
        }

        if (_session is not EmbeddedSession embedded)
        {
            throw new InvalidOperationException("Local model files require an explicitly Embedded engine.");
        }

        var model = await embedded.RegisterLocalModelAsync(artifacts, options, cancellationToken).ConfigureAwait(false);
        return new InferenceChatClient(_session, model, Path.GetFullPath(artifacts.ModelPath));
    }

    /// <summary>
    /// Produces an embedding generator for one model.
    /// </summary>
    /// <param name="model">The model reference, as it appears in the store.</param>
    /// <param name="cancellationToken">Cancels the availability check.</param>
    /// <returns>A leaf generator.</returns>
    /// <exception cref="ModelLoadException">The model is not available to this engine.</exception>
    public async Task<IEmbeddingGenerator<string, Embedding<float>>> GetEmbeddingGeneratorAsync(
        string model,
        CancellationToken cancellationToken = default)
    {
        await EnsureAvailableAsync(model, cancellationToken).ConfigureAwait(false);
        return new InferenceEmbeddingGenerator(_session, model);
    }

    /// <summary>Produces a text-to-speech client for one model.</summary>
    /// <param name="model">The model reference, as it appears in the store.</param>
    /// <param name="cancellationToken">Cancels the availability check.</param>
    /// <returns>A leaf text-to-speech client.</returns>
    /// <exception cref="ModelLoadException">The model is not available to this engine.</exception>
#pragma warning disable MEAI001
    public async Task<ITextToSpeechClient> GetTextToSpeechClientAsync(
        string model,
        CancellationToken cancellationToken = default)
    {
        await EnsureAvailableAsync(model, cancellationToken).ConfigureAwait(false);
        return new InferenceTextToSpeechClient(_session, model);
    }
#pragma warning restore MEAI001

    /// <inheritdoc />
    /// <remarks>
    /// Tears down only what this engine created. In <see cref="InferenceMode.Client"/> the service
    /// keeps running — it was there first and other applications may be using it. In
    /// <see cref="InferenceMode.Embedded"/> the scheduler goes down with the engine, which is what
    /// stops worker processes outliving the application and holding device memory.
    /// </remarks>
    public async ValueTask DisposeAsync() => await _session.DisposeAsync().ConfigureAwait(false);

    /// <inheritdoc />
    public override string ToString() => Resolution.Explanation;

    private static HttpClient CreateHttpClient(Uri endpoint)
    {
        // No overall timeout: a long generation is not a stuck request, and a client-side deadline
        // would cut off exactly the responses worth waiting for. The handshake bounds itself.
        var http = LoopbackHttp.For(endpoint, Timeout.InfiniteTimeSpan);
        http.DefaultRequestHeaders.UserAgent.ParseAdd("Rodel.Inference");
        return http;
    }

    private static bool Cleanup(HttpClient? created, HttpClient? borrowed)
    {
        if (borrowed is null)
        {
            created?.Dispose();
        }

        // Never handles the exception; this exists only to run cleanup on the way out without
        // catching and rethrowing, which would reset the stack trace.
        return false;
    }

    /// <summary>
    /// Asks an endpoint whether it is one of ours.
    /// </summary>
    /// <remarks>
    /// A status code is not an answer. Any process may hold the port and return 200, and both wrong
    /// answers are expensive: attaching to a stranger, or hosting a second engine and loading the
    /// same weights twice. The service names itself in the body, and that name is what is checked.
    /// </remarks>
    internal static async ValueTask<EndpointProbeResult> ShakeHandsAsync(
        HttpClient http,
        Uri endpoint,
        string? apiKey,
        CancellationToken cancellationToken)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(HandshakeTimeout);

        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(endpoint, "health"));
            if (apiKey is { Length: > 0 } key)
            {
                request.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
            }

            using var response = await http.SendAsync(request, deadline.Token).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                if (response.StatusCode is System.Net.HttpStatusCode.NotFound)
                {
                    return EndpointProbeResult.Absent;
                }

                if (response.StatusCode is System.Net.HttpStatusCode.Unauthorized
                    or System.Net.HttpStatusCode.Forbidden)
                {
                    return EndpointProbeResult.Rejected(
                        $"The service at {endpoint} rejected authentication during its health check. "
                        + $"Provide its API key through {nameof(InferenceEngineOptions)}."
                        + $"{nameof(InferenceEngineOptions.ApiKey)} or "
                        + $"{InferenceEngineOptions.ApiKeyVariable}.");
                }

                return EndpointProbeResult.Rejected(
                    $"A service at {endpoint} answered HTTP {(int)response.StatusCode} "
                    + "during its health check.");
            }

            var stream = await response.Content.ReadAsStreamAsync(deadline.Token).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                var identity = await JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Identity, deadline.Token)
                    .ConfigureAwait(false);

                return identity?.IsRodelInference == true
                    ? EndpointProbeResult.Available
                    : EndpointProbeResult.Absent;
            }
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or IOException)
        {
            return EndpointProbeResult.Absent;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            // The handshake ran out of time. The caller's own cancellation is deliberately not
            // swallowed: that is a caller giving up, not an absent service.
            return EndpointProbeResult.Absent;
        }
    }

    private async ValueTask EnsureAvailableAsync(string model, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);

        var available = await _session.ListModelsAsync(cancellationToken).ConfigureAwait(false);
        if (available.Any(candidate => MatchesAvailableModel(model, candidate)))
        {
            return;
        }

        var where = Mode is InferenceMode.Client
            ? $"The service at {Endpoint} does not have it."
            : "It is not in the model store.";

        // Naming what is there turns "not found" into something the caller can act on without
        // going to another tool to ask. Bounded, because a store can hold a lot of models.
        var known = available.Count == 0
            ? "Nothing is available yet."
            : "Available: " + string.Join(", ", available.Take(5))
                + (available.Count > 5 ? $", and {available.Count - 5} more." : ".");

        throw new ModelLoadException(new InferenceError(
            InferenceErrorKind.ModelNotFound,
            $"'{model}' is not available. {where} {known} {ModelLocator.DescribeHowToGet(model)}"));
    }

    internal static bool MatchesAvailableModel(string requested, string candidate)
    {
        if (string.Equals(requested, candidate, StringComparison.Ordinal))
        {
            return true;
        }

        if (!ModelReference.TryParse(requested, out var requestedReference)
            || !ModelReference.TryParse(candidate, out var candidateReference))
        {
            return false;
        }

        return requestedReference.Source == candidateReference.Source
            && string.Equals(requestedReference.Name, candidateReference.Name, StringComparison.Ordinal)
            && string.Equals(
                requestedReference.Tag ?? "latest",
                candidateReference.Tag ?? "latest",
                StringComparison.Ordinal);
    }
}
