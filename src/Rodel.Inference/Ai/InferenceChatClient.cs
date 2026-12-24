// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;

using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;

namespace Rodel.Inference;

/// <summary>
/// A chat client backed by one model, in whichever mode the engine resolved.
/// </summary>
/// <remarks>
/// <para>
/// A leaf client, deliberately. Tool execution, telemetry, caching and retries are middleware in the
/// <c>Microsoft.Extensions.AI</c> package and belong to whoever is composing the application:
/// <c>chat.AsBuilder().UseFunctionInvocation().Build()</c>. Baking any of it in would take the
/// choice away and force this package to depend on the middleware it would then always apply.
/// </para>
/// <para>
/// Disposal is a no-op. This client borrows the engine's session, and disposing something it did not
/// create would tear down a service other clients are still using — while a caller who drops a chat
/// client without disposing the engine would silently leak worker processes if it did.
/// </para>
/// </remarks>
internal sealed class InferenceChatClient : IChatClient
{
    private readonly IInferenceSession _session;
    private readonly string _model;
    private readonly string _displayModel;
    private readonly EmbeddedModelBinding? _binding;
    private readonly ChatClientMetadata _metadata;

    public InferenceChatClient(IInferenceSession session, string model, string? displayModel = null)
    {
        _session = session;
        _model = model;
        _displayModel = displayModel ?? model;
        _metadata = new ChatClientMetadata(DaemonEndpointName, session.Endpoint, _displayModel);
    }

    internal InferenceChatClient(EmbeddedSession session, EmbeddedModelBinding binding)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(binding);

        _session = session;
        _binding = binding;
        _model = binding.DisplayModel;
        _displayModel = binding.DisplayModel;
        _metadata = new ChatClientMetadata(DaemonEndpointName, session.Endpoint, _displayModel);
    }

    private static string DaemonEndpointName => "rodel.inference";

    /// <inheritdoc />
    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<MeaiChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
        // Folded from the same updates the streaming path produces, using the library's own
        // coalescing. Answering the two shapes from two code paths is how they come to disagree
        // about finish reasons, usage or which contents ended up in the message.
        => GetStreamingResponseAsync(messages, options, cancellationToken)
            .ToChatResponseAsync(cancellationToken);

    /// <inheritdoc />
    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<MeaiChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);

        var request = ChatRequestTranslator.ToRequest(messages, options);
        var overrideModel = options?.ModelId is { Length: > 0 } named
            && !string.Equals(named, _displayModel, StringComparison.Ordinal)
                ? named
                : null;

        var events = overrideModel is null && _binding is not null
            ? ((EmbeddedSession)_session).InferAsync(_binding, request, cancellationToken)
            : _session.InferAsync(overrideModel ?? _model, request, cancellationToken);

        return ChatUpdateTranslator.ToUpdatesAsync(
            events,
            options?.ModelId is { Length: > 0 } selected ? selected : _displayModel,
            cancellationToken);
    }

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        // A keyed request is for a service this client does not publish, and returning something
        // for a key it never registered would hand back the wrong object under a right-looking name.
        if (serviceKey is not null)
        {
            return null;
        }

        if (serviceType == typeof(ChatClientMetadata))
        {
            return _metadata;
        }

        return serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Intentionally empty; the engine owns the session and the worker processes behind it.
    }
}

/// <summary>
/// An embedding generator backed by one model, in whichever mode the engine resolved.
/// </summary>
/// <remarks>
/// The model is loaded as a worker restricted to embeddings, so asking one model for both chat and
/// embeddings produces two residents. That is a property of the backend rather than a choice here:
/// the flag that enables embeddings <em>restricts</em> the process to them. See ADR 0006.
/// </remarks>
internal sealed class InferenceEmbeddingGenerator(IInferenceSession session, string model) : IEmbeddingGenerator<string, Embedding<float>>
{
    private readonly IInferenceSession _session = session;
    private readonly string _model = model;
    private readonly EmbeddingGeneratorMetadata _metadata = new("rodel.inference", session.Endpoint, model);

    /// <inheritdoc />
    public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
        IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(values);

        var model = options?.ModelId is { Length: > 0 } named ? named : _model;
        var inputs = values as IReadOnlyList<string> ?? [.. values];

        var result = await _session
            .EmbedAsync(model, new EmbeddingRequest(inputs), cancellationToken)
            .ConfigureAwait(false);

        var embeddings = new GeneratedEmbeddings<Embedding<float>>();
        foreach (var vector in result.Vectors)
        {
            embeddings.Add(new Embedding<float>(vector) { ModelId = model });
        }

        embeddings.Usage = new UsageDetails
        {
            InputTokenCount = result.Usage.PromptTokens,
            TotalTokenCount = result.Usage.TotalTokens,
        };

        return embeddings;
    }

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        if (serviceKey is not null)
        {
            return null;
        }

        if (serviceType == typeof(EmbeddingGeneratorMetadata))
        {
            return _metadata;
        }

        return serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Intentionally empty; the engine owns the session.
    }
}
