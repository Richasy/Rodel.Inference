// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Runtime.CompilerServices;
using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Talks to a service that is already running.
/// </summary>
/// <remarks>
/// <para>
/// The model is loaded once for the whole machine, which is the entire reason this mode is
/// preferred. Two applications open at the same time share one resident copy rather than holding one
/// each — the failure ollama declined to solve in
/// <a href="https://github.com/ollama/ollama/issues/11196">#11196</a> and observed in
/// <a href="https://github.com/ollama/ollama/issues/9625">#9625</a>, and that Foundry Local answers
/// with "each service instance has independent memory" in
/// <a href="https://github.com/microsoft/Foundry-Local/issues/317">#317</a>.
/// </para>
/// <para>
/// Requests always ask for usage and apply session authentication headers per request rather than
/// mutating a caller-owned <see cref="HttpClient"/>.
/// </para>
/// </remarks>
internal sealed class ClientSession : IInferenceSession
{
    private const string ProfileOwner = "rodel-inference-profile";

    private readonly DaemonTransport _transport;

    private ClientSession(DaemonTransport transport) => _transport = transport;

    /// <inheritdoc />
    public Uri Endpoint => _transport.Endpoint;

    /// <summary>Attaches to a service.</summary>
    /// <param name="endpoint">Where it is listening.</param>
    /// <param name="apiKey">The bearer token it requires, if any.</param>
    /// <param name="http">The client to send with.</param>
    /// <param name="ownsHttp">Whether disposing this session should dispose that client.</param>
    /// <returns>The session.</returns>
    public static ClientSession Create(Uri endpoint, string? apiKey, HttpClient http, bool ownsHttp) =>
        new(new DaemonTransport(endpoint, apiKey, http, ownsHttp));

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default)
    {
        using var response = await _transport
            .SendAsync(HttpMethod.Get, "v1/models", content: null, HttpCompletionOption.ResponseContentRead, cancellationToken)
            .ConfigureAwait(false);

        await DaemonErrorMapper
            .ThrowIfFailedAsync(response, cancellationToken, modelCollection: true)
            .ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            WireModelList? list;
            try
            {
                list = await JsonSerializer
                    .DeserializeAsync(stream, ClientWireContext.Default.WireModelList, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (JsonException failure)
            {
                throw DaemonErrorMapper.InvalidModelListing(failure.Message);
            }

            if (list?.Data is not { } entries)
            {
                throw DaemonErrorMapper.InvalidModelListing("The response has no data array.");
            }

            var models = new List<string>(entries.Count);
            foreach (var entry in entries)
            {
                if (!IsValidCatalogEntry(entry))
                {
                    throw DaemonErrorMapper.InvalidModelListing(
                        "Every data entry must carry a qualified model id or a valid profile id.");
                }

                models.Add(entry!.Id!);
            }

            return models;
        }
    }

    /// <inheritdoc />
    public async ValueTask EnsureAvailableAsync(
        string model,
        WorkerPurpose purpose,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        _ = purpose;

        var lookupPath = DaemonTransport.BuildModelLookupPath(model);
        if (lookupPath is null)
        {
            throw new ModelLoadException(new InferenceError(
                InferenceErrorKind.ModelNotFound,
                $"'{model}' is not available. The service at {Endpoint} does not have it. "
                + ModelLocator.DescribeHowToGet(model)));
        }

        using var response = await _transport
            .SendAsync(HttpMethod.Get, lookupPath, content: null, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        await DaemonErrorMapper
            .ThrowIfFailedAsync(response, cancellationToken, modelCollection: false)
            .ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            WireModel? entry;
            try
            {
                entry = await JsonSerializer
                    .DeserializeAsync(stream, ClientWireContext.Default.WireModel, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (JsonException failure)
            {
                throw DaemonErrorMapper.InvalidModelLookup(failure.Message);
            }

            if (!IsValidCatalogEntry(entry))
            {
                throw DaemonErrorMapper.InvalidModelLookup(
                    "The lookup response must carry a qualified model id or a valid profile id.");
            }
        }
    }

    /// <inheritdoc />
    public IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        var body = ChatWireCodec.ToWire(model, request);
        return InferCoreAsync(body, cancellationToken);
    }

    /// <inheritdoc />
    public async ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        var body = EmbeddingWireCodec.ToWire(model, request);
        using var content = DaemonTransport.CreateJsonContent(body, ClientWireContext.Default.WireEmbeddingsRequest);
        using var response = await _transport
            .SendAsync(HttpMethod.Post, "v1/embeddings", content, HttpCompletionOption.ResponseContentRead, cancellationToken)
            .ConfigureAwait(false);

        await DaemonErrorMapper.ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            return await EmbeddingWireCodec
                .ReadResponseAsync(stream, request.Inputs.Count, cancellationToken)
                .ConfigureAwait(false);
        }
    }

    /// <inheritdoc />
    public async ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        string model,
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        var body = SpeechWireCodec.ToWire(model, request);
        using var content = DaemonTransport.CreateJsonContent(body, ClientWireContext.Default.WireSpeechRequest);
        using var response = await _transport
            .SendAsync(HttpMethod.Post, "v1/audio/speech", content, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        await DaemonErrorMapper.ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);
        return await SpeechWireCodec.ReadResponseAsync(response, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync() => _transport.DisposeAsync();

    private async IAsyncEnumerable<InferenceEvent> InferCoreAsync(
        WireChatRequest body,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var content = DaemonTransport.CreateJsonContent(body, ClientWireContext.Default.WireChatRequest);
        using var response = await _transport
            .SendAsync(HttpMethod.Post, "v1/chat/completions", content, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        await DaemonErrorMapper.ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            await foreach (var evt in ChatWireCodec.ReadStreamAsync(stream, cancellationToken).ConfigureAwait(false))
            {
                yield return evt;
            }
        }
    }

    private static bool IsValidCatalogEntry(WireModel? entry)
    {
        var id = entry?.Id;
        if (string.Equals(entry?.OwnedBy, ProfileOwner, StringComparison.Ordinal))
        {
            return ProfileStore.IsValidName(id);
        }

        return id is not null
            && ModelReference.TryParse(id, out var reference)
            && reference.IsQualified;
    }
}
