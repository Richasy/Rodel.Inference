// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Globalization;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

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
/// Requests always ask for usage. The counts arrive in a trailing frame that the daemon omits unless
/// asked, and a client that never asks reports no token accounting at all — which is one of the
/// behaviours the Microsoft.Extensions.AI conformance tests assert.
/// </para>
/// </remarks>
internal sealed class ClientSession : IInferenceSession
{
    private const string ProfileOwner = "rodel-inference-profile";

    private const string DataPrefix = "data: ";

    private readonly HttpClient _http;
    private readonly bool _ownsHttp;

    private ClientSession(HttpClient http, bool ownsHttp, Uri endpoint)
    {
        _http = http;
        _ownsHttp = ownsHttp;
        Endpoint = endpoint;
    }

    /// <inheritdoc />
    public Uri Endpoint { get; }

    /// <summary>Attaches to a service.</summary>
    /// <param name="endpoint">Where it is listening.</param>
    /// <param name="apiKey">The bearer token it requires, if any.</param>
    /// <param name="http">The client to send with.</param>
    /// <param name="ownsHttp">Whether disposing this session should dispose that client.</param>
    /// <returns>The session.</returns>
    public static ClientSession Create(Uri endpoint, string? apiKey, HttpClient http, bool ownsHttp)
    {
        ArgumentNullException.ThrowIfNull(endpoint);
        ArgumentNullException.ThrowIfNull(http);

        if (apiKey is { Length: > 0 } key)
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }

        return new ClientSession(http, ownsHttp, endpoint);
    }

    /// <inheritdoc />
    public async ValueTask<IReadOnlyList<string>> ListModelsAsync(CancellationToken cancellationToken = default)
    {
        using var response = await _http
            .GetAsync(new Uri(Endpoint, "v1/models"), cancellationToken)
            .ConfigureAwait(false);

        await ThrowIfFailedAsync(
                response,
                cancellationToken,
                modelCollection: true)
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
                throw InvalidModelListing(failure.Message);
            }

            if (list?.Data is not { } entries)
            {
                throw InvalidModelListing("The response has no data array.");
            }

            var models = new List<string>(entries.Count);
            foreach (var entry in entries)
            {
                var id = entry?.Id;
                var valid = false;
                if (string.Equals(entry?.OwnedBy, ProfileOwner, StringComparison.Ordinal))
                {
                    valid = ProfileStore.IsValidName(id);
                }
                else if (id is not null && ModelReference.TryParse(id, out var reference))
                {
                    valid = reference.IsQualified;
                }

                if (!valid)
                {
                    throw InvalidModelListing(
                        "Every data entry must carry a qualified model id or a valid profile id.");
                }

                models.Add(id!);
            }

            return models;
        }
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<InferenceEvent> InferAsync(
        string model,
        InferenceRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var body = ToWire(model, request);
        using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(Endpoint, "v1/chat/completions"))
        {
            Content = JsonContent(body, ClientWireContext.Default.WireChatRequest),
        };

        using var response = await _http
            .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        await ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            using var reader = new StreamReader(stream, Encoding.UTF8);
            var events = new OpenAiEventReader();
            var terminated = false;

            while (await reader.ReadLineAsync(cancellationToken).ConfigureAwait(false) is { } line)
            {
                if (!line.StartsWith(DataPrefix, StringComparison.Ordinal))
                {
                    continue;
                }

                var payload = line[DataPrefix.Length..];
                if (payload == OpenAiEventReader.DonePayload)
                {
                    terminated = true;
                    break;
                }

                foreach (var evt in events.Read(payload))
                {
                    yield return evt;
                }
            }

            foreach (var evt in events.Complete(terminated))
            {
                yield return evt;
            }
        }
    }

    /// <inheritdoc />
    public async ValueTask<EmbeddingResult> EmbedAsync(
        string model,
        EmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        var body = new WireEmbeddingsRequest { Model = model, Input = [.. request.Inputs] };
        using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(Endpoint, "v1/embeddings"))
        {
            Content = JsonContent(body, ClientWireContext.Default.WireEmbeddingsRequest),
        };

        using var response = await _http.SendAsync(message, cancellationToken).ConfigureAwait(false);
        await ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);

        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        WireEmbeddingsResponse? parsed;
        await using (stream.ConfigureAwait(false))
        {
            parsed = await JsonSerializer
                .DeserializeAsync(stream, ClientWireContext.Default.WireEmbeddingsResponse, cancellationToken)
                .ConfigureAwait(false);
        }

        // Ordered by the index the service reported, never by arrival. A batch is answered by
        // several slots, so pairing vectors with inputs positionally would hand back the wrong text
        // for the wrong vector. See ADR 0006.
        var items = (parsed?.Data ?? []).OrderBy(item => item.Index).ToList();
        var vectors = new List<ReadOnlyMemory<float>>(items.Count);
        foreach (var item in items)
        {
            vectors.Add(item.Embedding ?? []);
        }

        var usage = parsed?.Usage;
        return new EmbeddingResult(
            vectors,
            new InferenceUsage(usage?.PromptTokens ?? 0, 0));
    }

    /// <inheritdoc />
    public async ValueTask<SpeechSynthesisResult> SynthesizeAsync(
        string model,
        SpeechSynthesisRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var options = request.Options;
        var body = new WireSpeechRequest
        {
            Model = model,
            Input = request.Text,
            Voice = request.Voice,
            Language = request.Language,
            Instructions = request.Instructions,
            Seed = options?.Seed,
            Temperature = options?.Temperature,
            TopP = options?.TopP,
            TopK = options?.TopK,
            MaxTokens = options?.MaxTokens,
            RepetitionPenalty = options?.RepetitionPenalty,
            VoiceReference = request.VoiceReference is { } reference
                ? new WireSpeechVoiceReference
                {
                    Data = Convert.ToBase64String(reference.Audio.Span),
                    MediaType = reference.MediaType,
                    Transcript = reference.Transcript,
                }
                : null,
        };

        using var message = new HttpRequestMessage(HttpMethod.Post, new Uri(Endpoint, "v1/audio/speech"))
        {
            Content = JsonContent(body, ClientWireContext.Default.WireSpeechRequest),
        };

        using var response = await _http
            .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        await ThrowIfFailedAsync(response, cancellationToken).ConfigureAwait(false);

        var mediaType = response.Content.Headers.ContentType?.MediaType;
        if (!string.Equals(mediaType, "audio/wav", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"The daemon returned content type '{mediaType ?? "(missing)"}' instead of audio/wav.");
        }

        var audio = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        return new SpeechSynthesisResult(
            audio,
            "audio/wav",
            ReadDuration(response, "X-Rodel-Audio-Duration-Ms"),
            ReadDuration(response, "X-Rodel-Generation-Duration-Ms"));
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync()
    {
        // Only what this session created. A client handed in by the caller is still theirs, and may
        // still be in use elsewhere — the ownership rule every comparable library converged on.
        if (_ownsHttp)
        {
            _http.Dispose();
        }

        return ValueTask.CompletedTask;
    }

    private static StringContent JsonContent<T>(
        T value,
        System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
        => new(JsonSerializer.Serialize(value, typeInfo), Encoding.UTF8, "application/json");

    private static TimeSpan? ReadDuration(HttpResponseMessage response, string name)
    {
        if (!response.Headers.TryGetValues(name, out var values)
            || !double.TryParse(values.FirstOrDefault(), NumberStyles.Float, CultureInfo.InvariantCulture, out var value)
            || !double.IsFinite(value)
            || value < 0)
        {
            return null;
        }

        return TimeSpan.FromMilliseconds(value);
    }

    private static WireChatRequest ToWire(string model, InferenceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var wire = new WireChatRequest
        {
            Model = model,
            Stream = true,

            // Always. The daemon omits the trailing usage frame unless asked, and token accounting
            // is part of what a consumer of this package is entitled to see.
            StreamOptions = new WireStreamOptions { IncludeUsage = true },
        };

        foreach (var message in request.Messages)
        {
            wire.Messages.Add(ToWire(message));
        }

        if (request.Sampling is { } sampling)
        {
            wire.Temperature = sampling.Temperature;
            wire.TopP = sampling.TopP;
            wire.TopK = sampling.TopK;
            wire.RepeatPenalty = sampling.RepeatPenalty;
            wire.FrequencyPenalty = sampling.FrequencyPenalty;
            wire.MaxCompletionTokens = sampling.MaxTokens;
            wire.Seed = sampling.Seed;
            wire.Stop = sampling.StopSequences.Count > 0 ? [.. sampling.StopSequences] : null;
            wire.ReasoningEffort = sampling.ReasoningEffort;
            wire.ReasoningBudgetTokens = sampling.ReasoningBudgetTokens;
        }

        request.ToolChoice?.Validate(request.Tools);

        if (request.ToolChoice is not ToolChoice.None && request.Tools is { Count: > 0 } tools)
        {
            wire.Tools = [];
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in tools)
            {
                if (!seenNames.Add(tool.Name))
                {
                    throw new ArgumentException($"Duplicate tool name '{tool.Name}' in Tools.", nameof(request));
                }

                wire.Tools.Add(new WireTool
                {
                    Function = new WireToolFunction
                    {
                        Name = tool.Name,
                        Description = tool.Description,
                        Parameters = ParseSchema(tool.ParametersSchema),
                    },
                });
            }

            wire.ToolChoice = request.ToolChoice switch
            {
                ToolChoice.Required => JsonValue.Create("required"),
                ToolChoice.Named named => new JsonObject
                {
                    ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = named.Name },
                },
                _ => null,
            };
        }
        else if (request.ToolChoice is ToolChoice.None)
        {
            wire.ToolChoice = JsonValue.Create("none");
        }

        // Client mode has to put on the wire everything embedded mode would hand the scheduler, or
        // the two modes answer the same request differently — the divergence ADR 0008 exists to
        // rule out. A grammar has no OpenAI representation, so it travels as llama.cpp's `grammar`
        // extension, which is the field the daemon's own reader accepts.
        wire.ResponseFormat = request.Constraint switch
        {
            OutputConstraint.Json => new WireResponseFormat { Type = "json_object" },
            OutputConstraint.JsonSchema schema => new WireResponseFormat
            {
                Type = "json_schema",
                JsonSchema = new WireJsonSchema { Schema = ParseSchema(schema.Schema) },
            },
            _ => null,
        };

        wire.Grammar = request.Constraint is OutputConstraint.Grammar grammar ? grammar.Gbnf : null;

        return wire;
    }

    /// <summary>
    /// Renders content parts for the wire, as a string when nothing but text is present.
    /// </summary>
    /// <remarks>
    /// The client half of the same rule the daemon applies to its worker: media has to travel, and
    /// a text-only conversation must keep producing the bytes it always did. Without this an
    /// application using the package in client mode could attach an image and have it discarded on
    /// the way out, which is the defect this feature exists to remove wearing a different hat.
    /// </remarks>
    private static WireContent ToWireContent(IReadOnlyList<ContentPart> content)
    {
        if (!content.Any(part => part is ContentPart.Image or ContentPart.Audio))
        {
            var text = new StringBuilder();
            foreach (var part in content)
            {
                if (part is ContentPart.Text piece)
                {
                    text.Append(piece.Value);
                }
            }

            return WireContent.FromText(text.ToString());
        }

        var parts = new List<WirePart>(content.Count);

        foreach (var part in content)
        {
            parts.Add(part switch
            {
                ContentPart.Text text => new WirePart { Type = "text", Text = text.Value },
                ContentPart.Image image => new WirePart
                {
                    Type = "image_url",
                    Url = $"data:{image.MediaType};base64,{Convert.ToBase64String(image.Data.Span)}",
                },
                ContentPart.Audio audio => new WirePart
                {
                    Type = "input_audio",
                    Data = Convert.ToBase64String(audio.Data.Span),
                    Format = audio.MediaType is "audio/mpeg" or "audio/mp3" ? "mp3" : "wav",
                },
                _ => throw new NotSupportedException($"Unknown content part '{part.GetType().Name}'."),
            });
        }

        return WireContent.FromParts(parts);
    }

    private static WireMessage ToWire(ChatMessage message)
    {
        var wire = new WireMessage
        {
            Role = message.Role switch
            {
                ChatRole.System => "system",
                ChatRole.Assistant => "assistant",
                ChatRole.Tool => "tool",
                _ => "user",
            },
            Content = ToWireContent(message.Content),
            ToolCallId = message.ToolCallId,
            ReasoningContent = message.ReasoningContent,
        };

        // Carried, not dropped. A conversation replays both halves of a tool exchange, and a
        // request that keeps only the result stops every tool conversation after the first call.
        if (message.ToolCalls is { Count: > 0 } calls)
        {
            wire.ToolCalls = [];
            for (var index = 0; index < calls.Count; index++)
            {
                wire.ToolCalls.Add(new WireToolCall
                {
                    Index = index,
                    Id = calls[index].Id,
                    Type = "function",
                    Function = new WireToolCallFunction
                    {
                        Name = calls[index].ToolName,
                        Arguments = calls[index].ArgumentsJson,
                    },
                });
            }
        }

        return wire;
    }

    private static JsonNode? ParseSchema(string schema)
    {
        try
        {
            return JsonNode.Parse(schema);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static async ValueTask ThrowIfFailedAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken,
        bool modelCollection = false)
    {
        if (response.IsSuccessStatusCode)
        {
            return;
        }

        // The service already said what went wrong. Replacing that with the status code alone is
        // how a caller ends up reading "the service returned 503" while the answer was in hand.
        WireErrorEnvelope? envelope = null;
        try
        {
            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                envelope = await JsonSerializer
                    .DeserializeAsync(stream, ClientWireContext.Default.WireErrorEnvelope, cancellationToken)
                    .ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is JsonException or IOException or HttpRequestException)
        {
            // Fall through to the status-derived message below.
        }

        var kind = (int)response.StatusCode switch
        {
            400 => InferenceErrorKind.InvalidRequest,
            401 or 403 => InferenceErrorKind.Unauthorized,
            404 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.ModelNotFound,
            502 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.WorkerCrashed,
            503 => modelCollection ? InferenceErrorKind.Internal : InferenceErrorKind.ModelLoadFailed,
            _ => InferenceErrorKind.Internal,
        };

        throw new ModelLoadException(new InferenceError(
            kind,
            envelope?.Error?.Message ?? $"The service answered {(int)response.StatusCode}."));
    }

    private static ModelLoadException InvalidModelListing(string detail) =>
        new(new InferenceError(
            InferenceErrorKind.Internal,
            "The service returned an invalid model listing.",
            detail));
}
