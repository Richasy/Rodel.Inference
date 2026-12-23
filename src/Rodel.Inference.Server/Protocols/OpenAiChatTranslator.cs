// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Renders the canonical event stream as OpenAI Chat Completions, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Pure and synchronous on both sides. A protocol adapter's defects are byte-level — a missing
/// terminal frame, a buffered argument fragment, an index that is always zero — and none of them
/// need a socket to reproduce. Keeping the translation a function over a sequence is what lets the
/// exact bytes a client receives be pinned as a snapshot.
/// </para>
/// <para>
/// This renders from <see cref="InferenceEvent"/> rather than forwarding the worker's own SSE.
/// Proxying would be less code today and would defeat the point of the canonical stream: a second
/// backend that does not speak OpenAI, or a second protocol that this one does not, would have
/// nothing to hook into. See ADR 0001 D5.
/// </para>
/// </remarks>
internal static class OpenAiChatTranslator
{
    private const string DataPrefix = "data: ";
    private const string FrameSuffix = "\n\n";

    /// <summary>The terminal frame every OpenAI-compatible stream ends with.</summary>
    public const string DoneFrame = "data: [DONE]\n\n";

    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier repeated in every frame.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="created">Creation timestamp, in Unix seconds.</param>
    /// <param name="includeUsage">Whether the caller asked for a usage frame.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    /// <remarks>
    /// Asynchronous only because its source is. Nothing is buffered: one event in, its frames out,
    /// which is what makes a test that feeds a scripted list assert the exact bytes on the wire.
    /// </remarks>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        long created,
        bool includeUsage,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);

        var indexes = new Dictionary<string, int>(StringComparer.Ordinal);
        var announced = new HashSet<string>(StringComparer.Ordinal);
        var openedRole = false;
        var finished = false;
        InferenceUsage? usage = null;

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. A client that has disconnected is not waiting
            // for a terminal frame, and rendering on would keep a worker slot producing tokens
            // nobody receives.
            cancellationToken.ThrowIfCancellationRequested();
            switch (evt)
            {
                case InferenceEvent.Started:
                    // The role is announced once, in its own frame with no content, because that is
                    // the shape clients key their "assistant is answering" state off.
                    openedRole = true;
                    yield return Frame(Chunk(responseId, model, created, new DeltaDto { Role = "assistant" }, null));
                    break;

                case InferenceEvent.TextDelta text:
                    yield return Frame(Chunk(responseId, model, created, new DeltaDto { Content = text.Text }, null));
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    yield return Frame(Chunk(
                        responseId,
                        model,
                        created,
                        new DeltaDto { ReasoningContent = reasoning.Text },
                        null));
                    break;

                case InferenceEvent.ToolCallStarted started:
                    indexes[started.CallId] = started.Index;
                    announced.Add(started.CallId);

                    // The opening frame carries the identity; arguments follow separately. Sending
                    // the name and the arguments together would mean waiting for the arguments.
                    yield return Frame(Chunk(
                        responseId,
                        model,
                        created,
                        new DeltaDto
                        {
                            ToolCalls =
                            [
                                new ResponseToolCallDto
                                {
                                    Index = started.Index,
                                    Id = started.CallId,
                                    Type = "function",
                                    Function = new ResponseFunctionDto { Name = started.ToolName },
                                },
                            ],
                        },
                        null));
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    // Forwarded as it arrives. Accumulating and emitting once is what breaks
                    // streaming for every client that renders arguments as they are produced.
                    yield return Frame(Chunk(
                        responseId,
                        model,
                        created,
                        new DeltaDto
                        {
                            ToolCalls =
                            [
                                new ResponseToolCallDto
                                {
                                    Index = indexes.TryGetValue(arguments.CallId, out var index) ? index : 0,
                                    Function = new ResponseFunctionDto { Arguments = arguments.ArgumentsJson },
                                },
                            ],
                        },
                        null));
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;
                    yield return Frame(Chunk(
                        responseId,
                        model,
                        created,
                        new DeltaDto(),
                        FinishReason(completed.Reason, announced.Count > 0)));
                    break;

                case InferenceEvent.Failed failure:
                    // An error after the headers are sent cannot become a status code, so it is
                    // delivered in the stream and the stream is still terminated properly. A client
                    // that never sees [DONE] reports a transport fault instead of the real reason.
                    yield return Frame(JsonSerializer.Serialize(
                        OpenAiError.Envelope(failure.Error),
                        OpenAiJson.Failure));
                    yield return DoneFrame;
                    yield break;
            }
        }

        if (!finished && openedRole)
        {
            yield return Frame(Chunk(responseId, model, created, new DeltaDto(), "stop"));
        }

        if (includeUsage && usage is { } counted)
        {
            // Its own frame with an empty choices array, which is what the specification says and
            // what clients that report token counts look for.
            var chunk = new ChatCompletionChunkDto
            {
                Id = responseId,
                Created = created,
                Model = model,
                Choices = [],
                Usage = ToUsage(counted),
                Timings = ToTimings(counted),
            };

            yield return Frame(JsonSerializer.Serialize(chunk, OpenAiJson.Chunk));
        }

        yield return DoneFrame;
    }

    /// <summary>
    /// Collects a canonical stream into one complete response.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the response.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="created">Creation timestamp, in Unix seconds.</param>
    /// <returns>The response, or the failure that ended the stream.</returns>
    public static (ChatCompletionDto? Response, InferenceError? Error) ToCompletion(
        IEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        long created)
    {
        ArgumentNullException.ThrowIfNull(events);

        var content = new System.Text.StringBuilder();
        var reasoning = new System.Text.StringBuilder();
        var calls = new List<ResponseToolCallDto>();
        var arguments = new Dictionary<string, System.Text.StringBuilder>(StringComparer.Ordinal);
        var slots = new Dictionary<string, ResponseToolCallDto>(StringComparer.Ordinal);
        InferenceUsage? usage = null;
        var reason = "stop";

        foreach (var evt in events)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    content.Append(text.Text);
                    break;

                case InferenceEvent.ReasoningDelta thinking:
                    reasoning.Append(thinking.Text);
                    break;

                case InferenceEvent.ToolCallStarted started:
                    var slot = new ResponseToolCallDto
                    {
                        Index = started.Index,
                        Id = started.CallId,
                        Type = "function",
                        Function = new ResponseFunctionDto { Name = started.ToolName, Arguments = string.Empty },
                    };

                    slots[started.CallId] = slot;
                    arguments[started.CallId] = new System.Text.StringBuilder();
                    calls.Add(slot);
                    break;

                case InferenceEvent.ToolCallArgumentsDelta delta:
                    if (arguments.TryGetValue(delta.CallId, out var buffer))
                    {
                        buffer.Append(delta.ArgumentsJson);
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    usage = completed.Usage ?? usage;
                    reason = FinishReason(completed.Reason, calls.Count > 0);
                    break;

                case InferenceEvent.Failed failure:
                    return (null, failure.Error);
            }
        }

        foreach (var (callId, buffer) in arguments)
        {
            slots[callId].Function.Arguments = buffer.ToString();
        }

        var message = new DeltaDto
        {
            Role = "assistant",
            Content = content.ToString(),
            ReasoningContent = reasoning.Length > 0 ? reasoning.ToString() : null,
            ToolCalls = calls.Count > 0 ? calls : null,
        };

        return (
            new ChatCompletionDto
            {
                Id = responseId,
                Created = created,
                Model = model,
                Choices = [new CompletionChoiceDto { Index = 0, Message = message, FinishReason = reason }],
                Usage = usage is { } counted ? ToUsage(counted) : null,
                Timings = usage is { } timed ? ToTimings(timed) : null,
            },
            null);
    }

    /// <summary>
    /// Reads an OpenAI request into the canonical request shape.
    /// </summary>
    /// <param name="request">The parsed request body.</param>
    /// <returns>The canonical request, or the reason it was rejected.</returns>
    public static (InferenceRequest? Request, string? Rejection) ToInferenceRequest(
        ChatCompletionRequestDto request)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.Messages is not { Count: > 0 })
        {
            return (null, "'messages' is required and must not be empty.");
        }

        if (request.ReasoningEffort is not null && string.IsNullOrWhiteSpace(request.ReasoningEffort))
        {
            return (null, "'reasoning_effort' must not be empty.");
        }

        if (request.ReasoningBudgetTokens is < -1)
        {
            return (null, "'reasoning_budget_tokens' must be at least -1.");
        }

        var messages = new List<ChatMessage>(request.Messages.Count);
        foreach (var message in request.Messages)
        {
            var role = message.Role switch
            {
                "system" or "developer" => ChatRole.System,
                "assistant" => ChatRole.Assistant,
                "tool" => ChatRole.Tool,
                "user" => ChatRole.User,
                _ => (ChatRole?)null,
            };

            if (role is not { } parsed)
            {
                return (null, $"'{message.Role}' is not a supported message role.");
            }

            List<ToolCall>? calls = null;
            if (message.ToolCalls is { Count: > 0 } history)
            {
                calls = [];
                foreach (var call in history)
                {
                    calls.Add(new ToolCall(
                        call.Id ?? string.Empty,
                        call.Function.Name ?? string.Empty,
                        call.Function.Arguments ?? string.Empty));
                }
            }

            if (!TryReadContent(message.Content, out var parts, out var rejection))
            {
                return (null, rejection);
            }

            messages.Add(new ChatMessage(parsed, parts, message.ToolCallId, calls)
            {
                ReasoningContent = message.ReasoningContent,
            });
        }

        List<ToolDefinition>? tools = null;
        if (request.Tools is { Count: > 0 } offered)
        {
            tools = [];
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in offered)
            {
                if (tool.Function is not { Name: { Length: > 0 } name })
                {
                    return (null, "every entry in 'tools' needs a function name.");
                }

                if (!seenNames.Add(name))
                {
                    return (null, $"duplicate tool name '{name}' in 'tools'.");
                }

                tools.Add(new ToolDefinition(
                    name,
                    tool.Function.Description ?? string.Empty,
                    tool.Function.Parameters?.GetRawText() ?? "{}"));
            }
        }

        var (toolChoice, toolChoiceRejection) = ToolChoicePolicy.ReadChat(request.ToolChoice, tools);
        if (toolChoiceRejection is not null)
        {
            return (null, toolChoiceRejection);
        }

        var sampling = new SamplingOptions
        {
            Temperature = request.Temperature,
            TopP = request.TopP,
            TopK = request.TopK,
            RepeatPenalty = request.RepeatPenalty,
            FrequencyPenalty = request.FrequencyPenalty,

            // A client may send either spelling; the newer one wins when both are present.
            MaxTokens = request.MaxCompletionTokens ?? request.MaxTokens,
            Seed = request.Seed,
            StopSequences = ReadStop(request.Stop),
            ReasoningEffort = request.ReasoningEffort?.Trim(),
            ReasoningBudgetTokens = request.ReasoningBudgetTokens,
        };

        if (toolChoice is ToolChoice.None)
        {
            tools = null;
        }

        var (constraint, refusal) = ReadConstraint(request, tools is { Count: > 0 });
        if (refusal is not null)
        {
            return (null, refusal);
        }

        return (new InferenceRequest(messages, sampling, tools, constraint) { ToolChoice = toolChoice }, null);
    }

    /// <summary>
    /// Reads the output constraint, which arrives either as OpenAI's <c>response_format</c> or as
    /// llama.cpp's <c>grammar</c> extension to this route.
    /// </summary>
    /// <param name="request">The parsed request body.</param>
    /// <param name="hasTools">Whether the caller offered any tools.</param>
    /// <returns>The constraint, or the reason the request was rejected.</returns>
    /// <remarks>
    /// <para>
    /// The two refusals mirror rules <c>llama-server</c> enforces itself, moved in front of the
    /// worker so the caller is told which of its own fields conflict rather than being handed a
    /// failure from a process it did not know existed.
    /// </para>
    /// <para>
    /// Every other branch refuses rather than returning no constraint. A caller that asks for a
    /// shape and silently receives prose has no way to discover why, which is the defect this
    /// reader exists to remove.
    /// </para>
    /// </remarks>
    private static (OutputConstraint? Constraint, string? Rejection) ReadConstraint(
        ChatCompletionRequestDto request,
        bool hasTools)
    {
        var format = request.ResponseFormat;

        // An empty string is how a client spells "no grammar", and it is what llama-server treats
        // as absent, so it is not a constraint and not a conflict.
        if (request.Grammar is { Length: > 0 } grammar)
        {
            if (format is { Type: not null and not "text" })
            {
                return (null, "'grammar' and 'response_format' cannot both constrain one response: "
                    + "send whichever one describes the output you want.");
            }

            if (hasTools)
            {
                return (null, "'grammar' cannot be combined with 'tools': a grammar fixes the shape "
                    + "of the whole response, which leaves the model no way to emit a tool call.");
            }

            return (new OutputConstraint.Grammar(grammar), null);
        }

        return format?.Type switch
        {
            null or "text" => (null, null),
            "json_object" => (new OutputConstraint.Json(), null),
            "json_schema" when format.JsonSchema?.Schema is { } schema
                => (new OutputConstraint.JsonSchema(schema.GetRawText()), null),
            "json_schema" => (null, "'response_format' of type 'json_schema' needs a "
                + "'json_schema.schema'."),
            var other => (null, $"'response_format' does not support type '{other}': "
                + "'text', 'json_object' and 'json_schema' are served here."),
        };
    }

    private static IReadOnlyList<string> ReadStop(JsonElement? stop) => stop switch
    {
        { ValueKind: JsonValueKind.String } single => [single.GetString() ?? string.Empty],
        { ValueKind: JsonValueKind.Array } many =>
            [.. many.EnumerateArray()
                .Where(item => item.ValueKind == JsonValueKind.String)
                .Select(item => item.GetString() ?? string.Empty)],
        _ => [],
    };

    /// <summary>
    /// Reads a message's content, which is a string or an array of typed parts.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every part is read and an unknown one is refused. The rule this replaced kept only the
    /// parts carrying a <c>text</c> property, so an image was dropped without a word and the model
    /// answered a question about a picture it had never been shown.
    /// </para>
    /// <para>
    /// <c>detail</c> is accepted and ignored: llama.cpp has no equivalent, and refusing an
    /// unrecognised value would reject a field OpenAI has already extended once — <c>original</c>
    /// was added after <c>auto</c>, <c>low</c> and <c>high</c>.
    /// </para>
    /// </remarks>
    private static bool TryReadContent(
        JsonElement? content,
        out IReadOnlyList<ContentPart> parts,
        out string? rejection)
    {
        rejection = null;

        switch (content)
        {
            case { ValueKind: JsonValueKind.String } text:
                parts = [new ContentPart.Text(text.GetString() ?? string.Empty)];
                return true;

            case { ValueKind: JsonValueKind.Array } array:
                var read = new List<ContentPart>();
                foreach (var part in array.EnumerateArray())
                {
                    var type = part.TryGetProperty("type", out var kind) ? kind.GetString() : null;

                    switch (type)
                    {
                        case "text" or "input_text":
                            read.Add(new ContentPart.Text(
                                part.TryGetProperty("text", out var value) ? value.GetString() ?? string.Empty : string.Empty));
                            break;

                        case "image_url":
                            // The nested object form. The Responses surface spells the same thing
                            // as a flat string, which is why the two are not one reader.
                            var url = part.TryGetProperty("image_url", out var image)
                                && image.ValueKind is JsonValueKind.Object
                                && image.TryGetProperty("url", out var href)
                                    ? href.GetString()
                                    : null;

                            if (!MediaContent.TryReadImageUrl(url, out var picture, out rejection))
                            {
                                parts = [];
                                return false;
                            }

                            read.Add(picture);
                            break;

                        case "input_audio":
                            var audio = part.TryGetProperty("input_audio", out var sound)
                                && sound.ValueKind is JsonValueKind.Object
                                    ? sound
                                    : default;

                            if (!MediaContent.TryReadInputAudio(
                                audio.ValueKind is JsonValueKind.Object && audio.TryGetProperty("format", out var format)
                                    ? format.GetString()
                                    : null,
                                audio.ValueKind is JsonValueKind.Object && audio.TryGetProperty("data", out var data)
                                    ? data.GetString()
                                    : null,
                                out var heard,
                                out rejection))
                            {
                                parts = [];
                                return false;
                            }

                            read.Add(heard);
                            break;

                        default:
                            parts = [];
                            rejection = type is { Length: > 0 }
                                ? $"'{type}' content parts are not supported."
                                : "every content part needs a 'type'.";
                            return false;
                    }
                }

                parts = read;
                return true;

            default:
                parts = [];
                return true;
        }
    }

    /// <summary>
    /// Maps a canonical finish reason onto the OpenAI vocabulary.
    /// </summary>
    /// <remarks>
    /// A response containing tool calls reports <c>tool_calls</c> whatever stopped generation.
    /// Clients branch on this to decide whether to run a tool, and reporting <c>stop</c> for a turn
    /// that asked for one makes the call silently ignored.
    /// </remarks>
    private static string FinishReason(InferenceFinishReason reason, bool hadToolCalls) => reason switch
    {
        InferenceFinishReason.ToolCalls => "tool_calls",
        _ when hadToolCalls => "tool_calls",
        InferenceFinishReason.Length => "length",
        InferenceFinishReason.Cancelled => "stop",
        _ => "stop",
    };

    private static UsageDto ToUsage(InferenceUsage usage) => new()
    {
        PromptTokens = usage.PromptTokens,
        CompletionTokens = usage.CompletionTokens,
        TotalTokens = usage.PromptTokens + usage.CompletionTokens,

        // Written only when the backend reported a hit. Reporting a hard zero would assert that
        // nothing was cached, which is a different statement from having no measurement.
        PromptTokensDetails = usage.CachedPromptTokens > 0
            ? new PromptTokensDetailsDto { CachedTokens = usage.CachedPromptTokens }
            : null,
    };

    /// <summary>
    /// Renders the timing block, or nothing when no duration was measured.
    /// </summary>
    /// <remarks>
    /// The rates come from <see cref="InferenceUsage"/>'s own guarded division rather than being
    /// computed here, so a zero-length measurement yields an absent field instead of an infinity —
    /// which is what upstream's unguarded quotient produces and what the JSON writer then refuses.
    /// </remarks>
    private static TimingsDto? ToTimings(InferenceUsage usage)
    {
        if (usage.PromptMilliseconds is null && usage.CompletionMilliseconds is null && usage.DraftTokens is null)
        {
            return null;
        }

        return new TimingsDto
        {
            CacheTokens = usage.CachedPromptTokens > 0 ? usage.CachedPromptTokens : null,
            PromptTokens = usage.PromptTokensProcessed,
            PromptMilliseconds = usage.PromptMilliseconds,
            PromptPerSecond = usage.PromptTokensPerSecond,
            PredictedTokens = usage.CompletionTokens,
            PredictedMilliseconds = usage.CompletionMilliseconds,
            PredictedPerSecond = usage.CompletionTokensPerSecond,
            DraftTokens = usage.DraftTokens,
            AcceptedDraftTokens = usage.AcceptedDraftTokens,
        };
    }

    private static string Chunk(
        string responseId,
        string model,
        long created,
        DeltaDto delta,
        string? finishReason)
    {
        var chunk = new ChatCompletionChunkDto
        {
            Id = responseId,
            Created = created,
            Model = model,
            Choices = [new ChunkChoiceDto { Index = 0, Delta = delta, FinishReason = finishReason }],
        };

        return JsonSerializer.Serialize(chunk, OpenAiJson.Chunk);
    }

    private static string Frame(string payload)
        => string.Create(CultureInfo.InvariantCulture, $"{DataPrefix}{payload}{FrameSuffix}");
}
