using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Everything a response echoes back about the request that produced it.
/// </summary>
/// <remarks>
/// Carried separately from <see cref="InferenceRequest"/> because none of it reaches the model: the
/// <c>Response</c> object is required to restate the configuration it ran under, and the request
/// fields are echoed as the raw JSON they arrived as so an echo cannot drift from what was sent.
/// </remarks>
internal sealed record ResponsesEnvelope
{
    /// <summary>The response identifier, echoed by every event.</summary>
    public required string Id { get; init; }

    /// <summary>The model actually serving the request.</summary>
    public required string Model { get; init; }

    /// <summary>Unix seconds at which the response was created.</summary>
    public required long CreatedAt { get; init; }

    /// <summary>The request's top-level instructions, or null.</summary>
    public string? Instructions { get; init; }

    /// <summary>The generation budget the caller set, or null.</summary>
    public int? MaxOutputTokens { get; init; }

    /// <summary>The sampling temperature the caller set, or null.</summary>
    public float? Temperature { get; init; }

    /// <summary>The nucleus threshold the caller set, or null.</summary>
    public float? TopP { get; init; }

    /// <summary>The <c>text</c> configuration, verbatim.</summary>
    public RawJson Text { get; init; } = ResponsesJsonValues.DefaultTextConfig;

    /// <summary>The <c>tool_choice</c> value, verbatim.</summary>
    public RawJson ToolChoice { get; init; } = ResponsesJsonValues.AutoToolChoice;

    /// <summary>The <c>tools</c> array, verbatim.</summary>
    public RawJson Tools { get; init; } = RawJson.EmptyArray;
}

/// <summary>
/// Renders the canonical event stream as an OpenAI Responses response, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Rendered from the canonical stream, not converted into Chat Completions and back. llama.cpp
/// rewrites a Responses request into a Chat one and renders the result through the Chat path
/// (<c>server_chat_convert_responses_to_chatcmpl</c>), which is why four fields the specification
/// marks required — <c>sequence_number</c>, <c>output_index</c>, <c>content_index</c> and
/// <c>logprobs</c> — have nowhere to come from and are simply absent.
/// </para>
/// <para>
/// The streaming and non-streaming shapes are produced by driving one item sequencer. A streamed
/// event's <c>output_index</c> and <c>content_index</c> are subscripts into the response both SDK
/// accumulators are building, so the two shapes are one fact and computing them twice is how they
/// come to disagree.
/// </para>
/// </remarks>
internal static class ResponsesTranslator
{
    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="envelope">What the response echoes about the request.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    /// <remarks>
    /// There is no terminal <c>data: [DONE]</c> marker, and adding one is not a cosmetic mistake:
    /// Codex CLI fails to parse it, then ends the session reporting success with no output and no
    /// tools run — BerriAI/litellm
    /// <see href="https://github.com/BerriAI/litellm/issues/14846">#14846</see>.
    /// </remarks>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        ResponsesEnvelope envelope,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(envelope);

        var items = new ItemSequencer(envelope.Id);
        var sequence = 0;
        var finished = false;
        InferenceUsage? usage = null;

        // Emitted before the first canonical event rather than in response to one. Both official
        // accumulators throw outright if the first event they see is anything else: the Python SDK
        // raises RuntimeError("Expected to have received 'response.created' ...") and the Node SDK
        // throws OpenAIError. A worker that fails before it starts would otherwise open the stream
        // with a failure event and take the client's SDK down with it.
        yield return Lifecycle("response.created", "in_progress", envelope, [], null, null, null, ref sequence);
        yield return Lifecycle("response.in_progress", "in_progress", envelope, [], null, null, null, ref sequence);

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // token, so a renderer that only forwards it keeps producing frames for a client that
            // has gone away — which is the defect llama.cpp's Responses endpoint still has,
            // ggml-org/llama.cpp#19173.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started:
                    break;

                case InferenceEvent.TextDelta text:
                    foreach (var frame in Render(items.Text(text.Text), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    foreach (var frame in Render(items.Reasoning(reasoning.Text), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallStarted call:
                    foreach (var frame in Render(items.StartTool(call.CallId, call.ToolName), ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    foreach (var frame in Render(
                        items.ToolArguments(arguments.CallId, arguments.ArgumentsJson),
                        ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;

                    foreach (var frame in Close(items, envelope, completed.Reason, usage, ref sequence))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.Failed failure:
                    // A failure after the headers are sent cannot become a status code. It is the
                    // terminal lifecycle event, carrying the whole response with `error` populated,
                    // rather than the bare `error` event: the accumulators settle their snapshot on
                    // a lifecycle event, and a bare error carries no response to settle.
                    foreach (var frame in Render(items.CloseOpen(), ref sequence))
                    {
                        yield return frame;
                    }

                    yield return Lifecycle(
                        "response.failed",
                        "failed",
                        envelope,
                        items.Materialize(),
                        null,
                        ToError(failure.Error),
                        ToUsage(usage),
                        ref sequence);
                    yield break;
            }
        }

        // A source that stopped without a terminal event still has to leave a well-formed stream
        // behind: both SDKs raise when asked for the final response having never seen a terminal
        // lifecycle event.
        if (!finished)
        {
            foreach (var frame in Close(items, envelope, InferenceFinishReason.Stop, usage, ref sequence))
            {
                yield return frame;
            }
        }
    }

    /// <summary>
    /// Collects a canonical stream into one complete response.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="envelope">What the response echoes about the request.</param>
    /// <returns>The response, or the failure that ended the stream.</returns>
    public static (ResponsesResponseDto? Response, InferenceError? Error) ToResponse(
        IEnumerable<InferenceEvent> events,
        ResponsesEnvelope envelope)
    {
        ArgumentNullException.ThrowIfNull(events);
        ArgumentNullException.ThrowIfNull(envelope);

        var items = new ItemSequencer(envelope.Id);
        InferenceUsage? usage = null;
        var reason = InferenceFinishReason.Stop;

        foreach (var evt in events)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    Drain(items.Text(text.Text));
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    Drain(items.Reasoning(reasoning.Text));
                    break;

                case InferenceEvent.ToolCallStarted call:
                    Drain(items.StartTool(call.CallId, call.ToolName));
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    Drain(items.ToolArguments(arguments.CallId, arguments.ArgumentsJson));
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    usage = completed.Usage ?? usage;
                    reason = completed.Reason;
                    break;

                case InferenceEvent.Failed failure:
                    return (null, failure.Error);
            }
        }

        Drain(items.CloseOpen());

        return (
            Build(
                StatusOf(reason),
                envelope,
                items.Materialize(),
                IncompleteDetails(reason),
                null,
                ToUsage(usage)),
            null);
    }

    /// <summary>
    /// Reads a Responses request into the canonical request shape.
    /// </summary>
    /// <param name="request">The parsed request body.</param>
    /// <param name="responseId">The identifier to give the response.</param>
    /// <param name="createdAt">Unix seconds to stamp the response with.</param>
    /// <returns>The canonical request and its echo, or the reason it was rejected.</returns>
    public static (InferenceRequest? Request, ResponsesEnvelope? Envelope, string? Rejection) ToInferenceRequest(
        ResponsesRequestDto request,
        string responseId,
        long createdAt)
    {
        ArgumentNullException.ThrowIfNull(request);

        // Refused rather than ignored. Honouring it needs a response store, and the one open-source
        // server that built one pays for it with three unbounded in-process dictionaries its own
        // authors annotate HACK/FIXME, no way to delete an entry, and a confirmed bug that drops
        // every tool call from the reconstructed context (vllm-project/vllm#43244). Ignoring it, as
        // ollama does (#9659), drops the entire prior conversation with nothing said.
        if (request.PreviousResponseId is { Length: > 0 })
        {
            return (null, null, "'previous_response_id' is not supported: this server is stateless. "
                + "Send the prior turn's items in 'input' instead.");
        }

        // Refused for the same reason: it promises the response can be fetched later, and there is
        // no later without a store.
        if (request.Background is true)
        {
            return (null, null, "'background' is not supported: this server has nowhere to hold a "
                + "response between requests.");
        }

        if (request.Input is not { } input || input.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            return (null, null, "'input' is required.");
        }

        var (toolsAllowed, toolChoiceRejection) = ReadToolChoice(request.ToolChoice);
        if (toolChoiceRejection is not null)
        {
            return (null, null, toolChoiceRejection);
        }

        var (constraint, textRejection) = ReadConstraint(request.Text);
        if (textRejection is not null)
        {
            return (null, null, textRejection);
        }

        var messages = new List<ChatMessage>();

        if (request.Instructions is { Length: > 0 } instructions)
        {
            messages.Add(ChatMessage.FromText(ChatRole.System, instructions));
        }

        if (ReadInput(input, messages) is { } inputRejection)
        {
            return (null, null, inputRejection);
        }

        if (messages.Count == 0)
        {
            return (null, null, "'input' produced no messages.");
        }

        var (tools, toolRejection) = ReadTools(request.Tools);
        if (toolRejection is not null)
        {
            return (null, null, toolRejection);
        }

        var sampling = new SamplingOptions
        {
            Temperature = request.Temperature,
            TopP = request.TopP,
            MaxTokens = request.MaxOutputTokens,
        };

        var envelope = new ResponsesEnvelope
        {
            Id = responseId,
            Model = request.Model ?? string.Empty,
            CreatedAt = createdAt,
            Instructions = request.Instructions,
            MaxOutputTokens = request.MaxOutputTokens,
            Temperature = request.Temperature,
            TopP = request.TopP,
            Text = Verbatim(request.Text) ?? ResponsesJsonValues.DefaultTextConfig,
            ToolChoice = Verbatim(request.ToolChoice) ?? ResponsesJsonValues.AutoToolChoice,
            Tools = Verbatim(request.Tools) ?? RawJson.EmptyArray,
        };

        // `tool_choice: "none"` is honoured exactly, by not offering the tools at all, rather than
        // being echoed and disregarded. The tools stay in the echo because that is what the request
        // configured; what changes is what the model is given.
        return (new InferenceRequest(messages, sampling, toolsAllowed ? tools : null, constraint), envelope, null);
    }

    private static RawJson? Verbatim(JsonElement? element)
        => element is { ValueKind: not JsonValueKind.Undefined and not JsonValueKind.Null } value
            ? new RawJson(value.GetRawText())
            : null;

    /// <summary>
    /// Reads <c>tool_choice</c>, refusing the modes this server cannot enforce.
    /// </summary>
    /// <remarks>
    /// <c>auto</c> and <c>none</c> are both exactly expressible — the second by withholding the
    /// tools. <c>required</c> and a named function are not, and accepting them would mean a caller
    /// who demanded a tool call silently receives prose instead, with nothing pointing at the
    /// cause. That is the shape of ggml-org/llama.cpp#26145, where <c>text.format</c> is accepted
    /// and disregarded.
    /// </remarks>
    private static (bool ToolsAllowed, string? Rejection) ReadToolChoice(JsonElement? choice) => choice switch
    {
        null or { ValueKind: JsonValueKind.Undefined or JsonValueKind.Null } => (true, null),
        { ValueKind: JsonValueKind.String } text => text.GetString() switch
        {
            "auto" => (true, null),
            "none" => (false, null),
            var other => (true, $"'tool_choice' does not support '{other}': only 'auto' and 'none' "
                + "can be enforced by this server."),
        },
        _ => (true, "'tool_choice' does not support forcing a specific tool: only 'auto' and 'none' "
            + "can be enforced by this server."),
    };

    private static (OutputConstraint? Constraint, string? Rejection) ReadConstraint(JsonElement? text)
    {
        if (text is not { ValueKind: JsonValueKind.Object } configuration
            || !configuration.TryGetProperty("format", out var format)
            || format.ValueKind is not JsonValueKind.Object)
        {
            return (null, null);
        }

        var kind = format.TryGetProperty("type", out var type) && type.ValueKind is JsonValueKind.String
            ? type.GetString()
            : null;

        return kind switch
        {
            null or "text" => (null, null),
            "json_object" => (new OutputConstraint.Json(), null),
            "json_schema" when format.TryGetProperty("schema", out var schema)
                => (new OutputConstraint.JsonSchema(schema.GetRawText()), null),
            "json_schema" => (null, "'text.format' of type 'json_schema' needs a 'schema'."),
            _ => (null, $"'text.format' does not support type '{kind}'."),
        };
    }

    private static (List<ToolDefinition>? Tools, string? Rejection) ReadTools(JsonElement? tools)
    {
        if (tools is not { ValueKind: JsonValueKind.Array } offered)
        {
            return (null, null);
        }

        List<ToolDefinition>? definitions = null;

        foreach (var tool in offered.EnumerateArray())
        {
            if (tool.ValueKind is not JsonValueKind.Object)
            {
                return (null, "every entry in 'tools' must be an object.");
            }

            var type = tool.TryGetProperty("type", out var kind) && kind.ValueKind is JsonValueKind.String
                ? kind.GetString()
                : null;

            if (type is not null and not "function")
            {
                return (null, $"'tools' does not support type '{type}': only 'function' is served here.");
            }

            // Flat, not nested. A Responses function tool carries `name` and `parameters` on the
            // tool itself; reading it the Chat way finds nothing and reports
            // "Missing required parameter: 'tools[0].name'" — the second defect in
            // BerriAI/litellm#14846.
            if (!tool.TryGetProperty("name", out var name) || name.ValueKind is not JsonValueKind.String)
            {
                return (null, "every entry in 'tools' needs a 'name'.");
            }

            var description = tool.TryGetProperty("description", out var text)
                && text.ValueKind is JsonValueKind.String
                    ? text.GetString() ?? string.Empty
                    : string.Empty;

            var parameters = tool.TryGetProperty("parameters", out var schema)
                && schema.ValueKind is JsonValueKind.Object
                    ? schema.GetRawText()
                    : "{}";

            definitions ??= [];
            definitions.Add(new ToolDefinition(name.GetString() ?? string.Empty, description, parameters));
        }

        return (definitions, null);
    }

    /// <summary>
    /// Reads the <c>input</c> field, which is a bare string or a heterogeneous item array.
    /// </summary>
    /// <returns>The reason the input was rejected, or null.</returns>
    private static string? ReadInput(JsonElement input, List<ChatMessage> messages)
    {
        if (input.ValueKind is JsonValueKind.String)
        {
            messages.Add(ChatMessage.FromText(ChatRole.User, input.GetString() ?? string.Empty));
            return null;
        }

        if (input.ValueKind is not JsonValueKind.Array)
        {
            return "'input' must be a string or an array of items.";
        }

        foreach (var item in input.EnumerateArray())
        {
            if (item.ValueKind is not JsonValueKind.Object)
            {
                return "every entry in 'input' must be an object.";
            }

            var type = item.TryGetProperty("type", out var kind) && kind.ValueKind is JsonValueKind.String
                ? kind.GetString()
                : "message";

            switch (type)
            {
                case "message":
                    if (ReadInputMessage(item, messages) is { } rejection)
                    {
                        return rejection;
                    }

                    break;

                case "function_call":
                    if (ReadFunctionCall(item, messages) is { } callRejection)
                    {
                        return callRejection;
                    }

                    break;

                case "function_call_output":
                    if (ReadFunctionCallOutput(item, messages) is { } outputRejection)
                    {
                        return outputRejection;
                    }

                    break;

                case "reasoning":
                    // Accepted and dropped. A client that streamed a reasoning item back is
                    // replaying the model's own thinking, and the canonical message has no slot for
                    // it — adding one for this surface alone would put a field in the contract that
                    // only one protocol can produce and only one can consume. Unlike
                    // previous_response_id, nothing a local model needs is lost: the assistant's
                    // visible turn and its tool calls are separate items and are carried.
                    break;

                default:
                    return $"'input' does not support items of type '{type}'.";
            }
        }

        return null;
    }

    private static string? ReadInputMessage(JsonElement item, List<ChatMessage> messages)
    {
        var role = item.TryGetProperty("role", out var value) && value.ValueKind is JsonValueKind.String
            ? value.GetString()
            : null;

        var parsed = role switch
        {
            "user" => ChatRole.User,
            "assistant" => ChatRole.Assistant,

            // The two spellings of the same thing. `developer` is the Responses-era name for the
            // instruction role and the models this daemon serves only have `system`.
            "system" or "developer" => ChatRole.System,
            _ => (ChatRole?)null,
        };

        if (parsed is not { } chatRole)
        {
            return $"'input' contains a message with an unsupported role '{role}'.";
        }

        if (item.TryGetProperty("content", out var content))
        {
            if (TryReadContent(content, out var parts, out var rejection))
            {
                messages.Add(new ChatMessage(chatRole, parts));
                return null;
            }

            return rejection;
        }

        messages.Add(new ChatMessage(chatRole, []));

        return null;
    }

    private static string? ReadFunctionCall(JsonElement item, List<ChatMessage> messages)
    {
        if (!item.TryGetProperty("call_id", out var callId) || callId.ValueKind is not JsonValueKind.String)
        {
            return "a 'function_call' item needs a 'call_id'.";
        }

        if (!item.TryGetProperty("name", out var name) || name.ValueKind is not JsonValueKind.String)
        {
            return "a 'function_call' item needs a 'name'.";
        }

        var arguments = item.TryGetProperty("arguments", out var value)
            && value.ValueKind is JsonValueKind.String
                ? value.GetString() ?? "{}"
                : "{}";

        var call = new ToolCall(callId.GetString() ?? string.Empty, name.GetString() ?? string.Empty, arguments);

        // Parallel calls arrive as separate items and belong to one assistant turn. Appending to
        // the assistant message already being built keeps them together, which is what the chat
        // template expects; a message per call would present one turn as several.
        if (messages.Count > 0
            && messages[^1] is { Role: ChatRole.Assistant, Content.Count: 0 } previous)
        {
            messages[^1] = previous with { ToolCalls = [.. previous.ToolCalls ?? [], call] };
            return null;
        }

        messages.Add(new ChatMessage(ChatRole.Assistant, [], null, [call]));
        return null;
    }

    private static string? ReadFunctionCallOutput(JsonElement item, List<ChatMessage> messages)
    {
        if (!item.TryGetProperty("call_id", out var callId) || callId.ValueKind is not JsonValueKind.String)
        {
            return "a 'function_call_output' item needs a 'call_id'.";
        }

        if (!item.TryGetProperty("output", out var output))
        {
            return "a 'function_call_output' item needs an 'output'.";
        }

        var text = output.ValueKind switch
        {
            JsonValueKind.String => output.GetString() ?? string.Empty,

            // A structured output is passed through as written. Re-encoding it would change bytes
            // the tool chose, and the model reads it as text either way.
            _ => output.GetRawText(),
        };

        messages.Add(new ChatMessage(
            ChatRole.Tool,
            [new ContentPart.Text(text)],
            callId.GetString()));

        return null;
    }

    /// <summary>
    /// Reads an item's content parts.
    /// </summary>
    /// <remarks>
    /// <b>An image is a flat string here.</b> This surface writes
    /// <c>{"type":"input_image","image_url":"data:…"}</c> while Chat Completions writes
    /// <c>{"type":"image_url","image_url":{"url":"data:…"}}</c> — the same field name holding a
    /// different kind of value. Reading one the other's way is why the two are separate readers
    /// rather than one shared with a flag.
    /// </remarks>
    private static bool TryReadContent(
        JsonElement content,
        out IReadOnlyList<ContentPart> parts,
        out string? rejection)
    {
        rejection = null;

        switch (content.ValueKind)
        {
            case JsonValueKind.String:
                parts = [new ContentPart.Text(content.GetString() ?? string.Empty)];
                return true;

            case JsonValueKind.Array:
                var read = new List<ContentPart>();
                foreach (var part in content.EnumerateArray())
                {
                    var type = part.TryGetProperty("type", out var kind) ? kind.GetString() : null;

                    switch (type)
                    {
                        case "input_text" or "output_text" or "text":
                            read.Add(new ContentPart.Text(
                                part.TryGetProperty("text", out var text) && text.ValueKind is JsonValueKind.String
                                    ? text.GetString() ?? string.Empty
                                    : string.Empty));
                            break;

                        case "input_image":
                            var url = part.TryGetProperty("image_url", out var image)
                                && image.ValueKind is JsonValueKind.String
                                    ? image.GetString()
                                    : null;

                            if (url is null && part.TryGetProperty("file_id", out _))
                            {
                                parts = [];
                                rejection = "'file_id' images are not supported: this server stores "
                                    + "no files. Send the image as a base64 data URI in 'image_url'.";
                                return false;
                            }

                            if (!MediaContent.TryReadImageUrl(url, out var picture, out rejection))
                            {
                                parts = [];
                                return false;
                            }

                            read.Add(picture);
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

    private static List<string> Close(
        ItemSequencer items,
        ResponsesEnvelope envelope,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        ref int sequence)
    {
        var frames = new List<string>();

        foreach (var frame in Render(items.CloseOpen(), ref sequence))
        {
            frames.Add(frame);
        }

        var status = StatusOf(reason);

        // The event name follows the status rather than the reason. There is no `response.cancelled`
        // in the specification's event union — `cancelled` exists only as a status — and the Node
        // accumulator ends its event switch in assertNever, so inventing one would throw inside the
        // client. Sending nothing is worse still: a client that is still connected waits for a
        // terminal event forever. `response.incomplete` is the one event whose name does not claim
        // the response finished.
        frames.Add(Lifecycle(
            status is "completed" ? "response.completed" : "response.incomplete",
            status,
            envelope,
            items.Materialize(),
            IncompleteDetails(reason),
            null,
            ToUsage(usage),
            ref sequence));

        return frames;
    }

    /// <summary>
    /// Maps a canonical finish reason onto the response status.
    /// </summary>
    /// <remarks>
    /// A truncated response is <c>incomplete</c>, never <c>completed</c>. Reporting the latter made
    /// the official Node SDK throw <c>SyntaxError: Unterminated string in JSON</c>, because it
    /// parses the accumulated text believing the model finished — openai/openai-node
    /// <see href="https://github.com/openai/openai-node/pull/1852">#1852</see>, fixing #1839. Both
    /// upstream implementations hard-code <c>completed</c>.
    /// </remarks>
    private static string StatusOf(InferenceFinishReason reason) => reason switch
    {
        InferenceFinishReason.Length => "incomplete",
        InferenceFinishReason.Cancelled => "cancelled",
        _ => "completed",
    };

    private static ResponsesIncompleteDetailsDto? IncompleteDetails(InferenceFinishReason reason)
        => reason is InferenceFinishReason.Length
            ? new ResponsesIncompleteDetailsDto { Reason = "max_output_tokens" }
            : null;

    private static ResponsesErrorDto ToError(InferenceError error) => new()
    {
        // Drawn from the specification's closed enumeration, which is mostly about images. Only
        // three of its members describe anything a local daemon can fail with.
        Code = error.Kind switch
        {
            InferenceErrorKind.InvalidRequest => "invalid_prompt",
            InferenceErrorKind.Overloaded => "rate_limit_exceeded",
            _ => "server_error",
        },
        Message = error.Detail is { Length: > 0 } detail ? $"{error.Message} {Trim(detail)}" : error.Message,
    };

    private static string Trim(string detail)
    {
        const int Limit = 400;
        var single = detail.ReplaceLineEndings(" ").Trim();
        return single.Length <= Limit ? single : single[..Limit] + "...";
    }

    private static ResponsesUsageDto? ToUsage(InferenceUsage? usage) => usage is { } counts
        ? new ResponsesUsageDto
        {
            InputTokens = counts.PromptTokens,
            InputTokensDetails = new ResponsesInputTokensDetailsDto { CachedTokens = counts.CachedPromptTokens },
            OutputTokens = counts.CompletionTokens,
            TotalTokens = counts.TotalTokens,
        }
        : null;

    private static ResponsesResponseDto Build(
        string status,
        ResponsesEnvelope envelope,
        List<ResponsesOutputItemDto> output,
        ResponsesIncompleteDetailsDto? incomplete,
        ResponsesErrorDto? error,
        ResponsesUsageDto? usage) => new()
        {
            Id = envelope.Id,
            CreatedAt = envelope.CreatedAt,
            Status = status,
            Error = error,
            IncompleteDetails = incomplete,
            Instructions = envelope.Instructions,
            MaxOutputTokens = envelope.MaxOutputTokens,
            Model = envelope.Model,
            Output = output,
            Temperature = envelope.Temperature,
            Text = envelope.Text,
            ToolChoice = envelope.ToolChoice,
            Tools = envelope.Tools,
            TopP = envelope.TopP,
            Usage = usage,
        };

    private static string Lifecycle(
        string type,
        string status,
        ResponsesEnvelope envelope,
        List<ResponsesOutputItemDto> output,
        ResponsesIncompleteDetailsDto? incomplete,
        ResponsesErrorDto? error,
        ResponsesUsageDto? usage,
        ref int sequence) => Frame(type, JsonSerializer.Serialize(
            new ResponsesLifecycleEventDto
            {
                Type = type,
                SequenceNumber = sequence++,
                Response = Build(status, envelope, output, incomplete, error, usage),
            },
            ResponsesJson.Lifecycle));

    private static List<string> Render(IEnumerable<ItemEvent> events, ref int sequence)
    {
        var frames = new List<string>();

        foreach (var evt in events)
        {
            frames.Add(Render(evt, sequence++));
        }

        return frames;
    }

    private static string Render(ItemEvent evt, int sequence) => evt.Kind switch
    {
        ItemEventKind.ItemAdded or ItemEventKind.ItemDone => Frame(
            evt.Kind is ItemEventKind.ItemAdded ? "response.output_item.added" : "response.output_item.done",
            JsonSerializer.Serialize(
                new ResponsesOutputItemEventDto
                {
                    Type = evt.Kind is ItemEventKind.ItemAdded
                        ? "response.output_item.added"
                        : "response.output_item.done",
                    SequenceNumber = sequence,
                    OutputIndex = evt.OutputIndex,
                    Item = evt.Item!,
                },
                ResponsesJson.OutputItem)),

        ItemEventKind.PartAdded or ItemEventKind.PartDone => Frame(
            evt.Kind is ItemEventKind.PartAdded ? "response.content_part.added" : "response.content_part.done",
            JsonSerializer.Serialize(
                new ResponsesContentPartEventDto
                {
                    Type = evt.Kind is ItemEventKind.PartAdded
                        ? "response.content_part.added"
                        : "response.content_part.done",
                    SequenceNumber = sequence,
                    ItemId = evt.ItemId,
                    OutputIndex = evt.OutputIndex,
                    ContentIndex = evt.ContentIndex,
                    Part = evt.Part!,
                },
                ResponsesJson.ContentPart)),

        ItemEventKind.TextDelta or ItemEventKind.TextDone => RenderText(evt, sequence),

        _ => RenderArguments(evt, sequence),
    };

    private static string RenderText(ItemEvent evt, int sequence)
    {
        var delta = evt.Kind is ItemEventKind.TextDelta;
        var type = (evt.IsReasoning, delta) switch
        {
            (true, true) => "response.reasoning_text.delta",
            (true, false) => "response.reasoning_text.done",
            (false, true) => "response.output_text.delta",
            (false, false) => "response.output_text.done",
        };

        return Frame(type, JsonSerializer.Serialize(
            new ResponsesContentTextEventDto
            {
                Type = type,
                SequenceNumber = sequence,
                ItemId = evt.ItemId,
                OutputIndex = evt.OutputIndex,
                ContentIndex = evt.ContentIndex,
                Delta = delta ? evt.Text : null,
                Text = delta ? null : evt.Text,

                // Required on a text event even when no logprobs were asked for, and absent from a
                // reasoning event. Omitting it is what broke every third-party server against SDK
                // 1.97.1 — openai/openai-python#2489.
                Logprobs = evt.IsReasoning ? null : RawJson.EmptyArray,
            },
            ResponsesJson.ContentText));
    }

    private static string RenderArguments(ItemEvent evt, int sequence)
    {
        var delta = evt.Kind is ItemEventKind.ArgumentsDelta;
        var type = delta
            ? "response.function_call_arguments.delta"
            : "response.function_call_arguments.done";

        return Frame(type, JsonSerializer.Serialize(
            new ResponsesFunctionArgumentsEventDto
            {
                Type = type,
                SequenceNumber = sequence,
                ItemId = evt.ItemId,
                OutputIndex = evt.OutputIndex,
                Delta = delta ? evt.Text : null,
                Arguments = delta ? null : evt.Text,
                Name = delta ? null : evt.Name,
            },
            ResponsesJson.FunctionArguments));
    }

    private static void Drain(IEnumerable<ItemEvent> events)
    {
        foreach (var _ in events)
        {
        }
    }

    private static string Frame(string name, string payload)
        => string.Create(CultureInfo.InvariantCulture, $"event: {name}\ndata: {payload}\n\n");

    private enum ItemEventKind
    {
        ItemAdded,
        PartAdded,
        TextDelta,
        TextDone,
        PartDone,
        ArgumentsDelta,
        ArgumentsDone,
        ItemDone,
    }

    private readonly record struct ItemEvent(
        ItemEventKind Kind,
        int OutputIndex,
        int ContentIndex,
        string ItemId,
        bool IsReasoning,
        string? Text = null,
        string? Name = null,
        ResponsesContentPartDto? Part = null,
        ResponsesOutputItemDto? Item = null);

    /// <summary>
    /// Allocates output items and content parts, and describes the transitions between them.
    /// </summary>
    /// <remarks>
    /// Indices come from counters incremented when an item or a part is actually opened, never from
    /// a calculation over what the response turned out to contain. Both official accumulators use
    /// them as direct subscripts — the Python SDK raises <c>IndexError</c> on
    /// <c>snapshot.output[event.output_index]</c> and the Node SDK throws
    /// <c>OpenAIError("missing output at index N")</c> — so an index that names something never
    /// announced crashes the client rather than confusing it.
    /// </remarks>
    private sealed class ItemSequencer(string responseId)
    {
        private readonly List<Item> _items = [];
        private readonly Dictionary<string, int> _tools = new(StringComparer.Ordinal);

        // Item identifiers are derived from the response they belong to rather than randomised.
        // Both upstreams generate them at random, which makes a stream impossible to pin as bytes
        // and an identifier impossible to trace back to the response that produced it.
        private readonly string _suffix = responseId.StartsWith("resp_", StringComparison.Ordinal)
            ? responseId["resp_".Length..]
            : responseId;

        private int _open = -1;

        public IEnumerable<ItemEvent> Text(string text) => Append(ItemKind.Message, text);

        public IEnumerable<ItemEvent> Reasoning(string text) => Append(ItemKind.Reasoning, text);

        public IEnumerable<ItemEvent> StartTool(string callId, string toolName)
        {
            foreach (var closing in CloseOpen())
            {
                yield return closing;
            }

            _open = _items.Count;
            _tools[callId] = _open;

            // Two identifiers, not one. `id` names the output item and `call_id` is the handle a
            // client puts on the function_call_output it sends back; conflating them makes a
            // multi-turn tool conversation impossible to correlate.
            var item = new Item(ItemKind.FunctionCall, Identify("fc_", _open))
            {
                CallId = callId,
                Name = toolName,
            };

            _items.Add(item);

            yield return new ItemEvent(
                ItemEventKind.ItemAdded,
                _open,
                0,
                item.Id,
                false,
                Item: Materialize(item, "in_progress"));
        }

        public IEnumerable<ItemEvent> ToolArguments(string callId, string fragment)
        {
            if (fragment.Length == 0 || !_tools.TryGetValue(callId, out var index))
            {
                yield break;
            }

            _items[index].Buffer.Append(fragment);

            // Forwarded as it arrives, because that is what the event is for. A renderer that
            // buffers the whole document and emits it once is ollama's Chat defect (#9092) wearing
            // a different event name.
            yield return new ItemEvent(
                ItemEventKind.ArgumentsDelta,
                index,
                0,
                _items[index].Id,
                false,
                Text: fragment);
        }

        public IEnumerable<ItemEvent> CloseOpen()
        {
            if (_open < 0)
            {
                yield break;
            }

            var closing = _open;
            var item = _items[closing];
            _open = -1;

            if (item.Kind is ItemKind.FunctionCall)
            {
                yield return new ItemEvent(
                    ItemEventKind.ArgumentsDone,
                    closing,
                    0,
                    item.Id,
                    false,
                    Text: item.Buffer.ToString(),
                    Name: item.Name);
            }
            else
            {
                var reasoning = item.Kind is ItemKind.Reasoning;
                var text = item.Buffer.ToString();

                yield return new ItemEvent(ItemEventKind.TextDone, closing, 0, item.Id, reasoning, Text: text);
                yield return new ItemEvent(
                    ItemEventKind.PartDone,
                    closing,
                    0,
                    item.Id,
                    reasoning,
                    Part: Part(item.Kind, text));
            }

            yield return new ItemEvent(
                ItemEventKind.ItemDone,
                closing,
                0,
                item.Id,
                false,
                Item: Materialize(item, "completed"));
        }

        public List<ResponsesOutputItemDto> Materialize()
            => [.. _items.Select(item => Materialize(item, "completed"))];

        private string Identify(string prefix, int outputIndex)
            => string.Create(CultureInfo.InvariantCulture, $"{prefix}{_suffix}_{outputIndex}");

        private static ResponsesContentPartDto Part(ItemKind kind, string text) => kind is ItemKind.Reasoning ? new ResponsesContentPartDto { Type = "reasoning_text", Text = text }
            : new ResponsesContentPartDto
            {
                Type = "output_text",
                Text = text,

                // Required on an output_text part. `logprobs` is not, and is left off rather than
                // written empty, because the part shape and the event shape disagree about it.
                Annotations = RawJson.EmptyArray,
            };

        private static ResponsesOutputItemDto Materialize(Item item, string status) => item.Kind switch
        {
            ItemKind.FunctionCall => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "function_call",
                Status = status,
                CallId = item.CallId,
                Name = item.Name,
                Arguments = item.Buffer.ToString(),
            },

            ItemKind.Reasoning => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "reasoning",
                Status = status,

                // Required on a reasoning item and empty on purpose: the raw thinking goes in
                // `content`, because calling it a summary would be a claim about text nobody
                // summarised.
                Summary = RawJson.EmptyArray,
                Content = status is "in_progress"
                    ? []
                    : [Part(ItemKind.Reasoning, item.Buffer.ToString())],
            },

            _ => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "message",
                Status = status,
                Role = "assistant",
                Content = status is "in_progress" ? [] : [Part(ItemKind.Message, item.Buffer.ToString())],
            },
        };

        private IEnumerable<ItemEvent> Append(ItemKind kind, string text)
        {
            if (text.Length == 0)
            {
                yield break;
            }

            if (_open < 0 || _items[_open].Kind != kind)
            {
                foreach (var closing in CloseOpen())
                {
                    yield return closing;
                }

                _open = _items.Count;
                var opened = new Item(kind, Identify(kind is ItemKind.Reasoning ? "rs_" : "msg_", _open));

                _items.Add(opened);

                yield return new ItemEvent(
                    ItemEventKind.ItemAdded,
                    _open,
                    0,
                    opened.Id,
                    kind is ItemKind.Reasoning,
                    Item: Materialize(opened, "in_progress"));

                // Opened even for reasoning, which llama.cpp does not do. The Node accumulator
                // subscripts `output.content[content_index]` on a reasoning delta and throws
                // OpenAIError("missing content at index 0") when nothing announced the part.
                yield return new ItemEvent(
                    ItemEventKind.PartAdded,
                    _open,
                    0,
                    opened.Id,
                    kind is ItemKind.Reasoning,
                    Part: Part(kind, string.Empty));
            }

            _items[_open].Buffer.Append(text);

            yield return new ItemEvent(
                ItemEventKind.TextDelta,
                _open,
                0,
                _items[_open].Id,
                kind is ItemKind.Reasoning,
                Text: text);
        }

        private enum ItemKind
        {
            Message,
            Reasoning,
            FunctionCall,
        }

        private sealed class Item(ItemKind kind, string id)
        {
            public ItemKind Kind { get; } = kind;

            public string Id { get; } = id;

            public string? CallId { get; init; }

            public string? Name { get; init; }

            public StringBuilder Buffer { get; } = new();
        }
    }
}
