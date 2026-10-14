using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Reading a Responses request into the canonical request shape.</summary>
internal static partial class ResponsesTranslator
{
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
                    ReadReasoning(item, messages);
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
                // A reasoning item and the visible answer are separate wire items in one turn.
                if (chatRole is ChatRole.Assistant && messages.Count > 0
                    && messages[^1] is { Role: ChatRole.Assistant, Content.Count: 0, ToolCalls: null, ReasoningContent: not null } prior)
                {
                    messages[^1] = prior with { Content = parts };
                }
                else
                {
                    messages.Add(new ChatMessage(chatRole, parts));
                }

                return null;
            }

            return rejection;
        }

        messages.Add(new ChatMessage(chatRole, []));

        return null;
    }

    private static void ReadReasoning(JsonElement item, List<ChatMessage> messages)
    {
        // Replay only raw reasoning this server emits. Summaries and encrypted provider state are
        // not interchangeable with it; an empty/opaque reasoning item still remains compatible.
        if (!item.TryGetProperty("content", out var content) || content.ValueKind is not JsonValueKind.Array)
        {
            return;
        }

        var reasoning = new StringBuilder();
        foreach (var part in content.EnumerateArray())
        {
            if (part.ValueKind is JsonValueKind.Object
                && part.TryGetProperty("type", out var type) && type.ValueKind is JsonValueKind.String
                && type.GetString() is "reasoning_text"
                && part.TryGetProperty("text", out var text) && text.ValueKind is JsonValueKind.String)
            {
                reasoning.Append(text.GetString());
            }
        }

        if (reasoning.Length == 0)
        {
            return;
        }

        if (messages.Count > 0 && messages[^1] is { Role: ChatRole.Assistant } previous)
        {
            messages[^1] = previous with { ReasoningContent = previous.ReasoningContent + reasoning };
        }
        else
        {
            messages.Add(new ChatMessage(ChatRole.Assistant, []) { ReasoningContent = reasoning.ToString() });
        }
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
            && messages[^1] is { Role: ChatRole.Assistant } previous)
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
}
