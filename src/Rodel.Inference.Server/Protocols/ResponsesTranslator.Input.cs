// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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

        if (request.Reasoning?.Effort is not null && string.IsNullOrWhiteSpace(request.Reasoning.Effort))
        {
            return (null, null, "'reasoning.effort' must not be empty.");
        }

        if (request.ReasoningBudgetTokens is < -1)
        {
            return (null, null, "'reasoning_budget_tokens' must be at least -1.");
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

        var (toolChoice, toolChoiceRejection) = ToolChoicePolicy.ReadResponses(request.ToolChoice, tools);
        if (toolChoiceRejection is not null)
        {
            return (null, null, toolChoiceRejection);
        }

        var sampling = new SamplingOptions
        {
            Temperature = request.Temperature,
            TopP = request.TopP,
            MaxTokens = request.MaxOutputTokens,
            ReasoningEffort = request.Reasoning?.Effort?.Trim(),
            ReasoningBudgetTokens = request.ReasoningBudgetTokens,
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
            Text = Canonicalize(request.Text) ?? ResponsesJsonValues.DefaultTextConfig,
            ToolChoice = Canonicalize(request.ToolChoice) ?? ResponsesJsonValues.AutoToolChoice,
            Tools = Canonicalize(request.Tools) ?? RawJson.EmptyArray,
        };

        // `tool_choice: "none"` is honoured exactly, by not offering the tools at all, rather than
        // being echoed and disregarded. The tools stay in the echo because that is what the request
        // configured; what changes is what the model is given.
        return (
            new InferenceRequest(messages, sampling, toolChoice is ToolChoice.None ? null : tools, constraint)
            {
                ToolChoice = toolChoice,
            },
            envelope,
            null);
    }

    private static RawJson? Canonicalize(JsonElement? element)
        => element is { ValueKind: not JsonValueKind.Undefined and not JsonValueKind.Null } value
            ? JsonShape.ToCompactRawJson(value)
            : null;

    private static (OutputConstraint? Constraint, string? Rejection) ReadConstraint(JsonElement? text)
    {
        if (text is null or { ValueKind: JsonValueKind.Undefined or JsonValueKind.Null })
        {
            return (null, null);
        }

        if (text.Value.ValueKind is not JsonValueKind.Object)
        {
            return (null, "'text' must be an object.");
        }

        var configuration = text.Value;
        if (!configuration.TryGetProperty("format", out var format)
            || format.ValueKind is JsonValueKind.Null)
        {
            return (null, null);
        }

        if (format.ValueKind is not JsonValueKind.Object)
        {
            return (null, "'text.format' must be an object.");
        }

        if (!JsonShape.TryReadOptionalString(format, "type", out var kind))
        {
            return (null, "'text.format.type' must be a string.");
        }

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
        if (tools is null or { ValueKind: JsonValueKind.Undefined or JsonValueKind.Null })
        {
            return (null, null);
        }

        if (tools.Value.ValueKind is not JsonValueKind.Array)
        {
            return (null, "'tools' must be an array.");
        }

        var offered = tools.Value;
        List<ToolDefinition>? definitions = null;
        var seenNames = new HashSet<string>(StringComparer.Ordinal);

        foreach (var tool in offered.EnumerateArray())
        {
            if (tool.ValueKind is not JsonValueKind.Object)
            {
                return (null, "every entry in 'tools' must be an object.");
            }

            if (!JsonShape.TryReadOptionalString(tool, "type", out var type))
            {
                return (null, "every entry in 'tools' must have a string 'type'.");
            }

            if (type is not null and not "function")
            {
                return (null, $"'tools' does not support type '{type}': only 'function' is served here.");
            }

            // Flat, not nested. A Responses function tool carries `name` and `parameters` on the
            // tool itself; reading it the Chat way finds nothing and reports
            // "Missing required parameter: 'tools[0].name'" — the second defect in
            // BerriAI/litellm#14846.
            if (!JsonShape.TryReadRequiredString(tool, "name", out var toolName)
                || toolName is not { Length: > 0 })
            {
                return (null, "every entry in 'tools' needs a 'name'.");
            }

            if (!seenNames.Add(toolName))
            {
                return (null, $"duplicate tool name '{toolName}' in 'tools'.");
            }

            if (!JsonShape.TryReadOptionalString(tool, "description", out var description))
            {
                return (null, $"tool '{toolName}' must have a string 'description'.");
            }

            var parameters = tool.TryGetProperty("parameters", out var schema)
                && schema.ValueKind is JsonValueKind.Object
                    ? schema.GetRawText()
                    : "{}";

            definitions ??= [];
            definitions.Add(new ToolDefinition(toolName, description ?? string.Empty, parameters));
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

        var pendingAssistant = new AssistantTurnBuilder();

        foreach (var item in input.EnumerateArray())
        {
            if (item.ValueKind is not JsonValueKind.Object)
            {
                return "every entry in 'input' must be an object.";
            }

            if (!JsonShape.TryReadOptionalString(item, "type", out var declaredType))
            {
                return "'input' item 'type' must be a string.";
            }

            var type = declaredType ?? "message";

            switch (type)
            {
                case "message":
                    if (ReadInputMessage(item, messages, ref pendingAssistant) is { } rejection)
                    {
                        return rejection;
                    }

                    break;

                case "function_call":
                    if (ReadFunctionCall(item, ref pendingAssistant) is { } callRejection)
                    {
                        return callRejection;
                    }

                    break;

                case "function_call_output":
                    pendingAssistant.Flush(messages);
                    if (ReadFunctionCallOutput(item, messages) is { } outputRejection)
                    {
                        return outputRejection;
                    }

                    break;

                case "reasoning":
                    ReadReasoning(item, ref pendingAssistant);
                    break;

                default:
                    return $"'input' does not support items of type '{type}'.";
            }
        }

        pendingAssistant.Flush(messages);
        return null;
    }

    private static string? ReadInputMessage(
        JsonElement item,
        List<ChatMessage> messages,
        ref AssistantTurnBuilder pendingAssistant)
    {
        var role = JsonShape.TryReadRequiredString(item, "role", out var roleText)
            ? roleText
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
            if (!TryReadContent(content, out var parts, out var rejection))
            {
                return rejection;
            }

            if (chatRole is ChatRole.Assistant)
            {
                // A reasoning item and the visible answer are separate wire items in one turn.
                if (pendingAssistant.CanAttachAssistantContent)
                {
                    pendingAssistant.SetContent(parts);
                }
                else
                {
                    pendingAssistant.Flush(messages);
                    pendingAssistant.StartContent(parts);
                }
            }
            else
            {
                pendingAssistant.Flush(messages);
                messages.Add(new ChatMessage(chatRole, parts));
            }

            return null;
        }

        pendingAssistant.Flush(messages);
        if (chatRole is ChatRole.Assistant)
        {
            pendingAssistant.StartContent([]);
        }
        else
        {
            messages.Add(new ChatMessage(chatRole, []));
        }

        return null;
    }

    private static void ReadReasoning(JsonElement item, ref AssistantTurnBuilder pendingAssistant)
    {
        // Replay only raw reasoning this server emits. Summaries and encrypted provider state are
        // not interchangeable with it; an empty/opaque reasoning item still remains compatible.
        if (!item.TryGetProperty("content", out var content) || content.ValueKind is not JsonValueKind.Array)
        {
            return;
        }

        foreach (var part in content.EnumerateArray())
        {
            if (part.ValueKind is JsonValueKind.Object
                && JsonShape.TryReadRequiredString(part, "type", out var type)
                && type is "reasoning_text"
                && JsonShape.TryReadRequiredString(part, "text", out var text)
                && text is { Length: > 0 })
            {
                pendingAssistant.AppendReasoning(text);
            }
        }
    }

    private static string? ReadFunctionCall(JsonElement item, ref AssistantTurnBuilder pendingAssistant)
    {
        if (!JsonShape.TryReadRequiredString(item, "call_id", out var callId))
        {
            return "a 'function_call' item needs a 'call_id'.";
        }

        if (!JsonShape.TryReadRequiredString(item, "name", out var name))
        {
            return "a 'function_call' item needs a 'name'.";
        }

        if (!JsonShape.TryReadOptionalString(item, "arguments", out var arguments))
        {
            return "'function_call.arguments' must be a string.";
        }

        // Parallel calls arrive as separate items and belong to one assistant turn. Accumulating
        // into a mutable per-turn builder keeps parallel turns linear rather than O(N^2).
        pendingAssistant.AddToolCall(new ToolCall(
            callId ?? string.Empty,
            name ?? string.Empty,
            arguments ?? "{}"));
        return null;
    }

    private static string? ReadFunctionCallOutput(JsonElement item, List<ChatMessage> messages)
    {
        if (!JsonShape.TryReadRequiredString(item, "call_id", out var callId))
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
            callId));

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
            case JsonValueKind.Null or JsonValueKind.Undefined:
                parts = [];
                return true;

            case JsonValueKind.String:
                parts = [new ContentPart.Text(content.GetString() ?? string.Empty)];
                return true;

            case JsonValueKind.Array:
                var read = new List<ContentPart>();
                foreach (var part in content.EnumerateArray())
                {
                    if (part.ValueKind is not JsonValueKind.Object)
                    {
                        parts = [];
                        rejection = "every content part must be an object.";
                        return false;
                    }

                    if (!JsonShape.TryReadRequiredString(part, "type", out var type) || type is not { Length: > 0 })
                    {
                        parts = [];
                        rejection = "every content part needs a 'type'.";
                        return false;
                    }

                    switch (type)
                    {
                        case "input_text" or "output_text" or "text":
                            if (!JsonShape.TryReadOptionalString(part, "text", out var text))
                            {
                                parts = [];
                                rejection = $"'{type}' content part requires a string 'text' field.";
                                return false;
                            }

                            read.Add(new ContentPart.Text(text ?? string.Empty));
                            break;

                        case "input_image":
                            if (!JsonShape.TryReadOptionalString(part, "image_url", out var url))
                            {
                                parts = [];
                                rejection = "'input_image.image_url' must be a string.";
                                return false;
                            }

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
                            rejection = $"'{type}' content parts are not supported.";
                            return false;
                    }
                }

                parts = read;
                return true;

            default:
                parts = [];
                rejection = "a message's 'content' must be a string or an array of content parts.";
                return false;
        }
    }

    private struct AssistantTurnBuilder
    {
        private IReadOnlyList<ContentPart>? _content;
        private List<ToolCall>? _toolCalls;
        private StringBuilder? _reasoning;

        public readonly bool HasPending
            => _content is not null || _toolCalls is not null || _reasoning is not null;

        public readonly bool CanAttachAssistantContent
            => _reasoning is not null && _content is null && _toolCalls is null;

        public void SetContent(IReadOnlyList<ContentPart> parts) => _content = parts;

        public void StartContent(IReadOnlyList<ContentPart> parts) => _content = parts;

        public void AppendReasoning(string text)
        {
            _reasoning ??= new StringBuilder();
            _reasoning.Append(text);
        }

        public void AddToolCall(ToolCall call)
        {
            _toolCalls ??= [];
            _toolCalls.Add(call);
        }

        public void Flush(List<ChatMessage> messages)
        {
            if (!HasPending)
            {
                return;
            }

            messages.Add(new ChatMessage(
                ChatRole.Assistant,
                _content ?? [],
                null,
                _toolCalls)
            {
                ReasoningContent = _reasoning is { Length: > 0 } ? _reasoning.ToString() : null,
            });

            _content = null;
            _toolCalls = null;
            _reasoning = null;
        }
    }
}
