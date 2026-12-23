// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Reading an Anthropic Messages request into the canonical request shape.</summary>
internal static partial class AnthropicMessagesTranslator
{
    /// <summary>
    /// Reads an Anthropic request into the canonical request shape.
    /// </summary>
    /// <param name="request">The parsed request body.</param>
    /// <returns>The canonical request, or the reason it was rejected.</returns>
    public static (InferenceRequest? Request, string? Rejection) ToInferenceRequest(
        AnthropicMessagesRequestDto request)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.Messages is not { Count: > 0 })
        {
            return (null, "'messages' is required and must not be empty.");
        }

        // Required by the specification, and every official SDK types it as such. Substituting a
        // default would silently cap a response at a budget the caller never chose.
        if (request.MaxTokens is not { } maxTokens)
        {
            return (null, "'max_tokens' is required.");
        }

        if (maxTokens <= 0)
        {
            return (null, "'max_tokens' must be greater than zero.");
        }

        if (request.StopSequences is { Count: > 0 } stopsCheck && stopsCheck.Any(stop => stop is null))
        {
            return (null, "'stop_sequences' must not contain nulls.");
        }

        var messages = new List<ChatMessage>(request.Messages.Count + 1);

        if (request.System is { } system && system.ValueKind is not JsonValueKind.Null)
        {
            var (prompt, systemRejection) = ReadSystem(system);
            if (systemRejection is not null)
            {
                return (null, systemRejection);
            }

            if (prompt is { Length: > 0 })
            {
                messages.Add(ChatMessage.FromText(ChatRole.System, prompt));
            }
        }

        foreach (var message in request.Messages)
        {
            if (message is null)
            {
                return (null, "every entry in 'messages' must be an object.");
            }

            var role = message.Role switch
            {
                "assistant" => ChatRole.Assistant,
                "user" => ChatRole.User,
                _ => (ChatRole?)null,
            };

            if (role is not { } parsed)
            {
                return (
                    null,
                    $"'{message.Role}' is not a supported message role. Messages are 'user' or "
                        + "'assistant'; a system prompt is the top-level 'system' field.");
            }

            var rejection = ReadMessage(parsed, message.Content, messages);
            if (rejection is not null)
            {
                return (null, rejection);
            }
        }

        List<ToolDefinition>? tools = null;
        if (request.Tools is { Count: > 0 } offered)
        {
            tools = new List<ToolDefinition>(offered.Count);
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in offered)
            {
                if (tool is null || tool.Name is not { Length: > 0 } name)
                {
                    return (null, "every entry in 'tools' needs a name.");
                }

                if (!seenNames.Add(name))
                {
                    return (null, $"duplicate tool name '{name}' in 'tools'.");
                }

                if (tool.InputSchema is not { } schema || schema.ValueKind is not JsonValueKind.Object)
                {
                    return (null, $"tool '{name}' needs an 'input_schema' object.");
                }

                tools.Add(new ToolDefinition(name, tool.Description ?? string.Empty, schema.GetRawText()));
            }
        }

        ToolChoice? toolChoice = null;
        if (request.ToolChoice is { } choice)
        {
            if (string.IsNullOrWhiteSpace(choice.Type))
            {
                return (null, "'tool_choice.type' is required.");
            }

            switch (choice.Type)
            {
                case "auto":
                    toolChoice = new ToolChoice.Auto();
                    break;
                case "none":
                    toolChoice = new ToolChoice.None();
                    tools = null;
                    break;
                case "any":
                    if (tools is not { Count: > 0 })
                    {
                        return (null, "'tool_choice' of type 'any' requires at least one entry in 'tools'.");
                    }

                    toolChoice = new ToolChoice.Required();
                    break;
                case "tool":
                    if (string.IsNullOrWhiteSpace(choice.Name))
                    {
                        return (null, "'tool_choice' of type 'tool' requires a non-empty 'name'.");
                    }

                    var matches = tools?.Count(tool => string.Equals(tool.Name, choice.Name, StringComparison.Ordinal)) ?? 0;
                    if (matches == 0)
                    {
                        return (null, $"'tool_choice' names '{choice.Name}', which is not present in 'tools'.");
                    }

                    if (matches > 1)
                    {
                        return (null, $"'tool_choice' names '{choice.Name}', which matches multiple entries in 'tools'.");
                    }

                    toolChoice = new ToolChoice.Named(choice.Name);
                    break;
                default:
                    return (
                        null,
                        $"'tool_choice' of type '{choice.Type}' is not supported; expected 'auto', 'none', 'any' or 'tool'.");
            }
        }

        string? reasoningEffort = null;
        int? reasoningBudget = null;
        if (request.OutputConfig?.Effort is not null)
        {
            if (string.IsNullOrWhiteSpace(request.OutputConfig.Effort))
            {
                return (null, "'output_config.effort' must not be empty.");
            }

            reasoningEffort = request.OutputConfig.Effort.Trim();
        }

        if (request.Thinking is { } thinking)
        {
            switch (thinking.Type)
            {
                case "enabled":
                    if (thinking.BudgetTokens is not { } budget || budget <= 0)
                    {
                        return (null, "'thinking.budget_tokens' must be a positive integer when thinking is enabled.");
                    }

                    reasoningBudget = budget;
                    break;
                case "disabled":
                    if (reasoningEffort is not null
                        && !string.Equals(reasoningEffort, "none", StringComparison.OrdinalIgnoreCase)
                        && !string.Equals(reasoningEffort, "off", StringComparison.OrdinalIgnoreCase))
                    {
                        return (null, "'thinking' type 'disabled' conflicts with 'output_config.effort'.");
                    }

                    reasoningEffort = "none";
                    reasoningBudget = 0;
                    break;
                case "adaptive":
                    break;
                default:
                    return (
                        null,
                        $"'thinking.type' of '{thinking.Type ?? "(missing)"}' is not supported; expected 'enabled', 'disabled' or 'adaptive'.");
            }
        }

        var sampling = new SamplingOptions
        {
            Temperature = request.Temperature,
            TopP = request.TopP,
            TopK = request.TopK,
            MaxTokens = maxTokens,
            StopSequences = request.StopSequences is { Count: > 0 } stops ? [.. stops] : [],
            ReasoningEffort = reasoningEffort,
            ReasoningBudgetTokens = reasoningBudget,
        };

        return (new InferenceRequest(messages, sampling, tools) { ToolChoice = toolChoice }, null);
    }

    private static (string? Prompt, string? Rejection) ReadSystem(JsonElement system)
    {
        if (system.ValueKind is JsonValueKind.String)
        {
            return (system.GetString() ?? string.Empty, null);
        }

        if (system.ValueKind is not JsonValueKind.Array)
        {
            return (null, "'system' must be a string or an array of text blocks.");
        }

        var builder = new StringBuilder();
        foreach (var block in system.EnumerateArray())
        {
            if (block.ValueKind is not JsonValueKind.Object)
            {
                return (null, "every entry in 'system' must be an object.");
            }

            if (!JsonShape.TryReadRequiredString(block, "type", out var type))
            {
                return (null, "every 'system' block needs a string 'type'.");
            }

            if (type is not "text")
            {
                return (null, $"'{type}' is not a supported 'system' block type; only 'text' is.");
            }

            if (!JsonShape.TryReadOptionalString(block, "text", out var text))
            {
                return (null, "'system' text blocks require a string 'text' field.");
            }

            if (text is { Length: > 0 })
            {
                builder.Append(text);
            }
        }

        return (builder.ToString(), null);
    }

    private static string? ReadMessage(ChatRole role, JsonElement? content, List<ChatMessage> into)
    {
        if (content is not { } body || body.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            into.Add(new ChatMessage(role, []));
            return null;
        }

        if (body.ValueKind is JsonValueKind.String)
        {
            into.Add(ChatMessage.FromText(role, body.GetString() ?? string.Empty));
            return null;
        }

        if (body.ValueKind is not JsonValueKind.Array)
        {
            return "a message's 'content' must be a string or an array of content blocks.";
        }

        var parts = new List<ContentPart>();
        var reasoning = new StringBuilder();
        List<ToolCall>? calls = null;
        List<ChatMessage>? results = null;

        foreach (var block in body.EnumerateArray())
        {
            if (block.ValueKind is not JsonValueKind.Object)
            {
                return "every content block must be an object.";
            }

            if (!JsonShape.TryReadRequiredString(block, "type", out var type))
            {
                return "every content block needs a string 'type'.";
            }

            switch (type)
            {
                case "text":
                    if (!JsonShape.TryReadOptionalString(block, "text", out var text))
                    {
                        return "'text' content block requires a string 'text' field.";
                    }

                    parts.Add(new ContentPart.Text(text ?? string.Empty));
                    break;

                case "thinking":
                    if (!JsonShape.TryReadOptionalString(block, "thinking", out var thought))
                    {
                        return "'thinking' content block requires a string 'thinking' field.";
                    }

                    if (thought is { Length: > 0 })
                    {
                        reasoning.Append(thought);
                    }

                    break;

                // Encrypted provider state is not raw reasoning and cannot be interpreted here.
                case "redacted_thinking":
                    break;

                case "image":
                    if (!block.TryGetProperty("source", out var source) || source.ValueKind is not JsonValueKind.Object)
                    {
                        return "an 'image' block needs a 'source' with a 'type'.";
                    }

                    if (!JsonShape.TryReadRequiredString(source, "type", out var sourceType))
                    {
                        return "an 'image' block needs a 'source' with a 'type'.";
                    }

                    switch (sourceType)
                    {
                        case "base64":
                            if (!JsonShape.TryReadOptionalString(source, "media_type", out var mediaType))
                            {
                                return "'image.source.media_type' must be a string.";
                            }

                            if (!JsonShape.TryReadOptionalString(source, "data", out var data))
                            {
                                return "'image.source.data' must be a string.";
                            }

                            if (!MediaContent.TryReadImageData(
                                mediaType,
                                data,
                                out var picture,
                                out var rejected))
                            {
                                return rejected;
                            }

                            parts.Add(picture);
                            break;

                        // Accepted by the shape and refused on purpose. Fetching it would make this
                        // machine issue a request chosen by the caller, which is the SSRF that vLLM
                        // and llama-cpp-python both shipped; upstream's own server does fetch it and
                        // offers no way to stop.
                        case "url":
                            return "'url' image sources are not fetched by this server. Send the "
                                + "image as a base64 source instead.";

                        case "file":
                            return "'file' image sources are not supported: this server stores no "
                                + "files. Send the image as a base64 source instead.";

                        default:
                            return sourceType is { Length: > 0 }
                                ? $"'{sourceType}' image sources are not supported."
                                : "an 'image' block needs a 'source' with a 'type'.";
                    }

                    break;

                case "tool_use":
                    if (!JsonShape.TryReadOptionalString(block, "id", out var id))
                    {
                        return "'tool_use.id' must be a string.";
                    }

                    if (!JsonShape.TryReadOptionalString(block, "name", out var name))
                    {
                        return "'tool_use.name' must be a string.";
                    }

                    calls ??= [];
                    calls.Add(new ToolCall(
                        id ?? string.Empty,
                        name ?? string.Empty,
                        block.TryGetProperty("input", out var input) ? input.GetRawText() : "{}"));
                    break;

                case "tool_result":
                    if (!JsonShape.TryReadOptionalString(block, "tool_use_id", out var toolUseId))
                    {
                        return "'tool_result.tool_use_id' must be a string.";
                    }

                    if (!TryReadToolResultText(block, out var toolResultText, out var toolResultRejection))
                    {
                        return toolResultRejection;
                    }

                    results ??= [];
                    results.Add(new ChatMessage(
                        ChatRole.Tool,
                        [new ContentPart.Text(toolResultText)],
                        toolUseId));
                    break;

                case var other:
                    return $"'{other}' content blocks are not supported.";
            }
        }

        // Tool results are emitted ahead of anything else the same message carried, because a
        // result has to stay adjacent to the call it answers. llama.cpp appends them afterwards,
        // which separates the pair whenever a client puts text in the same turn.
        if (results is not null)
        {
            into.AddRange(results);
        }

        if (parts.Count > 0 || reasoning.Length > 0 || calls is not null)
        {
            into.Add(new ChatMessage(role, parts, null, calls)
            {
                ReasoningContent = reasoning.Length > 0 ? reasoning.ToString() : null,
            });
        }

        return null;
    }

    private static bool TryReadToolResultText(
        JsonElement block,
        out string text,
        out string? rejection)
    {
        rejection = null;
        if (!block.TryGetProperty("content", out var content)
            || content.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            text = string.Empty;
            return true;
        }

        if (content.ValueKind is JsonValueKind.String)
        {
            text = content.GetString() ?? string.Empty;
            return true;
        }

        if (content.ValueKind is not JsonValueKind.Array)
        {
            text = string.Empty;
            rejection = "'tool_result.content' must be a string or an array of content blocks.";
            return false;
        }

        var builder = new StringBuilder();
        foreach (var part in content.EnumerateArray())
        {
            if (part.ValueKind is not JsonValueKind.Object)
            {
                text = string.Empty;
                rejection = "every entry in 'tool_result.content' must be an object.";
                return false;
            }

            if (!JsonShape.TryReadRequiredString(part, "type", out var type))
            {
                text = string.Empty;
                rejection = "every entry in 'tool_result.content' needs a string 'type'.";
                return false;
            }

            if (type is "text")
            {
                if (!JsonShape.TryReadOptionalString(part, "text", out var value))
                {
                    text = string.Empty;
                    rejection = "'tool_result' text blocks require a string 'text' field.";
                    return false;
                }

                if (value is { Length: > 0 })
                {
                    builder.Append(value);
                }
            }
        }

        text = builder.ToString();
        return true;
    }
}
