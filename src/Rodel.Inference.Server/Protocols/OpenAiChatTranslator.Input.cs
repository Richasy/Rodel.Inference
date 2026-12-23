// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Reading an OpenAI Chat Completions request into the canonical request shape.</summary>
internal static partial class OpenAiChatTranslator
{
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
            if (message is null)
            {
                return (null, "every entry in 'messages' must be an object.");
            }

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
                calls = new List<ToolCall>(history.Count);
                foreach (var call in history)
                {
                    if (call is null)
                    {
                        return (null, "every entry in 'tool_calls' must be an object.");
                    }

                    if (call.Function is null)
                    {
                        return (null, "every entry in 'tool_calls' needs a 'function' object.");
                    }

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
            tools = new List<ToolDefinition>(offered.Count);
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in offered)
            {
                if (tool is null || tool.Function is not { Name: { Length: > 0 } name })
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
            case null:
            case { ValueKind: JsonValueKind.Null or JsonValueKind.Undefined }:
                parts = [];
                return true;

            case { ValueKind: JsonValueKind.String } text:
                parts = [new ContentPart.Text(text.GetString() ?? string.Empty)];
                return true;

            case { ValueKind: JsonValueKind.Array } array:
                var read = new List<ContentPart>();
                foreach (var part in array.EnumerateArray())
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
                        case "text" or "input_text":
                            if (!JsonShape.TryReadOptionalString(part, "text", out var textValue))
                            {
                                parts = [];
                                rejection = $"'{type}' content part requires a string 'text' field.";
                                return false;
                            }

                            read.Add(new ContentPart.Text(textValue ?? string.Empty));
                            break;

                        case "image_url":
                            // The nested object form. The Responses surface spells the same thing
                            // as a flat string, which is why the two are not one reader.
                            string? url = null;
                            if (part.TryGetProperty("image_url", out var image))
                            {
                                if (image.ValueKind is not JsonValueKind.Object)
                                {
                                    parts = [];
                                    rejection = "'image_url' must be an object containing a 'url' string.";
                                    return false;
                                }

                                if (!JsonShape.TryReadOptionalString(image, "url", out url))
                                {
                                    parts = [];
                                    rejection = "'image_url.url' must be a string.";
                                    return false;
                                }
                            }

                            if (!MediaContent.TryReadImageUrl(url, out var picture, out rejection))
                            {
                                parts = [];
                                return false;
                            }

                            read.Add(picture);
                            break;

                        case "input_audio":
                            string? format = null;
                            string? data = null;
                            if (part.TryGetProperty("input_audio", out var sound))
                            {
                                if (sound.ValueKind is not JsonValueKind.Object)
                                {
                                    parts = [];
                                    rejection = "'input_audio' must be an object.";
                                    return false;
                                }

                                if (!JsonShape.TryReadOptionalString(sound, "format", out format))
                                {
                                    parts = [];
                                    rejection = "'input_audio.format' must be a string.";
                                    return false;
                                }

                                if (!JsonShape.TryReadOptionalString(sound, "data", out data))
                                {
                                    parts = [];
                                    rejection = "'input_audio.data' must be a string.";
                                    return false;
                                }
                            }

                            if (!MediaContent.TryReadInputAudio(format, data, out var heard, out rejection))
                            {
                                parts = [];
                                return false;
                            }

                            read.Add(heard);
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
                rejection = "a message's 'content' must be a string, an array of content parts, or null.";
                return false;
        }
    }
}
