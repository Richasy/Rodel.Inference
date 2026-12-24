// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Shared OpenAI tool-choice semantics for Chat Completions and Responses.</summary>
internal static class ToolChoicePolicy
{
    /// <summary>Reads an OpenAI Chat Completions <c>tool_choice</c> value.</summary>
    public static (ToolChoice? Choice, string? Rejection) ReadChat(
        JsonElement? choice,
        IReadOnlyList<ToolDefinition>? tools)
        => Read(choice, tools, nestedFunction: true);

    /// <summary>Reads an OpenAI Responses <c>tool_choice</c> value.</summary>
    public static (ToolChoice? Choice, string? Rejection) ReadResponses(
        JsonElement? choice,
        IReadOnlyList<ToolDefinition>? tools)
        => Read(choice, tools, nestedFunction: false);

    private static (ToolChoice? Choice, string? Rejection) Read(
        JsonElement? choice,
        IReadOnlyList<ToolDefinition>? tools,
        bool nestedFunction)
    {
        if (choice is null or { ValueKind: JsonValueKind.Undefined or JsonValueKind.Null })
        {
            return (null, null);
        }

        if (choice.Value.ValueKind == JsonValueKind.String)
        {
            return choice.Value.GetString() switch
            {
                "auto" => (new ToolChoice.Auto(), null),
                "none" => (new ToolChoice.None(), null),
                "required" when tools is { Count: > 0 } => (new ToolChoice.Required(), null),
                "required" => (null, "'tool_choice' of 'required' requires at least one entry in 'tools'."),
                var other => (null, $"'tool_choice' does not support '{other}': expected 'auto', 'none', 'required', or a function object."),
            };
        }

        if (choice.Value.ValueKind != JsonValueKind.Object)
        {
            return (null, "'tool_choice' must be 'auto', 'none', 'required', or a function object.");
        }

        var obj = choice.Value;
        var type = obj.TryGetProperty("type", out var typeProperty) && typeProperty.ValueKind == JsonValueKind.String
            ? typeProperty.GetString()
            : null;
        if (!string.Equals(type, "function", StringComparison.Ordinal))
        {
            return (null, $"'tool_choice' of type '{type ?? "(missing)"}' is not supported; only 'function' is.");
        }

        string? name;
        if (nestedFunction)
        {
            name = obj.TryGetProperty("function", out var fn)
                && fn.ValueKind == JsonValueKind.Object
                && fn.TryGetProperty("name", out var fnName)
                && fnName.ValueKind == JsonValueKind.String
                ? fnName.GetString()
                : null;
        }
        else
        {
            name = obj.TryGetProperty("name", out var flatName)
                && flatName.ValueKind == JsonValueKind.String
                ? flatName.GetString()
                : null;
        }

        if (string.IsNullOrWhiteSpace(name))
        {
            return (null, "'tool_choice' of type 'function' requires a non-empty tool name.");
        }

        var matches = tools?.Count(tool => string.Equals(tool.Name, name, StringComparison.Ordinal)) ?? 0;
        if (matches == 0)
        {
            return (null, $"'tool_choice' names '{name}', which is not present in 'tools'.");
        }

        if (matches > 1)
        {
            return (null, $"'tool_choice' names '{name}', which matches multiple entries in 'tools'.");
        }

        return (new ToolChoice.Named(name), null);
    }
}
