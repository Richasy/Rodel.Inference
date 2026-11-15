// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Shared OpenAI tool-choice semantics for Chat Completions and Responses.</summary>
internal static class ToolChoicePolicy
{
    /// <summary>Reads the choice without silently weakening a requested constraint.</summary>
    /// <param name="choice">The caller's JSON value, when present.</param>
    /// <returns>Whether tools may be offered, or the unsupported choice's error.</returns>
    public static (bool ToolsAllowed, string? Rejection) Read(JsonElement? choice) => choice switch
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
}
