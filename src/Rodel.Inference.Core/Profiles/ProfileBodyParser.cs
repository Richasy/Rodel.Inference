// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference.Core;

/// <summary>
/// Parses the Markdown body of a profile into a system prompt and alternating user/assistant
/// prefix messages while keeping fenced code blocks opaque.
/// </summary>
internal static class ProfileBodyParser
{
    internal static bool TryParse(
        List<string> lines,
        int start,
        out string? system,
        out IReadOnlyList<ChatMessage> messages,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        system = null;
        messages = [];
        error = null;

        var collected = new List<ChatMessage>();
        var segment = new List<string>();
        ChatRole? role = null;

        var fence = '\0';
        var fenceLength = 0;

        for (var index = start; index < lines.Count; index++)
        {
            var line = lines[index];

            if (fenceLength > 0)
            {
                if (IsClosingFence(line, fence, fenceLength))
                {
                    fenceLength = 0;
                }

                segment.Add(line);
                continue;
            }

            if (IsOpeningFence(line, out fence, out var opened))
            {
                fenceLength = opened;
                segment.Add(line);
                continue;
            }

            if (!TryReadHeading(line, out var level, out var heading))
            {
                segment.Add(Unescape(line));
                continue;
            }

            string? refusal = null;
            if (level != 2 || !TryReadRole(heading, out var next, out refusal))
            {
                if (refusal is not null)
                {
                    error = new ProfileParseError(index + 1, refusal);
                    return false;
                }

                segment.Add(Unescape(line));
                continue;
            }

            if (role is { } current)
            {
                collected.Add(ChatMessage.FromText(current, Join(segment)));
            }
            else
            {
                system = Join(segment) is { Length: > 0 } prompt ? prompt : null;
            }

            if (role == next)
            {
                error = new ProfileParseError(
                    index + 1,
                    $"Two '{heading}' messages in a row. A prefix alternates between them, so one "
                        + "of the pair is missing.");
                return false;
            }

            role = next;
            segment.Clear();
        }

        if (fenceLength > 0)
        {
            error = new ProfileParseError(0, "A fenced code block is not closed.");
            return false;
        }

        if (role is { } last)
        {
            collected.Add(ChatMessage.FromText(last, Join(segment)));
        }
        else
        {
            system = Join(segment) is { Length: > 0 } only ? only : null;
        }

        if (collected.Exists(message => message.Content is [ContentPart.Text { Value.Length: 0 }]))
        {
            error = new ProfileParseError(0, "A message in the prefix is empty.");
            return false;
        }

        messages = collected;
        return true;
    }

    private static bool TryReadRole(string heading, out ChatRole role, out string? refusal)
    {
        refusal = null;

        if (string.Equals(heading, "user", StringComparison.OrdinalIgnoreCase))
        {
            role = ChatRole.User;
            return true;
        }

        if (string.Equals(heading, "assistant", StringComparison.OrdinalIgnoreCase))
        {
            role = ChatRole.Assistant;
            return true;
        }

        role = default;

        if (string.Equals(heading, "system", StringComparison.OrdinalIgnoreCase))
        {
            refusal = "The system prompt is the body above the first message, so there is no "
                + "'## system' heading. Change the level or the wording if this is prose.";
        }
        else if (string.Equals(heading, "tool", StringComparison.OrdinalIgnoreCase))
        {
            refusal = "A message prefix cannot carry a tool result, because nothing in it "
                + "requested one. Change the level or the wording if this is prose.";
        }

        return false;
    }

    private static bool TryReadHeading(string line, out int level, out string text)
    {
        level = 0;
        text = string.Empty;

        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        var hashes = 0;
        while (index < line.Length && line[index] == '#')
        {
            hashes++;
            index++;
        }

        if (hashes is 0 or > 6)
        {
            return false;
        }

        if (index < line.Length && line[index] is not (' ' or '\t'))
        {
            return false;
        }

        level = hashes;
        text = line[index..].Trim().TrimEnd('#').Trim();
        return true;
    }

    private static bool IsOpeningFence(string line, out char fence, out int length)
    {
        fence = '\0';
        length = 0;

        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        if (index >= line.Length || line[index] is not ('`' or '~'))
        {
            return false;
        }

        fence = line[index];
        while (index < line.Length && line[index] == fence)
        {
            length++;
            index++;
        }

        if (length < 3)
        {
            length = 0;
            return false;
        }

        return fence != '`' || !line[index..].Contains('`', StringComparison.Ordinal);
    }

    private static bool IsClosingFence(string line, char fence, int opened)
    {
        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        var length = 0;
        while (index < line.Length && line[index] == fence)
        {
            length++;
            index++;
        }

        return length >= opened && line[index..].Trim().Length == 0;
    }

    private static string Unescape(string line)
    {
        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        return index + 1 < line.Length && line[index] == '\\' && line[index + 1] == '#'
            ? string.Concat(line.AsSpan(0, index), line.AsSpan(index + 1))
            : line;
    }

    private static string Join(List<string> segment) =>
        string.Join('\n', segment).Trim();
}
