// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Text;

namespace Rodel.Inference.Core;

internal readonly record struct ProfileSetting(string Value, int Line);

/// <summary>
/// Parses YAML-like profile front matter and quoted list/scalar tokens with line diagnostics.
/// </summary>
internal static class ProfileFrontMatterParser
{
    private const string FrontMatterFence = "---";

    private static readonly string[] KnownKeys =
    [
        "model", "description", "ctx", "gpuLayers", "kvCache", "parallel", "keepAlive", "projector",
        "temperature", "topP", "topK", "maxTokens", "repeatPenalty", "seed", "stop",
        "reasoningEffort", "reasoningBudget",
        "speculation", "speculationMaxTokens",
        "draftModel", "draftGpuLayers", "draftMinProbability", "moeCacheMiB", "moeCpuLayers", "moeCpuShare",
    ];

    internal static List<string> SplitLines(string text)
    {
        var lines = new List<string>();
        var start = 0;

        for (var index = 0; index < text.Length; index++)
        {
            if (text[index] is not ('\n' or '\r'))
            {
                continue;
            }

            lines.Add(text[start..index]);
            if (text[index] == '\r' && index + 1 < text.Length && text[index + 1] == '\n')
            {
                index++;
            }

            start = index + 1;
        }

        lines.Add(text[start..]);
        return lines;
    }

    internal static bool TryParse(
        List<string> lines,
        out Dictionary<string, ProfileSetting> settings,
        out int bodyStartIndex,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        settings = new Dictionary<string, ProfileSetting>(StringComparer.Ordinal);
        bodyStartIndex = 0;
        error = null;

        var start = 0;
        while (start < lines.Count && lines[start].Length == 0)
        {
            start++;
        }

        if (start >= lines.Count || lines[start].Trim() != FrontMatterFence)
        {
            error = new ProfileParseError(
                start + 1,
                "A profile starts with a front matter block delimited by '---', and its first key "
                    + "must be 'model'.");
            return false;
        }

        var index = start + 1;
        var closed = false;
        for (; index < lines.Count; index++)
        {
            var line = lines[index];
            if (line.Trim() == FrontMatterFence)
            {
                closed = true;
                index++;
                break;
            }

            var trimmed = line.Trim();
            if (trimmed.Length == 0 || trimmed[0] == '#')
            {
                continue;
            }

            var separator = trimmed.IndexOf(':', StringComparison.Ordinal);
            if (separator <= 0)
            {
                // A line with no colon at all inside front matter is almost never a mistyped
                // setting — a typo still carries its colon. It is the body, which means the '---'
                // that ends the block is missing.
                error = new ProfileParseError(
                    index + 1,
                    $"The front matter block is not closed by a '---' line, so '{trimmed}' was "
                        + "read as a setting.");
                return false;
            }

            var lineNumber = index + 1;
            var key = trimmed[..separator].Trim();
            var rawValue = trimmed[(separator + 1)..].Trim();

            var known = Array.Find(KnownKeys, candidate =>
                string.Equals(candidate, key, StringComparison.OrdinalIgnoreCase));
            if (known is null)
            {
                error = new ProfileParseError(
                    lineNumber,
                    $"'{key}' is not a profile setting. Valid settings are: {string.Join(", ", KnownKeys)}.");
                return false;
            }

            string parsedValue;
            if (string.Equals(known, "stop", StringComparison.Ordinal))
            {
                // Keep list syntax intact for the dedicated stop-list grammar parser.
                parsedValue = rawValue;
            }
            else if (!TryParseScalar(rawValue, known, lineNumber, out parsedValue, out error))
            {
                return false;
            }

            if (!settings.TryAdd(known, new ProfileSetting(parsedValue, lineNumber)))
            {
                error = new ProfileParseError(lineNumber, $"'{known}' is set more than once.");
                return false;
            }
        }

        if (!closed)
        {
            error = new ProfileParseError(0, "The front matter block is not closed by a '---' line.");
            return false;
        }

        bodyStartIndex = index;
        return true;
    }

    internal static bool TryParseScalar(
        string raw,
        string key,
        int line,
        out string value,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        error = null;
        if (raw.Length == 0)
        {
            value = string.Empty;
            return true;
        }

        if (raw[0] is not ('"' or '\''))
        {
            value = raw;
            return true;
        }

        var quote = raw[0];
        var builder = new StringBuilder(raw.Length);
        var position = 1;
        var closed = false;

        while (position < raw.Length)
        {
            var c = raw[position++];
            if (quote == '"' && c == '\\' && position < raw.Length)
            {
                builder.Append(DecodeEscape(raw[position++]));
                continue;
            }

            if (c == quote)
            {
                closed = true;
                break;
            }

            builder.Append(c);
        }

        if (!closed)
        {
            value = string.Empty;
            error = new ProfileParseError(line, $"Unmatched {quote} quote in '{key}'.");
            return false;
        }

        if (position < raw.Length)
        {
            value = string.Empty;
            error = new ProfileParseError(line, $"Unexpected trailing characters after closing quote in '{key}'.");
            return false;
        }

        value = builder.ToString();
        return true;
    }

    internal static bool TryParseQuotedList(
        string raw,
        string key,
        int line,
        out List<string> items,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        items = [];
        error = null;

        var trimmed = raw.Trim();
        if (trimmed.Length < 2 || trimmed[0] != '[' || trimmed[^1] != ']')
        {
            error = new ProfileParseError(
                line,
                $"'{key}' is a list of sequences, as in: {key}: [\"</review>\", \"END\"]");
            return false;
        }

        var span = trimmed.AsSpan(1, trimmed.Length - 2);
        var position = 0;

        SkipHorizontalWhitespace(span, ref position);
        if (position >= span.Length)
        {
            error = new ProfileParseError(
                line,
                $"'{key}' is a list of sequences, as in: {key}: [\"</review>\", \"END\"]");
            return false;
        }

        var builder = new StringBuilder();
        while (position < span.Length)
        {
            SkipHorizontalWhitespace(span, ref position);
            if (position >= span.Length)
            {
                error = new ProfileParseError(line, $"Trailing comma with empty entry in '{key}'.");
                return false;
            }

            builder.Clear();
            var startChar = span[position];
            if (startChar is '"' or '\'')
            {
                position++;
                var closed = false;
                while (position < span.Length)
                {
                    var c = span[position++];
                    if (startChar == '"' && c == '\\' && position < span.Length)
                    {
                        builder.Append(DecodeEscape(span[position++]));
                        continue;
                    }

                    if (c == startChar)
                    {
                        closed = true;
                        break;
                    }

                    builder.Append(c);
                }

                if (!closed)
                {
                    error = new ProfileParseError(line, $"Unmatched {startChar} quote in '{key}' list.");
                    return false;
                }

                // Preserve whitespace inside quotes verbatim; reject only completely empty "".
                if (builder.Length == 0)
                {
                    error = new ProfileParseError(line, $"Stop sequences in '{key}' must not be empty.");
                    return false;
                }

                items.Add(builder.ToString());
                SkipHorizontalWhitespace(span, ref position);

                if (position < span.Length)
                {
                    if (span[position] != ',')
                    {
                        error = new ProfileParseError(
                            line,
                            $"Unexpected character '{span[position]}' after quoted entry in '{key}' list.");
                        return false;
                    }

                    position++;
                    SkipHorizontalWhitespace(span, ref position);
                    if (position >= span.Length)
                    {
                        error = new ProfileParseError(line, $"Trailing comma with empty entry in '{key}'.");
                        return false;
                    }
                }
            }
            else
            {
                var tokenStart = position;
                while (position < span.Length && span[position] != ',')
                {
                    if (span[position] is '"' or '\'')
                    {
                        error = new ProfileParseError(line, $"Unmatched {span[position]} quote in '{key}' list.");
                        return false;
                    }

                    position++;
                }

                var unquoted = span[tokenStart..position].Trim();
                if (unquoted.IsEmpty)
                {
                    error = new ProfileParseError(line, $"Empty entry in '{key}' list.");
                    return false;
                }

                items.Add(unquoted.ToString());

                if (position < span.Length && span[position] == ',')
                {
                    position++;
                    SkipHorizontalWhitespace(span, ref position);
                    if (position >= span.Length)
                    {
                        error = new ProfileParseError(line, $"Trailing comma with empty entry in '{key}'.");
                        return false;
                    }
                }
            }
        }

        if (items.Count == 0)
        {
            error = new ProfileParseError(
                line,
                $"'{key}' is a list of sequences, as in: {key}: [\"</review>\", \"END\"]");
            return false;
        }

        return true;
    }

    private static void SkipHorizontalWhitespace(ReadOnlySpan<char> span, ref int position)
    {
        while (position < span.Length && span[position] is ' ' or '\t')
        {
            position++;
        }
    }

    private static string DecodeEscape(char escaped) => escaped switch
    {
        '"' => "\"",
        '\\' => "\\",
        'n' => "\n",
        'r' => "\r",
        't' => "\t",
        _ => "\\" + escaped,
    };
}
