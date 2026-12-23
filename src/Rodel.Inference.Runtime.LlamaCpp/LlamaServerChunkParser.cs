// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Zero-DTO <see cref="Utf8JsonReader"/> parser for <c>llama-server</c> SSE JSON payloads and
/// error envelopes.
/// </summary>
internal static class LlamaServerChunkParser
{
    internal readonly record struct ToolCallDelta(int Index, string? Id, string? Name, string? Arguments);

    internal readonly record struct ChoiceDelta(
        string? Reasoning,
        string? Content,
        List<ToolCallDelta>? ToolCalls,
        bool HasFinishReason,
        InferenceFinishReason FinishReason);

    internal sealed class ChunkScratch
    {
        public bool IsNullLiteral { get; set; }

        public InferenceError? Error { get; set; }

        public string? Id { get; set; }

        public long Created { get; set; }

        public bool HasUsage { get; set; }

        public int PromptTokens { get; set; }

        public int CompletionTokens { get; set; }

        public int CacheTokens { get; set; }

        public int? PromptTokensProcessed { get; set; }

        public double? PromptMilliseconds { get; set; }

        public double? CompletionMilliseconds { get; set; }

        public int? DraftTokens { get; set; }

        public int? AcceptedDraftTokens { get; set; }

        public string? FirstReasoning { get; set; }

        public string? FirstContent { get; set; }

        public bool FirstHasFinishReason { get; set; }

        public InferenceFinishReason FirstFinishReason { get; set; }

        public List<ToolCallDelta>? FirstToolCalls { get; set; }

        public List<ChoiceDelta>? ExtraChoices { get; set; }

        public void Reset()
        {
            IsNullLiteral = false;
            Error = null;
            Id = null;
            Created = 0;
            HasUsage = false;
            PromptTokens = 0;
            CompletionTokens = 0;
            CacheTokens = 0;
            PromptTokensProcessed = null;
            PromptMilliseconds = null;
            CompletionMilliseconds = null;
            DraftTokens = null;
            AcceptedDraftTokens = null;
            FirstReasoning = null;
            FirstContent = null;
            FirstHasFinishReason = false;
            FirstFinishReason = InferenceFinishReason.Stop;
            FirstToolCalls?.Clear();
            ExtraChoices?.Clear();
        }
    }

    internal static void ParseChunk(ReadOnlySpan<byte> payload, bool captureStartMetadata, ChunkScratch scratch)
    {
        try
        {
            var reader = new Utf8JsonReader(payload);
            if (!reader.Read())
            {
                scratch.Error = MalformedChunk(payload);
                return;
            }

            if (reader.TokenType == JsonTokenType.Null)
            {
                scratch.IsNullLiteral = true;
                return;
            }

            if (reader.TokenType != JsonTokenType.StartObject)
            {
                scratch.Error = MalformedChunk(payload);
                return;
            }

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    scratch.Error = MalformedChunk(payload);
                    return;
                }

                if (reader.ValueTextEquals("error"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (TryParseErrorValue(ref reader, out var error))
                    {
                        scratch.Error = error;
                        return;
                    }
                }
                else if (reader.ValueTextEquals("id"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (reader.TokenType == JsonTokenType.String)
                    {
                        if (captureStartMetadata)
                        {
                            scratch.Id = reader.GetString();
                        }
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }
                }
                else if (reader.ValueTextEquals("created"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt64(out var created))
                    {
                        if (captureStartMetadata)
                        {
                            scratch.Created = created;
                        }
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }
                }
                else if (reader.ValueTextEquals("usage"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadUsage(ref reader, scratch);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }
                }
                else if (reader.ValueTextEquals("timings"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadTimings(ref reader, scratch);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }
                }
                else if (reader.ValueTextEquals("choices"u8))
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    if (reader.TokenType == JsonTokenType.StartArray)
                    {
                        ReadChoices(ref reader, scratch);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }
                }
                else
                {
                    if (!reader.Read())
                    {
                        scratch.Error = MalformedChunk(payload);
                        return;
                    }

                    reader.Skip();
                }
            }

            if (reader.Read())
            {
                scratch.Error = MalformedChunk(payload);
            }
        }
        catch (JsonException)
        {
            scratch.Error = MalformedChunk(payload);
        }
    }

    internal static bool TryReadErrorPayload(ReadOnlySpan<byte> payload, out InferenceError error)
    {
        error = null!;
        var trimmed = TrimAscii(payload);
        if (trimmed.Length == 0 || trimmed[0] != (byte)'{')
        {
            return false;
        }

        try
        {
            var reader = new Utf8JsonReader(trimmed);
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                return false;
            }

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    return false;
                }

                var isError = reader.ValueTextEquals("error"u8);
                if (!reader.Read())
                {
                    return false;
                }

                if (isError && TryParseErrorValue(ref reader, out error))
                {
                    return true;
                }

                if (!isError)
                {
                    reader.Skip();
                }
            }

            return false;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    internal static ReadOnlySpan<byte> TrimAsciiStart(ReadOnlySpan<byte> span)
    {
        var start = 0;
        while (start < span.Length && IsAsciiWhitespace(span[start]))
        {
            start++;
        }

        return span[start..];
    }

    internal static ReadOnlySpan<byte> TrimAscii(ReadOnlySpan<byte> span)
    {
        var start = 0;
        while (start < span.Length && IsAsciiWhitespace(span[start]))
        {
            start++;
        }

        var end = span.Length;
        while (end > start && IsAsciiWhitespace(span[end - 1]))
        {
            end--;
        }

        return span[start..end];
    }

    private static bool TryParseErrorValue(ref Utf8JsonReader reader, out InferenceError error)
    {
        error = null!;

        if (reader.TokenType == JsonTokenType.Null)
        {
            return false;
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            error = new InferenceError(
                InferenceErrorKind.Internal,
                reader.GetString() ?? "The worker reported an error.");
            return true;
        }

        if (reader.TokenType != JsonTokenType.StartObject)
        {
            reader.Skip();
            return false;
        }

        var code = 0;
        string? message = null;
        string? type = null;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in error object.");
            }

            if (reader.ValueTextEquals("code"u8))
            {
                code = ReadTolerantInt32OrDefault(ref reader, code);
            }
            else if (reader.ValueTextEquals("message"u8))
            {
                message = ReadTolerantStringOrNull(ref reader);
            }
            else if (reader.ValueTextEquals("type"u8))
            {
                type = ReadTolerantStringOrNull(ref reader);
            }
            else
            {
                reader.Read();
                reader.Skip();
            }
        }

        error = new InferenceError(
            MapErrorKind(code, type),
            message ?? "The worker reported an error.",
            type);
        return true;
    }

    private static void ReadUsage(ref Utf8JsonReader reader, ChunkScratch scratch)
    {
        scratch.HasUsage = true;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in usage object.");
            }

            if (reader.ValueTextEquals("prompt_tokens"u8))
            {
                scratch.PromptTokens = ReadInt32OrDefault(ref reader, scratch.PromptTokens);
            }
            else if (reader.ValueTextEquals("completion_tokens"u8))
            {
                scratch.CompletionTokens = ReadInt32OrDefault(ref reader, scratch.CompletionTokens);
            }
            else
            {
                reader.Read();
                reader.Skip();
            }
        }
    }

    private static void ReadTimings(ref Utf8JsonReader reader, ChunkScratch scratch)
    {
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in timings object.");
            }

            if (reader.ValueTextEquals("cache_n"u8))
            {
                scratch.CacheTokens = ReadInt32OrDefault(ref reader, scratch.CacheTokens);
            }
            else if (reader.ValueTextEquals("prompt_n"u8))
            {
                scratch.PromptTokensProcessed = ReadNullableInt32(ref reader);
            }
            else if (reader.ValueTextEquals("prompt_ms"u8))
            {
                scratch.PromptMilliseconds = ReadNullableDouble(ref reader);
            }
            else if (reader.ValueTextEquals("predicted_ms"u8))
            {
                scratch.CompletionMilliseconds = ReadNullableDouble(ref reader);
            }
            else if (reader.ValueTextEquals("draft_n"u8))
            {
                scratch.DraftTokens = ReadNullableInt32(ref reader);
            }
            else if (reader.ValueTextEquals("draft_n_accepted"u8))
            {
                scratch.AcceptedDraftTokens = ReadNullableInt32(ref reader);
            }
            else
            {
                reader.Read();
                reader.Skip();
            }
        }
    }

    private static void ReadChoices(ref Utf8JsonReader reader, ChunkScratch scratch)
    {
        var choiceIndex = 0;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
        {
            if (reader.TokenType == JsonTokenType.Null)
            {
                continue;
            }

            if (reader.TokenType != JsonTokenType.StartObject)
            {
                throw new JsonException($"Expected choice object or null, got {reader.TokenType}.");
            }

            string? reasoning = null;
            string? content = null;
            List<ToolCallDelta>? toolCalls = null;
            var hasFinishReason = false;
            var finishReason = InferenceFinishReason.Stop;

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    throw new JsonException("Expected property name in choice object.");
                }

                if (reader.ValueTextEquals("delta"u8))
                {
                    if (!reader.Read())
                    {
                        throw new JsonException("Unexpected end of JSON while reading delta.");
                    }

                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadDelta(
                            ref reader,
                            choiceIndex == 0 ? scratch : null,
                            ref reasoning,
                            ref content,
                            ref toolCalls);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected delta object or null, got {reader.TokenType}.");
                    }
                }
                else if (reader.ValueTextEquals("finish_reason"u8))
                {
                    if (!reader.Read())
                    {
                        throw new JsonException("Unexpected end of JSON while reading finish_reason.");
                    }

                    if (reader.TokenType == JsonTokenType.String)
                    {
                        if (!reader.ValueTextEquals(""u8))
                        {
                            hasFinishReason = true;
                            finishReason = ParseFinishReason(ref reader);
                        }
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected finish_reason string or null, got {reader.TokenType}.");
                    }
                }
                else
                {
                    reader.Read();
                    reader.Skip();
                }
            }

            if (choiceIndex == 0)
            {
                scratch.FirstReasoning = reasoning;
                scratch.FirstContent = content;
                scratch.FirstHasFinishReason = hasFinishReason;
                scratch.FirstFinishReason = finishReason;
            }
            else
            {
                scratch.ExtraChoices ??= [];
                scratch.ExtraChoices.Add(new ChoiceDelta(
                    reasoning,
                    content,
                    toolCalls,
                    hasFinishReason,
                    finishReason));
            }

            choiceIndex++;
        }
    }

    private static void ReadDelta(
        ref Utf8JsonReader reader,
        ChunkScratch? firstChoiceScratch,
        ref string? reasoning,
        ref string? content,
        ref List<ToolCallDelta>? extraToolCalls)
    {
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in delta object.");
            }

            if (reader.ValueTextEquals("content"u8))
            {
                content = ReadNonEmptyStringOrNull(ref reader) ?? content;
            }
            else if (reader.ValueTextEquals("reasoning_content"u8))
            {
                reasoning = ReadNonEmptyStringOrNull(ref reader) ?? reasoning;
            }
            else if (reader.ValueTextEquals("tool_calls"u8))
            {
                if (!reader.Read())
                {
                    throw new JsonException("Unexpected end of JSON while reading tool_calls.");
                }

                if (reader.TokenType == JsonTokenType.StartArray)
                {
                    List<ToolCallDelta> target;
                    if (firstChoiceScratch is not null)
                    {
                        firstChoiceScratch.FirstToolCalls ??= [];
                        target = firstChoiceScratch.FirstToolCalls;
                    }
                    else
                    {
                        extraToolCalls ??= [];
                        target = extraToolCalls;
                    }

                    ReadToolCalls(ref reader, target);
                }
                else if (reader.TokenType != JsonTokenType.Null)
                {
                    throw new JsonException($"Expected tool_calls array or null, got {reader.TokenType}.");
                }
            }
            else
            {
                reader.Read();
                reader.Skip();
            }
        }
    }

    private static void ReadToolCalls(ref Utf8JsonReader reader, List<ToolCallDelta> target)
    {
        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
        {
            if (reader.TokenType == JsonTokenType.Null)
            {
                continue;
            }

            if (reader.TokenType != JsonTokenType.StartObject)
            {
                throw new JsonException($"Expected tool_call object or null, got {reader.TokenType}.");
            }

            var index = 0;
            string? id = null;
            string? name = null;
            string? arguments = null;

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    throw new JsonException("Expected property name in tool_call object.");
                }

                if (reader.ValueTextEquals("index"u8))
                {
                    index = ReadInt32OrDefault(ref reader, index);
                }
                else if (reader.ValueTextEquals("id"u8))
                {
                    id = ReadStringOrNull(ref reader);
                }
                else if (reader.ValueTextEquals("function"u8))
                {
                    if (!reader.Read())
                    {
                        throw new JsonException("Unexpected end of JSON while reading function.");
                    }

                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadFunction(ref reader, out name, out arguments);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected function object or null, got {reader.TokenType}.");
                    }
                }
                else
                {
                    reader.Read();
                    reader.Skip();
                }
            }

            target.Add(new ToolCallDelta(index, id, name, arguments));
        }
    }

    private static void ReadFunction(ref Utf8JsonReader reader, out string? name, out string? arguments)
    {
        name = null;
        arguments = null;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in function object.");
            }

            if (reader.ValueTextEquals("name"u8))
            {
                name = ReadStringOrNull(ref reader);
            }
            else if (reader.ValueTextEquals("arguments"u8))
            {
                arguments = ReadStringOrNull(ref reader);
            }
            else
            {
                reader.Read();
                reader.Skip();
            }
        }
    }

    private static int ReadTolerantInt32OrDefault(ref Utf8JsonReader reader, int fallback)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading integer.");
        }

        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var value))
        {
            return value;
        }

        reader.Skip();
        return fallback;
    }

    private static string? ReadTolerantStringOrNull(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading string.");
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.GetString();
        }

        reader.Skip();
        return null;
    }

    private static int ReadInt32OrDefault(ref Utf8JsonReader reader, int fallback)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading integer.");
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return fallback;
        }

        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var value))
        {
            return value;
        }

        throw new JsonException($"Expected integer or null, got {reader.TokenType}.");
    }

    private static int? ReadNullableInt32(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading nullable integer.");
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var value))
        {
            return value;
        }

        throw new JsonException($"Expected integer or null, got {reader.TokenType}.");
    }

    private static double? ReadNullableDouble(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading nullable number.");
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        if (reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out var value))
        {
            return value;
        }

        throw new JsonException($"Expected number or null, got {reader.TokenType}.");
    }

    private static string? ReadStringOrNull(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading string.");
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.GetString();
        }

        throw new JsonException($"Expected string or null, got {reader.TokenType}.");
    }

    private static string? ReadNonEmptyStringOrNull(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON while reading string.");
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.ValueTextEquals(""u8) ? null : reader.GetString();
        }

        throw new JsonException($"Expected string or null, got {reader.TokenType}.");
    }

    private static InferenceFinishReason ParseFinishReason(ref Utf8JsonReader reader)
    {
        if (reader.ValueTextEquals("length"u8))
        {
            return InferenceFinishReason.Length;
        }

        if (reader.ValueTextEquals("tool_calls"u8))
        {
            return InferenceFinishReason.ToolCalls;
        }

        return InferenceFinishReason.Stop;
    }

    private static InferenceError MalformedChunk(ReadOnlySpan<byte> payload) =>
        new(
            InferenceErrorKind.Internal,
            "The worker sent a malformed stream chunk.",
            Encoding.UTF8.GetString(payload));

    private static InferenceErrorKind MapErrorKind(int code, string? type) => (code, type) switch
    {
        (401 or 403, _) => InferenceErrorKind.Unauthorized,
        (503, _) => InferenceErrorKind.ModelLoadFailed,
        ( >= 400 and < 500, _) => InferenceErrorKind.InvalidRequest,
        _ => InferenceErrorKind.Internal,
    };

    private static bool IsAsciiWhitespace(byte value) =>
        value is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n';
}
