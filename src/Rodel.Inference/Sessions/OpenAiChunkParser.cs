// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;

namespace Rodel.Inference;

/// <summary>
/// Zero-DTO <see cref="Utf8JsonReader"/> parser for OpenAI Chat Completions SSE chunks and error
/// envelopes, avoiding per-frame DTO allocations and deferring <c>id</c>/<c>model</c> string
/// materialization to frames that announce a role.
/// </summary>
internal static class OpenAiChunkParser
{
    private static readonly long MinUnixTimeSeconds = DateTimeOffset.MinValue.ToUnixTimeSeconds();
    private static readonly long MaxUnixTimeSeconds = DateTimeOffset.MaxValue.ToUnixTimeSeconds();

    internal readonly record struct ToolCallDelta(int Index, string? Id, string? Name, string? Arguments);

    internal readonly record struct ChoiceDelta(
        bool HasRole,
        string? Content,
        string? Reasoning,
        List<ToolCallDelta>? ToolCalls,
        bool HasFinishReason,
        InferenceFinishReason FinishReason);

    internal sealed class ChunkScratch
    {
        public InferenceError? Error { get; set; }

        public string? Id { get; set; }

        public string? Model { get; set; }

        public long Created { get; set; }

        public bool HasUsage { get; set; }

        public int PromptTokens { get; set; }

        public int CompletionTokens { get; set; }

        public int CachedTokens { get; set; }

        public int? PromptTokensProcessed { get; set; }

        public double? PromptMilliseconds { get; set; }

        public double? CompletionMilliseconds { get; set; }

        public int? DraftTokens { get; set; }

        public int? AcceptedDraftTokens { get; set; }

        public bool FirstHasRole { get; set; }

        public string? FirstContent { get; set; }

        public string? FirstReasoning { get; set; }

        public bool FirstHasFinishReason { get; set; }

        public InferenceFinishReason FirstFinishReason { get; set; }

        public List<ToolCallDelta>? FirstToolCalls { get; set; }

        public List<ChoiceDelta>? ExtraChoices { get; set; }

        public void Reset()
        {
            Error = null;
            Id = null;
            Model = null;
            Created = 0;
            HasUsage = false;
            PromptTokens = 0;
            CompletionTokens = 0;
            CachedTokens = 0;
            PromptTokensProcessed = null;
            PromptMilliseconds = null;
            CompletionMilliseconds = null;
            DraftTokens = null;
            AcceptedDraftTokens = null;
            FirstHasRole = false;
            FirstContent = null;
            FirstReasoning = null;
            FirstHasFinishReason = false;
            FirstFinishReason = InferenceFinishReason.Stop;
            FirstToolCalls?.Clear();
            ExtraChoices?.Clear();
        }
    }

    public static void ParseChunk(ReadOnlySpan<byte> payload, ChunkScratch scratch)
    {
        scratch.Reset();

        var idStart = -1;
        var idLength = 0;
        var modelStart = -1;
        var modelLength = 0;
        var needsStartMetadata = false;

        try
        {
            var reader = new Utf8JsonReader(payload);
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                scratch.Error = Malformed(payload);
                return;
            }

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    scratch.Error = Malformed(payload);
                    return;
                }

                ValidateEscapedToken(ref reader);

                if (reader.ValueTextEquals("error"u8))
                {
                    ReadValue(ref reader);
                    if (TryReadError(ref reader, out var error))
                    {
                        scratch.Error = error;
                        return;
                    }
                }
                else if (reader.ValueTextEquals("id"u8))
                {
                    ReadValue(ref reader);
                    ReadDeferredStringCoordinates(ref reader, ref idStart, ref idLength);
                }
                else if (reader.ValueTextEquals("model"u8))
                {
                    ReadValue(ref reader);
                    ReadDeferredStringCoordinates(ref reader, ref modelStart, ref modelLength);
                }
                else if (reader.ValueTextEquals("created"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt64(out var created))
                    {
                        if (created < MinUnixTimeSeconds || created > MaxUnixTimeSeconds)
                        {
                            throw new JsonException($"Timestamp 'created' value {created} is outside Unix time range.");
                        }

                        scratch.Created = created;
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected created integer or null, got {reader.TokenType}.");
                    }
                }
                else if (reader.ValueTextEquals("usage"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadUsage(ref reader, scratch);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected usage object or null, got {reader.TokenType}.");
                    }
                }
                else if (reader.ValueTextEquals("timings"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadTimings(ref reader, scratch);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected timings object or null, got {reader.TokenType}.");
                    }
                }
                else if (reader.ValueTextEquals("choices"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.StartArray)
                    {
                        ReadChoices(ref reader, scratch, ref needsStartMetadata);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected choices array or null, got {reader.TokenType}.");
                    }
                }
                else
                {
                    SkipValue(ref reader);
                }
            }

            if (reader.TokenType != JsonTokenType.EndObject || reader.Read())
            {
                scratch.Error = Malformed(payload);
                return;
            }

            if (needsStartMetadata)
            {
                if (idStart >= 0)
                {
                    scratch.Id = DecodeJsonStringToken(payload.Slice(idStart, idLength));
                }

                if (modelStart >= 0)
                {
                    scratch.Model = DecodeJsonStringToken(payload.Slice(modelStart, modelLength));
                }
            }
        }
        catch (Exception failure) when (failure is JsonException
            or InvalidOperationException
            or FormatException
            or ArgumentOutOfRangeException)
        {
            scratch.Error = Malformed(payload);
        }
    }

    public static ReadOnlySpan<byte> TrimAscii(ReadOnlySpan<byte> span)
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

    private static void ReadValue(ref Utf8JsonReader reader)
    {
        if (!reader.Read())
        {
            throw new JsonException("Unexpected end of JSON.");
        }
    }

    private static void ValidateEscapedToken(ref Utf8JsonReader reader)
    {
        if (reader.ValueIsEscaped)
        {
            _ = reader.GetString();
        }
    }

    private static void SkipValue(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        SkipCurrentValue(ref reader);
    }

    private static void SkipCurrentValue(ref Utf8JsonReader reader)
    {
        if (reader.TokenType is not (JsonTokenType.StartObject or JsonTokenType.StartArray))
        {
            if (reader.TokenType == JsonTokenType.String)
            {
                ValidateEscapedToken(ref reader);
            }

            return;
        }

        var depth = 1;
        while (depth > 0)
        {
            if (!reader.Read())
            {
                throw new JsonException("Unexpected end of JSON while skipping value.");
            }

            switch (reader.TokenType)
            {
                case JsonTokenType.StartObject:
                case JsonTokenType.StartArray:
                    depth++;
                    break;
                case JsonTokenType.EndObject:
                case JsonTokenType.EndArray:
                    depth--;
                    break;
                case JsonTokenType.String:
                case JsonTokenType.PropertyName:
                    ValidateEscapedToken(ref reader);
                    break;
            }
        }
    }

    private static void ReadDeferredStringCoordinates(ref Utf8JsonReader reader, ref int start, ref int length)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            // Eagerly validate escaped strings (e.g. lone UTF-16 surrogates) without allocating on normal tokens.
            ValidateEscapedToken(ref reader);

            start = (int)reader.TokenStartIndex;
            length = (int)(reader.BytesConsumed - reader.TokenStartIndex);
        }
        else if (reader.TokenType == JsonTokenType.Null)
        {
            start = -1;
            length = 0;
        }
        else
        {
            throw new JsonException($"Expected string or null, got {reader.TokenType}.");
        }
    }

    private static string? DecodeJsonStringToken(ReadOnlySpan<byte> tokenSlice)
    {
        var reader = new Utf8JsonReader(tokenSlice);
        return reader.Read() && reader.TokenType == JsonTokenType.String ? reader.GetString() : null;
    }

    private static bool TryReadError(ref Utf8JsonReader reader, out InferenceError error)
    {
        error = null!;

        if (reader.TokenType == JsonTokenType.Null)
        {
            return false;
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            error = DaemonErrorMapper.FromStreamError(null, reader.GetString());
            return true;
        }

        if (reader.TokenType != JsonTokenType.StartObject)
        {
            throw new JsonException($"Expected error object, string, or null, got {reader.TokenType}.");
        }

        string? message = null;
        string? type = null;

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in error object.");
            }

            ValidateEscapedToken(ref reader);

            if (reader.ValueTextEquals("message"u8))
            {
                message = ReadTolerantStringOrNull(ref reader);
            }
            else if (reader.ValueTextEquals("type"u8))
            {
                type = ReadTolerantStringOrNull(ref reader);
            }
            else
            {
                SkipValue(ref reader);
            }
        }

        error = DaemonErrorMapper.FromStreamError(type, message);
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

            ValidateEscapedToken(ref reader);

            if (reader.ValueTextEquals("prompt_tokens"u8))
            {
                scratch.PromptTokens = ReadInt32OrDefault(ref reader, scratch.PromptTokens);
            }
            else if (reader.ValueTextEquals("completion_tokens"u8))
            {
                scratch.CompletionTokens = ReadInt32OrDefault(ref reader, scratch.CompletionTokens);
            }
            else if (reader.ValueTextEquals("prompt_tokens_details"u8))
            {
                ReadValue(ref reader);
                if (reader.TokenType == JsonTokenType.StartObject)
                {
                    ReadPromptTokensDetails(ref reader, scratch);
                }
                else if (reader.TokenType != JsonTokenType.Null)
                {
                    throw new JsonException($"Expected prompt_tokens_details object or null, got {reader.TokenType}.");
                }
            }
            else
            {
                SkipValue(ref reader);
            }
        }
    }

    private static void ReadPromptTokensDetails(ref Utf8JsonReader reader, ChunkScratch scratch)
    {
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in prompt_tokens_details object.");
            }

            ValidateEscapedToken(ref reader);

            if (reader.ValueTextEquals("cached_tokens"u8))
            {
                scratch.CachedTokens = ReadInt32OrDefault(ref reader, scratch.CachedTokens);
            }
            else
            {
                SkipValue(ref reader);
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

            ValidateEscapedToken(ref reader);

            if (reader.ValueTextEquals("prompt_n"u8))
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
                SkipValue(ref reader);
            }
        }
    }

    private static void ReadChoices(ref Utf8JsonReader reader, ChunkScratch scratch, ref bool needsStartMetadata)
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

            var hasRole = false;
            string? content = null;
            string? reasoning = null;
            List<ToolCallDelta>? extraToolCalls = null;
            var hasFinishReason = false;
            var finishReason = InferenceFinishReason.Stop;

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    throw new JsonException("Expected property name in choice object.");
                }

                ValidateEscapedToken(ref reader);

                if (reader.ValueTextEquals("delta"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadDelta(
                            ref reader,
                            choiceIndex == 0 ? scratch : null,
                            ref hasRole,
                            ref content,
                            ref reasoning,
                            ref extraToolCalls);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected delta object or null, got {reader.TokenType}.");
                    }
                }
                else if (reader.ValueTextEquals("finish_reason"u8))
                {
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.String)
                    {
                        if (reader.ValueIsEscaped)
                        {
                            var reason = reader.GetString();
                            if (!string.IsNullOrEmpty(reason))
                            {
                                hasFinishReason = true;
                                finishReason = ParseFinishReason(reason);
                            }
                        }
                        else if (reader.ValueSpan.Length > 0)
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
                    SkipValue(ref reader);
                }
            }

            needsStartMetadata |= hasRole;

            if (choiceIndex == 0)
            {
                scratch.FirstHasRole = hasRole;
                scratch.FirstContent = content;
                scratch.FirstReasoning = reasoning;
                scratch.FirstHasFinishReason = hasFinishReason;
                scratch.FirstFinishReason = finishReason;
            }
            else
            {
                scratch.ExtraChoices ??= [];
                scratch.ExtraChoices.Add(new ChoiceDelta(
                    hasRole,
                    content,
                    reasoning,
                    extraToolCalls,
                    hasFinishReason,
                    finishReason));
            }

            choiceIndex++;
        }
    }

    private static void ReadDelta(
        ref Utf8JsonReader reader,
        ChunkScratch? firstChoiceScratch,
        ref bool hasRole,
        ref string? content,
        ref string? reasoning,
        ref List<ToolCallDelta>? extraToolCalls)
    {
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new JsonException("Expected property name in delta object.");
            }

            ValidateEscapedToken(ref reader);

            if (reader.ValueTextEquals("role"u8))
            {
                ReadValue(ref reader);
                if (reader.TokenType == JsonTokenType.String)
                {
                    if (reader.ValueIsEscaped)
                    {
                        var role = reader.GetString();
                        hasRole |= !string.IsNullOrEmpty(role);
                    }
                    else
                    {
                        hasRole |= reader.ValueSpan.Length > 0;
                    }
                }
                else if (reader.TokenType != JsonTokenType.Null)
                {
                    throw new JsonException($"Expected delta.role string or null, got {reader.TokenType}.");
                }
            }
            else if (reader.ValueTextEquals("content"u8))
            {
                content = ReadNonEmptyStringOrNull(ref reader) ?? content;
            }
            else if (reader.ValueTextEquals("reasoning_content"u8))
            {
                reasoning = ReadNonEmptyStringOrNull(ref reader) ?? reasoning;
            }
            else if (reader.ValueTextEquals("tool_calls"u8))
            {
                ReadValue(ref reader);
                if (reader.TokenType == JsonTokenType.StartArray)
                {
                    var target = firstChoiceScratch is not null
                        ? firstChoiceScratch.FirstToolCalls ??= []
                        : extraToolCalls ??= [];
                    ReadToolCalls(ref reader, target);
                }
                else if (reader.TokenType != JsonTokenType.Null)
                {
                    throw new JsonException($"Expected delta.tool_calls array or null, got {reader.TokenType}.");
                }
            }
            else
            {
                SkipValue(ref reader);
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

                ValidateEscapedToken(ref reader);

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
                    ReadValue(ref reader);
                    if (reader.TokenType == JsonTokenType.StartObject)
                    {
                        ReadFunction(ref reader, out name, out arguments);
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        throw new JsonException($"Expected tool_call.function object or null, got {reader.TokenType}.");
                    }
                }
                else
                {
                    SkipValue(ref reader);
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

            ValidateEscapedToken(ref reader);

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
                SkipValue(ref reader);
            }
        }
    }

    private static string? ReadTolerantStringOrNull(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.GetString();
        }

        SkipCurrentValue(ref reader);
        return null;
    }

    private static int ReadInt32OrDefault(ref Utf8JsonReader reader, int fallback)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.Null)
        {
            return fallback;
        }

        return reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var value)
            ? value
            : throw new JsonException($"Expected integer or null, got {reader.TokenType}.");
    }

    private static int? ReadNullableInt32(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        return reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out var value)
            ? value
            : throw new JsonException($"Expected integer or null, got {reader.TokenType}.");
    }

    private static double? ReadNullableDouble(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        return reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out var value)
            ? value
            : throw new JsonException($"Expected number or null, got {reader.TokenType}.");
    }

    private static string? ReadStringOrNull(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        return reader.TokenType == JsonTokenType.String
            ? reader.GetString()
            : throw new JsonException($"Expected string or null, got {reader.TokenType}.");
    }

    private static string? ReadNonEmptyStringOrNull(ref Utf8JsonReader reader)
    {
        ReadValue(ref reader);
        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        if (reader.TokenType == JsonTokenType.String)
        {
            return reader.ValueSpan.Length == 0 ? null : reader.GetString();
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

    private static InferenceFinishReason ParseFinishReason(string reason) => reason switch
    {
        "length" => InferenceFinishReason.Length,
        "tool_calls" => InferenceFinishReason.ToolCalls,
        _ => InferenceFinishReason.Stop,
    };

    private static InferenceError Malformed(ReadOnlySpan<byte> payload)
    {
        const int MaxDetailChars = 256;
        var text = Encoding.UTF8.GetString(payload);
        var detail = text.Length <= MaxDetailChars ? text : text[..MaxDetailChars] + "...";
        return DaemonErrorMapper.FromMalformedStreamFrame(detail);
    }

    private static bool IsAsciiWhitespace(byte value) =>
        value is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n';
}
