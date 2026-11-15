// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference;

/// <summary>
/// Reads a <c>Microsoft.Extensions.AI</c> request into the canonical one.
/// </summary>
/// <remarks>
/// <para>
/// Both halves of a tool exchange are carried. After a model asks for a tool, the middleware that
/// ran it replays the assistant turn that requested the call <em>and</em> the result; a translation
/// that keeps only the result stops every tool conversation after the first call.
/// </para>
/// <para>
/// Media travels. An image or an audio clip attached to a message becomes the canonical content
/// part for it, and <c>ClientSession</c> writes it onto the wire as the <c>image_url</c> or
/// <c>input_audio</c> part the daemon reads — the client half of the rule the daemon applies to its
/// worker. A message carrying only text is still translated to a plain string, so the bytes of a
/// text-only conversation are unchanged. Anything the daemon cannot accept is refused rather than
/// quietly dropped, because a model answering confidently about a picture it never received is a
/// wrong answer rather than a missing feature.
/// </para>
/// </remarks>
internal static class ChatRequestTranslator
{
    /// <summary>Translates a conversation and its options.</summary>
    /// <param name="messages">The conversation as the caller holds it.</param>
    /// <param name="options">Per-request settings, if any.</param>
    /// <returns>The canonical request.</returns>
    public static InferenceRequest ToRequest(IEnumerable<MeaiChatMessage> messages, ChatOptions? options)
    {
        ArgumentNullException.ThrowIfNull(messages);

        var translated = new List<ChatMessage>();
        foreach (var message in messages)
        {
            Append(translated, message);
        }

        return new InferenceRequest(
            translated,
            ToSampling(options),
            ToTools(options),
            ToConstraint(options));
    }

    private static void Append(List<ChatMessage> target, MeaiChatMessage message)
    {
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        List<ContentPart>? parts = null;
        List<ToolCall>? calls = null;
        List<FunctionResultContent>? results = null;

        // Text is coalesced while nothing else has appeared, because that is what every text-only
        // conversation produced before media existed. The first attachment switches to an ordered
        // list, because where an image sits relative to the words around it is part of the question.
        void Flush()
        {
            if (text.Length > 0)
            {
                (parts ??= []).Add(new ContentPart.Text(text.ToString()));
                text.Clear();
            }
        }

        foreach (var content in message.Contents)
        {
            switch (content)
            {
                case TextReasoningContent thought:
                    reasoning.Append(thought.Text);
                    break;

                case TextContent piece:
                    text.Append(piece.Text);
                    break;

                // The library's carrier for bytes with a media type. Without this the adapter can
                // only ever build text, so an application that attached an image through
                // Microsoft.Extensions.AI would have it dropped before it reached the engine.
                case DataContent data when data.HasTopLevelMediaType("image"):
                    Flush();
                    (parts ??= []).Add(new ContentPart.Image(data.Data, data.MediaType));
                    break;

                case DataContent data when data.HasTopLevelMediaType("audio"):
                    Flush();
                    (parts ??= []).Add(new ContentPart.Audio(data.Data, data.MediaType));
                    break;

                case FunctionCallContent call:
                    (calls ??= []).Add(new ToolCall(call.CallId, call.Name, Serialize(call.Arguments)));
                    break;

                case FunctionResultContent result:
                    (results ??= []).Add(result);
                    break;
            }
        }

        // A tool result is its own message with the identifier of the call it answers, which is the
        // shape the model was trained on and the one the daemon expects.
        if (results is not null)
        {
            foreach (var result in results)
            {
                target.Add(new ChatMessage(
                    ChatRole.Tool,
                    [new ContentPart.Text(Describe(result.Result))],
                    result.CallId));
            }
        }

        if (text.Length == 0 && reasoning.Length == 0 && parts is null && calls is null)
        {
            return;
        }

        if (parts is null)
        {
            target.Add(new ChatMessage(
                ToRole(message.Role),
                [new ContentPart.Text(text.ToString())],
                ToolCalls: calls)
            { ReasoningContent = reasoning.Length > 0 ? reasoning.ToString() : null });
            return;
        }

        Flush();

        target.Add(new ChatMessage(ToRole(message.Role), parts, ToolCalls: calls)
        {
            ReasoningContent = reasoning.Length > 0 ? reasoning.ToString() : null,
        });
    }

    private static ChatRole ToRole(MeaiChatRole role)
    {
        if (role == MeaiChatRole.System)
        {
            return ChatRole.System;
        }

        if (role == MeaiChatRole.Assistant)
        {
            return ChatRole.Assistant;
        }

        return role == MeaiChatRole.Tool ? ChatRole.Tool : ChatRole.User;
    }

    private static SamplingOptions? ToSampling(ChatOptions? options)
    {
        if (options is null)
        {
            return null;
        }

        return new SamplingOptions
        {
            Temperature = options.Temperature,
            TopP = options.TopP,
            TopK = options.TopK,
            MaxTokens = options.MaxOutputTokens,
            Seed = options.Seed is { } seed ? unchecked((ulong)seed) : null,
            StopSequences = options.StopSequences is { Count: > 0 } stops ? [.. stops] : [],
            FrequencyPenalty = options.FrequencyPenalty,
        };
    }

    private static List<ToolDefinition>? ToTools(ChatOptions? options)
    {
        if (options?.ToolMode is not (null or AutoChatToolMode or NoneChatToolMode))
        {
            throw new NotSupportedException(
                "ToolMode supports only Auto and None. Requiring any or a specific tool cannot "
                + "be enforced by this client; use Auto or None instead.");
        }

        // Keep prior tool exchanges in the conversation, but offer no new calls this turn.
        if (options?.ToolMode is NoneChatToolMode)
        {
            return null;
        }

        if (options?.Tools is not { Count: > 0 } tools)
        {
            return null;
        }

        List<ToolDefinition>? translated = null;
        foreach (var tool in tools)
        {
            // Declarations only. A tool this package cannot describe to a model is not one it can
            // silently pretend to offer.
            if (tool is not AIFunctionDeclaration function)
            {
                continue;
            }

            (translated ??= []).Add(new ToolDefinition(
                function.Name,
                function.Description,
                function.JsonSchema.GetRawText()));
        }

        return translated;
    }

    private static OutputConstraint? ToConstraint(ChatOptions? options) => options?.ResponseFormat switch
    {
        ChatResponseFormatJson { Schema: { } schema } => new OutputConstraint.JsonSchema(schema.GetRawText()),
        ChatResponseFormatJson => new OutputConstraint.Json(),
        _ => null,
    };

    private static string Serialize(IDictionary<string, object?>? arguments)
        => arguments is null
            ? "{}"
            : JsonSerializer.Serialize(
                arguments,
                (JsonTypeInfo<IDictionary<string, object?>>)
                    AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(IDictionary<string, object?>)));

    private static string Describe(object? result) => result switch
    {
        null => string.Empty,
        string text => text,
        _ => JsonSerializer.Serialize(result, AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(object))),
    };
}
