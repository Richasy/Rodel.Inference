// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference;

/// <summary>
/// Renders the canonical event stream as <c>Microsoft.Extensions.AI</c> updates.
/// </summary>
/// <remarks>
/// <para>
/// The only place this translation happens, for either mode. Both sessions produce
/// <see cref="InferenceEvent"/>, so an application cannot observe a difference between attaching to
/// the service and hosting the engine unless this file changes — consistency by construction rather
/// than by keeping two renderings in agreement.
/// </para>
/// <para>
/// <b>Tool calls are assembled here, not forwarded.</b> The canonical stream carries argument
/// fragments because that is what OpenAI-compatible HTTP clients require, and
/// <c>Microsoft.Extensions.AI</c> requires the opposite: a <see cref="FunctionCallContent"/> whose
/// <c>Arguments</c> dictionary is complete. Its own OpenAI adapter buffers per tool-call index and
/// emits one consolidated content after the stream ends, and <c>FunctionInvokingChatClient</c> —
/// the middleware that actually runs a tool — will not act on anything less. Emitting partial calls
/// mid-stream would be silently useless.
/// </para>
/// <para>
/// <b>Every update carries the same <c>MessageId</c>.</b> The library starts a new
/// <c>ChatMessage</c> whenever the author, role or message id changes, so a response whose updates
/// disagree folds into several assistant messages instead of one — which is exactly what
/// <c>GetStreamingResponseAsync_AppendToHistory</c> in the conformance suite asserts against.
/// </para>
/// </remarks>
internal static class ChatUpdateTranslator
{
    /// <summary>
    /// Translates one canonical stream.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="model">The model name reported back to the caller.</param>
    /// <param name="cancellationToken">Cancels the translation as well as the source.</param>
    /// <returns>The updates a consumer enumerates.</returns>
    public static async IAsyncEnumerable<ChatResponseUpdate> ToUpdatesAsync(
        IAsyncEnumerable<InferenceEvent> events,
        string model,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);

        var responseId = "chatcmpl-" + Guid.NewGuid().ToString("N");
        var createdAt = DateTimeOffset.UtcNow;
        var calls = new Dictionary<string, PendingCall>(StringComparer.Ordinal);
        var order = new List<string>();
        InferenceUsage? usage = null;

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // cancellation token, so a translator that only forwards it keeps producing updates for
            // a consumer that has gone away.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started started:
                    if (started.ResponseId is { Length: > 0 } id)
                    {
                        responseId = id;
                    }

                    createdAt = started.CreatedAt;
                    break;

                case InferenceEvent.TextDelta text:
                    yield return Update(responseId, model, createdAt, new TextContent(text.Text));
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    // Its own content type rather than folded into the answer. The library coalesces
                    // the two separately, so a consumer can still tell what the model was thinking
                    // from what it decided to say.
                    yield return Update(responseId, model, createdAt, new TextReasoningContent(reasoning.Text));
                    break;

                case InferenceEvent.ToolCallStarted started:
                    if (!calls.ContainsKey(started.CallId))
                    {
                        order.Add(started.CallId);
                    }

                    calls[started.CallId] = new PendingCall(started.Index, started.ToolName, new StringBuilder());
                    break;

                case InferenceEvent.ToolCallArgumentsDelta fragment:
                    if (calls.TryGetValue(fragment.CallId, out var pending))
                    {
                        pending.Arguments.Append(fragment.ArgumentsJson);
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    yield return Final(
                        responseId,
                        model,
                        createdAt,
                        completed.Reason,
                        completed.Usage ?? usage,
                        calls,
                        order);
                    break;

                case InferenceEvent.Failed failure:
                    // There is no content type for a failure, and swallowing one would hand back a
                    // silently truncated answer. Every implementation of this interface signals a
                    // provider error by throwing.
                    throw new ModelLoadException(failure.Error);
            }
        }
    }

    private static ChatResponseUpdate Update(
        string responseId,
        string model,
        DateTimeOffset createdAt,
        AIContent content) => new()
        {
            Role = MeaiChatRole.Assistant,
            ResponseId = responseId,
            MessageId = responseId,
            ModelId = model,
            CreatedAt = createdAt,
            Contents = [content],
        };

    private static ChatResponseUpdate Final(
        string responseId,
        string model,
        DateTimeOffset createdAt,
        InferenceFinishReason reason,
        InferenceUsage? usage,
        Dictionary<string, PendingCall> calls,
        List<string> order)
    {
        var contents = new List<AIContent>();

        // In the order the calls were announced, which is the order their indexes describe. A
        // dictionary's enumeration order is not that, and parallel calls handed back in the wrong
        // order pair arguments with the wrong tool.
        foreach (var callId in order)
        {
            var call = calls[callId];
            contents.Add(FunctionCallContent.CreateFromParsedArguments(
                call.Arguments.ToString(),
                callId,
                call.Name,
                ParseArguments));
        }

        if (usage is { } counted)
        {
            // Reported as content in the stream, which is where the library looks for it: there is
            // no Usage property on an update, and a consumer that never sees a UsageContent has no
            // token accounting at all. The measurements the library has no property for ride in
            // AdditionalCounts, which is what that dictionary exists for.
            contents.Add(new UsageContent(new UsageDetails
            {
                InputTokenCount = counted.PromptTokens,
                OutputTokenCount = counted.CompletionTokens,
                TotalTokenCount = counted.TotalTokens,
            }.Record(counted)));
        }

        return new ChatResponseUpdate
        {
            Role = MeaiChatRole.Assistant,
            ResponseId = responseId,
            MessageId = responseId,
            ModelId = model,
            CreatedAt = createdAt,
            Contents = contents,

            // A turn that asked for a tool reports tool calls whatever stopped generation. Clients
            // branch on this to decide whether to run the tool, so "stop" makes the call ignored.
            FinishReason = order.Count > 0
                ? ChatFinishReason.ToolCalls
                : reason switch
                {
                    InferenceFinishReason.Length => ChatFinishReason.Length,
                    InferenceFinishReason.ToolCalls => ChatFinishReason.ToolCalls,
                    _ => ChatFinishReason.Stop,
                },
        };
    }

    private static IDictionary<string, object?>? ParseArguments(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return null;
        }

        // Source-generated metadata rather than reflection: this package is trim- and AOT-clean, and
        // the library's own context already covers this exact shape.
        return JsonSerializer.Deserialize(
            json,
            (System.Text.Json.Serialization.Metadata.JsonTypeInfo<IDictionary<string, object?>>)
                AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(IDictionary<string, object?>)));
    }

    private sealed record PendingCall(int Index, string Name, StringBuilder Arguments);
}
