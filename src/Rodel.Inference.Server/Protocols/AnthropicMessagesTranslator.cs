// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>
/// Renders the canonical event stream as Anthropic Messages, and reads requests back.
/// </summary>
/// <remarks>
/// <para>
/// Pure and synchronous on both sides, for the same reason as the OpenAI surface: a protocol
/// adapter's defects are byte-level, and none of them need a socket to reproduce.
/// </para>
/// <para>
/// The streaming and non-streaming shapes are produced by driving one block sequencer, not by two
/// algorithms that happen to agree. The specification says a streamed block's <c>index</c>
/// "corresponds to its index in the final Message <c>content</c> array", so computing the two
/// separately is precisely how they come to disagree.
/// </para>
/// </remarks>
internal static class AnthropicMessagesTranslator
{
    /// <summary>
    /// Renders a canonical stream as the exact sequence of SSE frames a client receives.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the message.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <param name="cancellationToken">Cancels reading the source stream.</param>
    /// <returns>The frames, each already terminated.</returns>
    public static async IAsyncEnumerable<string> ToStream(
        IAsyncEnumerable<InferenceEvent> events,
        string responseId,
        string model,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(events);

        var blocks = new BlockSequencer();
        var started = false;
        var finished = false;
        InferenceUsage? usage = null;

        await foreach (var evt in events.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            // Checked here as well as by the source. An async iterator does not observe its own
            // token, so a renderer that only forwards it keeps producing frames for a client that
            // has gone away.
            cancellationToken.ThrowIfCancellationRequested();

            switch (evt)
            {
                case InferenceEvent.Started:
                    started = true;
                    yield return Frame("message_start", JsonSerializer.Serialize(
                        new AnthropicMessageStartDto
                        {
                            Message = new AnthropicMessageDto
                            {
                                Id = responseId,
                                Model = model,

                                // Zero rather than a guess. The canonical stream reports token
                                // counts when the worker does, which is at the end; the real
                                // numbers arrive in message_delta, whose usage is cumulative.
                                Usage = new AnthropicUsageDto(),
                            },
                        },
                        AnthropicJson.MessageStart));
                    break;

                case InferenceEvent.TextDelta text:
                    foreach (var frame in Render(blocks.Text(text.Text)))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    foreach (var frame in Render(blocks.Thinking(reasoning.Text)))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallStarted call:
                    foreach (var frame in Render(blocks.StartTool(call.CallId, call.ToolName)))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    foreach (var frame in Render(blocks.ToolArguments(arguments.CallId, arguments.ArgumentsJson)))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    finished = true;
                    usage = completed.Usage ?? usage;
                    foreach (var frame in Close(blocks, completed.Reason, usage))
                    {
                        yield return frame;
                    }

                    break;

                case InferenceEvent.Failed failure:
                    // An error after the headers are sent cannot become a status code, so it is
                    // delivered as the stream's own error event. Unlike the OpenAI surface there is
                    // no terminal marker to send afterwards: the specification makes the error
                    // event itself terminal, and the SDKs raise on it.
                    yield return Frame("error", JsonSerializer.Serialize(
                        AnthropicError.Envelope(failure.Error),
                        AnthropicJson.Failure));
                    yield break;
            }
        }

        // A source that stopped without a terminal event still has to leave a well-formed stream
        // behind. Every SDK settles its accumulated message on message_stop and waits indefinitely
        // without one.
        if (!finished && started)
        {
            foreach (var frame in Close(blocks, InferenceFinishReason.Stop, usage))
            {
                yield return frame;
            }
        }
    }

    /// <summary>
    /// Collects a canonical stream into one complete message.
    /// </summary>
    /// <param name="events">The canonical events, in order.</param>
    /// <param name="responseId">Identifier for the message.</param>
    /// <param name="model">The model name to echo back.</param>
    /// <returns>The message, or the failure that ended the stream.</returns>
    public static (AnthropicMessageDto? Message, InferenceError? Error) ToMessage(
        IEnumerable<InferenceEvent> events,
        string responseId,
        string model)
    {
        ArgumentNullException.ThrowIfNull(events);

        var blocks = new BlockSequencer();
        InferenceUsage? usage = null;
        var reason = InferenceFinishReason.Stop;

        foreach (var evt in events)
        {
            switch (evt)
            {
                case InferenceEvent.TextDelta text:
                    Drain(blocks.Text(text.Text));
                    break;

                case InferenceEvent.ReasoningDelta reasoning:
                    Drain(blocks.Thinking(reasoning.Text));
                    break;

                case InferenceEvent.ToolCallStarted call:
                    Drain(blocks.StartTool(call.CallId, call.ToolName));
                    break;

                case InferenceEvent.ToolCallArgumentsDelta arguments:
                    Drain(blocks.ToolArguments(arguments.CallId, arguments.ArgumentsJson));
                    break;

                case InferenceEvent.UsageReported reported:
                    usage = reported.Usage;
                    break;

                case InferenceEvent.Completed completed:
                    usage = completed.Usage ?? usage;
                    reason = completed.Reason;
                    break;

                case InferenceEvent.Failed failure:
                    return (null, failure.Error);
            }
        }

        Drain(blocks.CloseOpen());

        return (
            new AnthropicMessageDto
            {
                Id = responseId,
                Model = model,
                Content = [.. blocks.Materialize()],
                StopReason = StopReason(reason, blocks.HasToolCalls),
                StopSequence = null,
                Usage = ToUsage(usage),
            },
            null);
    }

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
            tools = [];
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in offered)
            {
                if (tool.Name is not { Length: > 0 } name)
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

    /// <summary>
    /// Maps a canonical finish reason onto the Anthropic vocabulary.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A turn that produced a tool call reports <c>tool_use</c> whatever stopped generation.
    /// Clients key their agent loop on it, and a proxy reporting <c>end_turn</c> for a turn holding
    /// a <c>tool_use</c> block made SDK consumers drop the call silently — maximhq/bifrost
    /// <see href="https://github.com/maximhq/bifrost/issues/4065">#4065</see>.
    /// </para>
    /// <para>
    /// A cancelled turn reports null rather than a value. Anthropic has no vocabulary for "the
    /// caller went away", and every available word would assert something false; <c>stop_reason</c>
    /// is nullable precisely because a message can lack one. ollama maps anything it does not
    /// recognise — including a closed connection — onto <c>stop_sequence</c>, which tells a client
    /// a stop sequence fired when none did.
    /// </para>
    /// <para>
    /// <c>stop_sequence</c> is never produced. llama-server's OpenAI surface reports
    /// <c>finish_reason: "stop"</c> for an end-of-sequence token and for a matched stop string
    /// alike, and it removes the matched string from the output, so neither which sequence fired
    /// nor whether one fired at all reaches this process.
    /// </para>
    /// </remarks>
    private static string? StopReason(InferenceFinishReason reason, bool hadToolCalls) => reason switch
    {
        InferenceFinishReason.ToolCalls => "tool_use",
        _ when hadToolCalls => "tool_use",
        InferenceFinishReason.Length => "max_tokens",
        InferenceFinishReason.Cancelled => null,
        _ => "end_turn",
    };

    private static IEnumerable<string> Close(
        BlockSequencer blocks,
        InferenceFinishReason reason,
        InferenceUsage? usage)
    {
        foreach (var frame in Render(blocks.CloseOpen()))
        {
            yield return frame;
        }

        yield return Frame("message_delta", JsonSerializer.Serialize(
            new AnthropicMessageDeltaDto
            {
                Delta = new AnthropicMessageDeltaBodyDto
                {
                    StopReason = StopReason(reason, blocks.HasToolCalls),
                    StopSequence = null,
                },
                Usage = ToUsage(usage),
            },
            AnthropicJson.MessageDelta));

        yield return Frame("message_stop", JsonSerializer.Serialize(
            new AnthropicMessageStopDto(),
            AnthropicJson.MessageStop));
    }

    private static IEnumerable<string> Render(IEnumerable<BlockEvent> events)
    {
        foreach (var evt in events)
        {
            yield return evt.Kind switch
            {
                BlockEventKind.Start => Frame("content_block_start", JsonSerializer.Serialize(
                    new AnthropicContentBlockStartDto { Index = evt.Index, ContentBlock = evt.Block! },
                    AnthropicJson.BlockStart)),

                BlockEventKind.Delta => Frame("content_block_delta", JsonSerializer.Serialize(
                    new AnthropicContentBlockDeltaDto { Index = evt.Index, Delta = evt.Delta! },
                    AnthropicJson.BlockDelta)),

                _ => Frame("content_block_stop", JsonSerializer.Serialize(
                    new AnthropicContentBlockStopDto { Index = evt.Index },
                    AnthropicJson.BlockStop)),
            };
        }
    }

    private static void Drain(IEnumerable<BlockEvent> events)
    {
        foreach (var _ in events)
        {
            // The sequencer's state is the product wanted here; the events describe it for the
            // streaming path only.
        }
    }

    private static AnthropicUsageDto ToUsage(InferenceUsage? usage) => new()
    {
        InputTokens = usage?.PromptTokens ?? 0,
        OutputTokens = usage?.CompletionTokens ?? 0,
    };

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
            var type = BlockType(block);
            if (type is not "text")
            {
                return (null, $"'{type}' is not a supported 'system' block type; only 'text' is.");
            }

            builder.Append(Text(block));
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
            switch (BlockType(block))
            {
                case "text":
                    parts.Add(new ContentPart.Text(Text(block)));
                    break;

                case "thinking":
                    if (block.TryGetProperty("thinking", out var thought) && thought.ValueKind is JsonValueKind.String)
                    {
                        reasoning.Append(thought.GetString());
                    }

                    break;

                // Encrypted provider state is not raw reasoning and cannot be interpreted here.
                case "redacted_thinking":
                    break;

                case "image":
                    var source = block.TryGetProperty("source", out var origin)
                        && origin.ValueKind is JsonValueKind.Object
                            ? origin
                            : default;

                    var sourceType = source.ValueKind is JsonValueKind.Object
                        && source.TryGetProperty("type", out var kind)
                            ? kind.GetString()
                            : null;

                    switch (sourceType)
                    {
                        case "base64":
                            if (!MediaContent.TryReadImageData(
                                source.TryGetProperty("media_type", out var media) ? media.GetString() : null,
                                source.TryGetProperty("data", out var data) ? data.GetString() : null,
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
                    calls ??= [];
                    calls.Add(new ToolCall(
                        block.TryGetProperty("id", out var id) ? id.GetString() ?? string.Empty : string.Empty,
                        block.TryGetProperty("name", out var name) ? name.GetString() ?? string.Empty : string.Empty,
                        block.TryGetProperty("input", out var input) ? input.GetRawText() : "{}"));
                    break;

                case "tool_result":
                    results ??= [];
                    results.Add(new ChatMessage(
                        ChatRole.Tool,
                        [new ContentPart.Text(ToolResultText(block))],
                        block.TryGetProperty("tool_use_id", out var toolUseId)
                            ? toolUseId.GetString()
                            : null));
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

    private static string ToolResultText(JsonElement block)
    {
        if (!block.TryGetProperty("content", out var content))
        {
            return string.Empty;
        }

        if (content.ValueKind is JsonValueKind.String)
        {
            return content.GetString() ?? string.Empty;
        }

        if (content.ValueKind is not JsonValueKind.Array)
        {
            return string.Empty;
        }

        var builder = new StringBuilder();
        foreach (var part in content.EnumerateArray())
        {
            if (BlockType(part) is "text")
            {
                builder.Append(Text(part));
            }
        }

        return builder.ToString();
    }

    private static string BlockType(JsonElement block)
        => block.ValueKind is JsonValueKind.Object && block.TryGetProperty("type", out var type)
            ? type.GetString() ?? string.Empty
            : string.Empty;

    private static string Text(JsonElement block)
        => block.TryGetProperty("text", out var text) ? text.GetString() ?? string.Empty : string.Empty;

    private static string Frame(string name, string payload)
        => string.Create(CultureInfo.InvariantCulture, $"event: {name}\ndata: {payload}\n\n");

    private enum BlockEventKind
    {
        Start,
        Delta,
        Stop,
    }

    private readonly record struct BlockEvent(
        BlockEventKind Kind,
        int Index,
        AnthropicContentBlockDto? Block,
        AnthropicDeltaDto? Delta);

    /// <summary>
    /// Allocates content blocks and describes the transitions between them.
    /// </summary>
    /// <remarks>
    /// Indices come from a counter incremented when a block is actually opened, never from a
    /// calculation over which kinds of block the response turned out to contain. The SDKs use the
    /// index as a direct subscript into the accumulated content array — a server that reserved an
    /// index for a text block it then never emitted crashed the Python SDK with
    /// <c>IndexError</c> at <c>_messages.py:465</c>
    /// (<see href="https://github.com/jundot/omlx/issues/1353">omlx#1353</see>, and
    /// <see href="https://github.com/anthropics/anthropic-sdk-python/issues/1192">#1192</see>).
    /// </remarks>
    private sealed class BlockSequencer
    {
        private readonly List<Block> _blocks = [];
        private readonly Dictionary<string, int> _tools = new(StringComparer.Ordinal);
        private int _open = -1;

        public bool HasToolCalls { get; private set; }

        public IEnumerable<BlockEvent> Text(string text) => Append("text", text);

        public IEnumerable<BlockEvent> Thinking(string text) => Append("thinking", text);

        public IEnumerable<BlockEvent> StartTool(string callId, string toolName)
        {
            foreach (var closing in CloseOpen())
            {
                yield return closing;
            }

            HasToolCalls = true;
            _open = _blocks.Count;
            _tools[callId] = _open;
            _blocks.Add(new Block("tool_use") { Id = callId, Name = toolName });

            yield return new BlockEvent(
                BlockEventKind.Start,
                _open,
                new AnthropicContentBlockDto
                {
                    Type = "tool_use",
                    Id = callId,
                    Name = toolName,

                    // An empty object, not an absent key. The SDKs merge the fragments that follow
                    // into it, and the specification's ToolUseBlock requires it.
                    Input = RawJson.EmptyObject,
                },
                null);
        }

        public IEnumerable<BlockEvent> ToolArguments(string callId, string fragment)
        {
            if (fragment.Length == 0 || !_tools.TryGetValue(callId, out var index))
            {
                yield break;
            }

            _blocks[index].Buffer.Append(fragment);

            // Forwarded as it arrives. The specification describes these as partial JSON strings
            // that the client concatenates and parses only at content_block_stop, so a renderer
            // that waits for the whole document defeats the design.
            yield return new BlockEvent(
                BlockEventKind.Delta,
                index,
                null,
                new AnthropicDeltaDto { Type = "input_json_delta", PartialJson = fragment });
        }

        public IEnumerable<BlockEvent> CloseOpen()
        {
            if (_open < 0)
            {
                yield break;
            }

            var closing = _open;
            _open = -1;

            // A signature is required on a thinking block and arrives immediately before its stop.
            // It is empty because it attests that a block came from Anthropic's models, which is
            // not a claim this daemon can make for a local one.
            if (_blocks[closing].Kind is "thinking")
            {
                yield return new BlockEvent(
                    BlockEventKind.Delta,
                    closing,
                    null,
                    new AnthropicDeltaDto { Type = "signature_delta", Signature = string.Empty });
            }

            yield return new BlockEvent(BlockEventKind.Stop, closing, null, null);
        }

        public IEnumerable<AnthropicContentBlockDto> Materialize()
        {
            foreach (var block in _blocks)
            {
                yield return block.Kind switch
                {
                    "tool_use" => new AnthropicContentBlockDto
                    {
                        Type = "tool_use",
                        Id = block.Id,
                        Name = block.Name,
                        Input = ReadArguments(block.Buffer.ToString()),
                    },
                    "thinking" => new AnthropicContentBlockDto
                    {
                        Type = "thinking",
                        Thinking = block.Buffer.ToString(),
                        Signature = string.Empty,
                    },
                    _ => new AnthropicContentBlockDto { Type = "text", Text = block.Buffer.ToString() },
                };
            }
        }

        private static RawJson ReadArguments(string arguments)
        {
            // A tool taking no arguments legitimately produces nothing, and input has to be an
            // object either way, so there is no shape in which the raw text could be returned.
            if (string.IsNullOrWhiteSpace(arguments))
            {
                return RawJson.EmptyObject;
            }

            try
            {
                using var document = JsonDocument.Parse(arguments);
                return document.RootElement.ValueKind is JsonValueKind.Object
                    ? new RawJson(document.RootElement.GetRawText())
                    : RawJson.EmptyObject;
            }
            catch (JsonException)
            {
                return RawJson.EmptyObject;
            }
        }

        private IEnumerable<BlockEvent> Append(string kind, string text)
        {
            if (text.Length == 0)
            {
                yield break;
            }

            if (_open < 0 || _blocks[_open].Kind != kind)
            {
                foreach (var closing in CloseOpen())
                {
                    yield return closing;
                }

                _open = _blocks.Count;
                _blocks.Add(new Block(kind));

                yield return new BlockEvent(
                    BlockEventKind.Start,
                    _open,
                    kind is "thinking"
                        ? new AnthropicContentBlockDto { Type = "thinking", Thinking = string.Empty }
                        : new AnthropicContentBlockDto { Type = "text", Text = string.Empty },
                    null);
            }

            _blocks[_open].Buffer.Append(text);

            yield return new BlockEvent(
                BlockEventKind.Delta,
                _open,
                null,
                kind is "thinking"
                    ? new AnthropicDeltaDto { Type = "thinking_delta", Thinking = text }
                    : new AnthropicDeltaDto { Type = "text_delta", Text = text });
        }

        private sealed class Block(string kind)
        {
            public string Kind { get; } = kind;

            public string? Id { get; init; }

            public string? Name { get; init; }

            public StringBuilder Buffer { get; } = new();
        }
    }
}
