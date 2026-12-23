// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>Role of a message in a conversation.</summary>
public enum ChatRole
{
    /// <summary>Instructions that frame the whole conversation.</summary>
    System,

    /// <summary>Input from the end user.</summary>
    User,

    /// <summary>Output previously produced by the model.</summary>
    Assistant,

    /// <summary>The result of a tool invocation the model requested.</summary>
    Tool,
}

/// <summary>One part of a message's content.</summary>
/// <remarks>
/// Content is a list of parts rather than a string because vision and audio models take interleaved
/// media, and the position of an image relative to the surrounding text is semantically meaningful.
/// </remarks>
public abstract record ContentPart
{
    private ContentPart()
    {
    }

    /// <summary>Plain text.</summary>
    /// <param name="Value">The text content.</param>
    public sealed record Text(string Value) : ContentPart;

    /// <summary>An image supplied as raw bytes.</summary>
    /// <param name="Data">Encoded image bytes.</param>
    /// <param name="MediaType">IANA media type, for example <c>image/png</c>.</param>
    public sealed record Image(ReadOnlyMemory<byte> Data, string MediaType) : ContentPart;

    /// <summary>Audio supplied as raw bytes.</summary>
    /// <param name="Data">Encoded audio bytes.</param>
    /// <param name="MediaType">IANA media type, for example <c>audio/wav</c>.</param>
    public sealed record Audio(ReadOnlyMemory<byte> Data, string MediaType) : ContentPart;
}

/// <summary>A tool invocation the model asked for, as it appears in conversation history.</summary>
/// <remarks>
/// Needed to send a tool conversation back to the model. After the model calls a tool the client
/// replays the assistant turn that requested it together with the tool's result, so a message type
/// that cannot carry the request half makes every conversation stop after the first call.
/// </remarks>
/// <param name="Id">Identifier the matching <see cref="ChatRole.Tool"/> message answers.</param>
/// <param name="ToolName">The tool that was called.</param>
/// <param name="ArgumentsJson">The complete JSON argument object.</param>
public sealed record ToolCall(string Id, string ToolName, string ArgumentsJson);

/// <summary>One message in a conversation.</summary>
/// <param name="Role">Who produced the message.</param>
/// <param name="Content">The message content, as ordered parts.</param>
/// <param name="ToolCallId">
/// For <see cref="ChatRole.Tool"/> messages, the call this message answers.
/// </param>
/// <param name="ToolCalls">
/// For <see cref="ChatRole.Assistant"/> messages, the tool calls this turn requested.
/// </param>
public sealed record ChatMessage(
    ChatRole Role,
    IReadOnlyList<ContentPart> Content,
    string? ToolCallId = null,
    IReadOnlyList<ToolCall>? ToolCalls = null)
{
    /// <summary>The assistant's prior reasoning, kept separate from visible text and tool calls.</summary>
    public string? ReasoningContent { get; init; }

    /// <summary>Creates a text-only message.</summary>
    /// <param name="role">Who produced the message.</param>
    /// <param name="text">The message text.</param>
    /// <returns>A message with a single text part.</returns>
    public static ChatMessage FromText(ChatRole role, string text) =>
        new(role, [new ContentPart.Text(text)]);
}

/// <summary>A tool the model may call.</summary>
/// <param name="Name">Tool name the model refers to.</param>
/// <param name="Description">What the tool does, used by the model to decide when to call it.</param>
/// <param name="ParametersSchema">JSON Schema describing the tool's arguments.</param>
public sealed record ToolDefinition(string Name, string Description, string ParametersSchema);

/// <summary>Constrains how the model chooses among the offered tools.</summary>
public abstract record ToolChoice
{
    private ToolChoice()
    {
    }

    /// <summary>Let the model decide whether to call a tool.</summary>
    public sealed record Auto : ToolChoice;

    /// <summary>Forbid tool calls for this turn.</summary>
    public sealed record None : ToolChoice;

    /// <summary>Require the model to call at least one offered tool.</summary>
    public sealed record Required : ToolChoice;

    /// <summary>Require the model to call one specific offered tool by name.</summary>
    /// <param name="Name">Name of the declared tool to invoke.</param>
    public sealed record Named(string Name) : ToolChoice;

    /// <summary>Validates this choice against the declared tools before serialization.</summary>
    /// <param name="tools">The tools offered on the request, if any.</param>
    public void Validate(IReadOnlyList<ToolDefinition>? tools)
    {
        switch (this)
        {
            case Required when tools is not { Count: > 0 }:
                throw new ArgumentException("ToolChoice.Required requires at least one entry in Tools.", nameof(tools));
            case Named named:
                if (string.IsNullOrWhiteSpace(named.Name))
                {
                    throw new ArgumentException("ToolChoice.Named requires a non-empty tool name.", nameof(tools));
                }

                var matches = tools?.Count(tool => string.Equals(tool.Name, named.Name, StringComparison.Ordinal)) ?? 0;
                if (matches == 0)
                {
                    throw new ArgumentException($"ToolChoice.Named names '{named.Name}', which is not present in Tools.", nameof(tools));
                }

                if (matches > 1)
                {
                    throw new ArgumentException($"ToolChoice.Named names '{named.Name}', which matches multiple entries in Tools.", nameof(tools));
                }

                break;
        }
    }
}

/// <summary>Constrains the shape of the model's output.</summary>
public abstract record OutputConstraint
{
    private OutputConstraint()
    {
    }

    /// <summary>Requires syntactically valid JSON without constraining its shape.</summary>
    public sealed record Json : OutputConstraint;

    /// <summary>Requires output conforming to a JSON Schema.</summary>
    /// <param name="Schema">The schema, passed through to the worker rather than compiled locally.</param>
    public sealed record JsonSchema(string Schema) : OutputConstraint;

    /// <summary>Requires output conforming to a raw grammar.</summary>
    /// <param name="Gbnf">A GBNF grammar.</param>
    public sealed record Grammar(string Gbnf) : OutputConstraint;
}

/// <summary>Per-request sampling and decoding parameters.</summary>
/// <remarks>
/// Everything here can change between requests without reloading the model. Anything that cannot
/// belongs in <see cref="ModelLoadOptions"/>.
/// </remarks>
public sealed record SamplingOptions
{
    /// <summary>Softmax temperature.</summary>
    public float? Temperature { get; init; }

    /// <summary>Nucleus sampling threshold.</summary>
    public float? TopP { get; init; }

    /// <summary>Top-k sampling cutoff.</summary>
    public int? TopK { get; init; }

    /// <summary>Maximum tokens to generate.</summary>
    public int? MaxTokens { get; init; }

    /// <summary>Sequences that stop generation when produced.</summary>
    public IReadOnlyList<string> StopSequences { get; init; } = [];

    /// <summary>Seed for reproducible sampling.</summary>
    public ulong? Seed { get; init; }

    /// <summary>Penalty applied to already-present tokens.</summary>
    public float? RepeatPenalty { get; init; }

    /// <summary>Additive penalty scaled by the number of times a token has appeared.</summary>
    public float? FrequencyPenalty { get; init; }

    /// <summary>
    /// Reasoning effort level passed to the model's chat template (for example <c>none</c>,
    /// <c>low</c>, <c>medium</c>, <c>high</c>, <c>xhigh</c>, or <c>max</c>).
    /// </summary>
    public string? ReasoningEffort { get; init; }

    /// <summary>
    /// Token budget for reasoning: <c>-1</c> for unrestricted, <c>0</c> to end reasoning
    /// immediately, or a positive token cap.
    /// </summary>
    public int? ReasoningBudgetTokens { get; init; }
}

/// <summary>One inference request, independent of the wire protocol it arrived on.</summary>
/// <param name="Messages">The conversation.</param>
/// <param name="Sampling">Sampling parameters.</param>
/// <param name="Tools">Tools the model may call.</param>
/// <param name="Constraint">Optional output constraint.</param>
public sealed record InferenceRequest(
    IReadOnlyList<ChatMessage> Messages,
    SamplingOptions? Sampling = null,
    IReadOnlyList<ToolDefinition>? Tools = null,
    OutputConstraint? Constraint = null)
{
    /// <summary>How the model may or must choose among <see cref="Tools"/>; null means automatic.</summary>
    public ToolChoice? ToolChoice { get; init; }
}
