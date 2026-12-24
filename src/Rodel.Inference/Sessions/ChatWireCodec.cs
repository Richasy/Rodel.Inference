// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.Json.Nodes;

namespace Rodel.Inference;

/// <summary>
/// Translates canonical chat requests onto the OpenAI Chat Completions wire shape and reads the
/// daemon's SSE stream back into canonical <see cref="InferenceEvent"/> instances.
/// </summary>
internal static class ChatWireCodec
{
    public static WireChatRequest ToWire(string model, InferenceRequest request)
    {
        InferenceRequestValidator.Validate(request);

        var wire = new WireChatRequest
        {
            Model = model,
            Stream = true,

            // Always request trailing usage so token accounting stays equivalent across modes.
            StreamOptions = new WireStreamOptions { IncludeUsage = true },
        };

        foreach (var message in request.Messages)
        {
            wire.Messages.Add(ToWire(message));
        }

        if (request.Sampling is { } sampling)
        {
            wire.Temperature = sampling.Temperature;
            wire.TopP = sampling.TopP;
            wire.TopK = sampling.TopK;
            wire.RepeatPenalty = sampling.RepeatPenalty;
            wire.FrequencyPenalty = sampling.FrequencyPenalty;
            wire.MaxCompletionTokens = sampling.MaxTokens;
            wire.Seed = sampling.Seed;
            wire.Stop = sampling.StopSequences.Count > 0 ? [.. sampling.StopSequences] : null;
            wire.ReasoningEffort = sampling.ReasoningEffort;
            wire.ReasoningBudgetTokens = sampling.ReasoningBudgetTokens;
        }

        if (request.ToolChoice is not ToolChoice.None && request.Tools is { Count: > 0 } tools)
        {
            wire.Tools = new List<WireTool>(tools.Count);
            foreach (var tool in tools)
            {
                wire.Tools.Add(new WireTool
                {
                    Function = new WireToolFunction
                    {
                        Name = tool.Name,
                        Description = tool.Description,
                        Parameters = InferenceRequestValidator.ParseRequiredJson(
                            tool.ParametersSchema,
                            $"Tools[{tool.Name}].ParametersSchema"),
                    },
                });
            }

            wire.ToolChoice = request.ToolChoice switch
            {
                ToolChoice.Required => JsonValue.Create("required"),
                ToolChoice.Named named => new JsonObject
                {
                    ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = named.Name },
                },
                _ => null,
            };
        }
        else if (request.ToolChoice is ToolChoice.None)
        {
            wire.ToolChoice = JsonValue.Create("none");
        }

        wire.ResponseFormat = request.Constraint switch
        {
            OutputConstraint.Json => new WireResponseFormat { Type = "json_object" },
            OutputConstraint.JsonSchema schema => new WireResponseFormat
            {
                Type = "json_schema",
                JsonSchema = new WireJsonSchema
                {
                    Schema = InferenceRequestValidator.ParseRequiredJson(
                        schema.Schema,
                        "OutputConstraint.JsonSchema"),
                },
            },
            _ => null,
        };

        wire.Grammar = request.Constraint is OutputConstraint.Grammar grammar ? grammar.Gbnf : null;
        return wire;
    }

    public static IAsyncEnumerable<InferenceEvent> ReadStreamAsync(
        Stream stream,
        CancellationToken cancellationToken = default) =>
        OpenAiEventReader.ReadAsync(stream, cancellationToken);

    private static WireContent ToWireContent(IReadOnlyList<ContentPart> content)
    {
        if (!content.Any(part => part is ContentPart.Image or ContentPart.Audio))
        {
            var text = new StringBuilder();
            foreach (var part in content)
            {
                if (part is ContentPart.Text piece)
                {
                    text.Append(piece.Value);
                }
            }

            return WireContent.FromText(text.ToString());
        }

        var parts = new List<WirePart>(content.Count);

        foreach (var part in content)
        {
            parts.Add(part switch
            {
                ContentPart.Text text => new WirePart { Type = "text", Text = text.Value },
                ContentPart.Image image => new WirePart
                {
                    Type = "image_url",
                    Url = $"data:{image.MediaType};base64,{Convert.ToBase64String(image.Data.Span)}",
                },
                ContentPart.Audio audio => new WirePart
                {
                    Type = "input_audio",
                    Data = Convert.ToBase64String(audio.Data.Span),
                    Format = audio.MediaType is "audio/mpeg" or "audio/mp3" ? "mp3" : "wav",
                },
                _ => throw new NotSupportedException($"Unknown content part '{part.GetType().Name}'."),
            });
        }

        return WireContent.FromParts(parts);
    }

    private static WireMessage ToWire(ChatMessage message)
    {
        var wire = new WireMessage
        {
            Role = message.Role switch
            {
                ChatRole.System => "system",
                ChatRole.Assistant => "assistant",
                ChatRole.Tool => "tool",
                _ => "user",
            },
            Content = ToWireContent(message.Content),
            ToolCallId = message.ToolCallId,
            ReasoningContent = message.ReasoningContent,
        };

        if (message.ToolCalls is { Count: > 0 } calls)
        {
            wire.ToolCalls = new List<WireToolCall>(calls.Count);
            for (var index = 0; index < calls.Count; index++)
            {
                wire.ToolCalls.Add(new WireToolCall
                {
                    Index = index,
                    Id = calls[index].Id,
                    Type = "function",
                    Function = new WireToolCallFunction
                    {
                        Name = calls[index].ToolName,
                        Arguments = calls[index].ArgumentsJson,
                    },
                });
            }
        }

        return wire;
    }
}
