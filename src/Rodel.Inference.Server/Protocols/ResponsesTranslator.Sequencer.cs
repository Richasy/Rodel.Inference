// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Rodel.Inference.Server;

/// <summary>Allocating the output and content indices that every streamed event carries.</summary>
internal static partial class ResponsesTranslator
{
    private enum ItemEventKind
    {
        ItemAdded,
        PartAdded,
        TextDelta,
        TextDone,
        PartDone,
        ArgumentsDelta,
        ArgumentsDone,
        ItemDone,
    }

    private readonly record struct ItemEvent(
        ItemEventKind Kind,
        int OutputIndex,
        int ContentIndex,
        string ItemId,
        bool IsReasoning,
        string? Text = null,
        string? Name = null,
        ResponsesContentPartDto? Part = null,
        ResponsesOutputItemDto? Item = null);

    /// <summary>
    /// Allocates output items and content parts, and describes the transitions between them.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Indices come from counters incremented when an item or a part is actually opened, never from
    /// a calculation over what the response turned out to contain. Both official accumulators use
    /// them as direct subscripts — the Python SDK raises <c>IndexError</c> on
    /// <c>snapshot.output[event.output_index]</c> and the Node SDK throws
    /// <c>OpenAIError("missing output at index N")</c> — so an index that names something never
    /// announced crashes the client rather than confusing it.
    /// </para>
    /// <para>
    /// Parallel function-call items remain independently open until canonical
    /// <see cref="InferenceEvent.ToolCallCompleted"/> or terminal drain, so interleaved argument
    /// deltas are routed to their live item and never emitted after a closing event.
    /// </para>
    /// </remarks>
    private sealed class ItemSequencer(string responseId)
    {
        private readonly List<Item> _items = [];
        private Dictionary<string, int>? _tools;

        // Item identifiers are derived from the response they belong to rather than randomised.
        // Both upstreams generate them at random, which makes a stream impossible to pin as bytes
        // and an identifier impossible to trace back to the response that produced it.
        private readonly string _suffix = responseId.StartsWith("resp_", StringComparison.Ordinal)
            ? responseId["resp_".Length..]
            : responseId;

        private int _openContent = -1;

        public void Text(string text, List<ItemEvent>? emit) => Append(ItemKind.Message, text, emit);

        public void Reasoning(string text, List<ItemEvent>? emit) => Append(ItemKind.Reasoning, text, emit);

        public void StartTool(string callId, string toolName, List<ItemEvent>? emit)
        {
            _tools ??= new Dictionary<string, int>(StringComparer.Ordinal);
            if (_tools.ContainsKey(callId))
            {
                return;
            }

            if (_openContent >= 0)
            {
                CloseItem(_openContent, emit);
                _openContent = -1;
            }

            var index = _items.Count;
            _tools[callId] = index;

            // Two identifiers, not one. `id` names the output item and `call_id` is the handle a
            // client puts on the function_call_output it sends back; conflating them makes a
            // multi-turn tool conversation impossible to correlate.
            var item = new Item(ItemKind.FunctionCall, Identify("fc_", index))
            {
                CallId = callId,
                Name = toolName,
            };

            _items.Add(item);

            emit?.Add(new ItemEvent(
                ItemEventKind.ItemAdded,
                index,
                0,
                item.Id,
                false,
                Item: MaterializeInProgress(item)));
        }

        public void ToolArguments(string callId, string fragment, List<ItemEvent>? emit)
        {
            if (fragment.Length == 0 || _tools is null || !_tools.TryGetValue(callId, out var index))
            {
                return;
            }

            var item = _items[index];
            if (item.IsClosed)
            {
                return;
            }

            item.Buffer!.Append(fragment);

            // Forwarded as it arrives, because that is what the event is for. A renderer that
            // buffers the whole document and emits it once is ollama's Chat defect (#9092) wearing
            // a different event name.
            emit?.Add(new ItemEvent(
                ItemEventKind.ArgumentsDelta,
                index,
                0,
                item.Id,
                false,
                Text: fragment));
        }

        public void CompleteTool(string callId, List<ItemEvent>? emit)
        {
            if (_tools is null || !_tools.TryGetValue(callId, out var index))
            {
                return;
            }

            if (!_items[index].IsClosed)
            {
                CloseItem(index, emit);
            }
        }

        public void CloseOpen(List<ItemEvent>? emit)
        {
            for (var index = 0; index < _items.Count; index++)
            {
                if (!_items[index].IsClosed)
                {
                    CloseItem(index, emit);
                }
            }

            _openContent = -1;
        }

        public List<ResponsesOutputItemDto> Materialize()
        {
            var output = new List<ResponsesOutputItemDto>(_items.Count);
            for (var index = 0; index < _items.Count; index++)
            {
                var item = _items[index];
                output.Add(item.CompletedDto ?? MaterializeCompleted(item, item.FinalizeText()));
            }

            return output;
        }

        private void CloseItem(int index, List<ItemEvent>? emit)
        {
            var item = _items[index];
            item.IsClosed = true;
            var text = item.FinalizeText();
            var completedDto = MaterializeCompleted(item, text);
            item.CompletedDto = completedDto;

            if (emit is null)
            {
                return;
            }

            if (item.Kind is ItemKind.FunctionCall)
            {
                emit.Add(new ItemEvent(
                    ItemEventKind.ArgumentsDone,
                    index,
                    0,
                    item.Id,
                    false,
                    Text: text,
                    Name: item.Name));
            }
            else
            {
                var reasoning = item.Kind is ItemKind.Reasoning;
                emit.Add(new ItemEvent(ItemEventKind.TextDone, index, 0, item.Id, reasoning, Text: text));
                emit.Add(new ItemEvent(
                    ItemEventKind.PartDone,
                    index,
                    0,
                    item.Id,
                    reasoning,
                    Part: Part(item.Kind, text)));
            }

            emit.Add(new ItemEvent(
                ItemEventKind.ItemDone,
                index,
                0,
                item.Id,
                false,
                Item: completedDto));
        }

        private string Identify(string prefix, int outputIndex)
            => string.Create(CultureInfo.InvariantCulture, $"{prefix}{_suffix}_{outputIndex}");

        private static ResponsesContentPartDto Part(ItemKind kind, string text) => kind is ItemKind.Reasoning
            ? new ResponsesContentPartDto { Type = "reasoning_text", Text = text }
            : new ResponsesContentPartDto
            {
                Type = "output_text",
                Text = text,

                // Required on an output_text part. `logprobs` is not, and is left off rather than
                // written empty, because the part shape and the event shape disagree about it.
                Annotations = RawJson.EmptyArray,
            };

        private static ResponsesOutputItemDto MaterializeInProgress(Item item) => item.Kind switch
        {
            ItemKind.FunctionCall => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "function_call",
                Status = "in_progress",
                CallId = item.CallId,
                Name = item.Name,
                Arguments = string.Empty,
            },

            ItemKind.Reasoning => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "reasoning",
                Status = "in_progress",

                // Required on a reasoning item and empty on purpose: the raw thinking goes in
                // `content`, because calling it a summary would be a claim about text nobody
                // summarised.
                Summary = RawJson.EmptyArray,
                Content = [],
            },

            _ => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "message",
                Status = "in_progress",
                Role = "assistant",
                Content = [],
            },
        };

        private static ResponsesOutputItemDto MaterializeCompleted(Item item, string text) => item.Kind switch
        {
            ItemKind.FunctionCall => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "function_call",
                Status = "completed",
                CallId = item.CallId,
                Name = item.Name,
                Arguments = text,
            },

            ItemKind.Reasoning => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "reasoning",
                Status = "completed",
                Summary = RawJson.EmptyArray,
                Content = [Part(ItemKind.Reasoning, text)],
            },

            _ => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "message",
                Status = "completed",
                Role = "assistant",
                Content = [Part(ItemKind.Message, text)],
            },
        };

        private void Append(ItemKind kind, string text, List<ItemEvent>? emit)
        {
            if (text.Length == 0)
            {
                return;
            }

            if (_openContent < 0 || _items[_openContent].Kind != kind)
            {
                if (_openContent >= 0)
                {
                    CloseItem(_openContent, emit);
                    _openContent = -1;
                }

                _openContent = _items.Count;
                var opened = new Item(kind, Identify(kind is ItemKind.Reasoning ? "rs_" : "msg_", _openContent));

                _items.Add(opened);

                if (emit is not null)
                {
                    emit.Add(new ItemEvent(
                        ItemEventKind.ItemAdded,
                        _openContent,
                        0,
                        opened.Id,
                        kind is ItemKind.Reasoning,
                        Item: MaterializeInProgress(opened)));

                    // Opened even for reasoning, which llama.cpp does not do. The Node accumulator
                    // subscripts `output.content[content_index]` on a reasoning delta and throws
                    // OpenAIError("missing content at index 0") when nothing announced the part.
                    emit.Add(new ItemEvent(
                        ItemEventKind.PartAdded,
                        _openContent,
                        0,
                        opened.Id,
                        kind is ItemKind.Reasoning,
                        Part: Part(kind, string.Empty)));
                }
            }

            var active = _items[_openContent];
            active.Buffer!.Append(text);

            emit?.Add(new ItemEvent(
                ItemEventKind.TextDelta,
                _openContent,
                0,
                active.Id,
                kind is ItemKind.Reasoning,
                Text: text));
        }

        private enum ItemKind
        {
            Message,
            Reasoning,
            FunctionCall,
        }

        private sealed class Item(ItemKind kind, string id)
        {
            public ItemKind Kind { get; } = kind;

            public string Id { get; } = id;

            public string? CallId { get; init; }

            public string? Name { get; init; }

            public bool IsClosed { get; set; }

            public StringBuilder? Buffer { get; private set; } = new();

            public string? FinalizedText { get; private set; }

            public ResponsesOutputItemDto? CompletedDto { get; set; }

            public string FinalizeText()
            {
                if (FinalizedText is null)
                {
                    FinalizedText = Buffer is { Length: > 0 } ? Buffer.ToString() : string.Empty;
                    Buffer = null;
                }

                return FinalizedText;
            }
        }
    }
}
