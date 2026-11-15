// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;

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
    /// Indices come from counters incremented when an item or a part is actually opened, never from
    /// a calculation over what the response turned out to contain. Both official accumulators use
    /// them as direct subscripts — the Python SDK raises <c>IndexError</c> on
    /// <c>snapshot.output[event.output_index]</c> and the Node SDK throws
    /// <c>OpenAIError("missing output at index N")</c> — so an index that names something never
    /// announced crashes the client rather than confusing it.
    /// </remarks>
    private sealed class ItemSequencer(string responseId)
    {
        private readonly List<Item> _items = [];
        private readonly Dictionary<string, int> _tools = new(StringComparer.Ordinal);

        // Item identifiers are derived from the response they belong to rather than randomised.
        // Both upstreams generate them at random, which makes a stream impossible to pin as bytes
        // and an identifier impossible to trace back to the response that produced it.
        private readonly string _suffix = responseId.StartsWith("resp_", StringComparison.Ordinal)
            ? responseId["resp_".Length..]
            : responseId;

        private int _open = -1;

        public IEnumerable<ItemEvent> Text(string text) => Append(ItemKind.Message, text);

        public IEnumerable<ItemEvent> Reasoning(string text) => Append(ItemKind.Reasoning, text);

        public IEnumerable<ItemEvent> StartTool(string callId, string toolName)
        {
            foreach (var closing in CloseOpen())
            {
                yield return closing;
            }

            _open = _items.Count;
            _tools[callId] = _open;

            // Two identifiers, not one. `id` names the output item and `call_id` is the handle a
            // client puts on the function_call_output it sends back; conflating them makes a
            // multi-turn tool conversation impossible to correlate.
            var item = new Item(ItemKind.FunctionCall, Identify("fc_", _open))
            {
                CallId = callId,
                Name = toolName,
            };

            _items.Add(item);

            yield return new ItemEvent(
                ItemEventKind.ItemAdded,
                _open,
                0,
                item.Id,
                false,
                Item: Materialize(item, "in_progress"));
        }

        public IEnumerable<ItemEvent> ToolArguments(string callId, string fragment)
        {
            if (fragment.Length == 0 || !_tools.TryGetValue(callId, out var index))
            {
                yield break;
            }

            _items[index].Buffer.Append(fragment);

            // Forwarded as it arrives, because that is what the event is for. A renderer that
            // buffers the whole document and emits it once is ollama's Chat defect (#9092) wearing
            // a different event name.
            yield return new ItemEvent(
                ItemEventKind.ArgumentsDelta,
                index,
                0,
                _items[index].Id,
                false,
                Text: fragment);
        }

        public IEnumerable<ItemEvent> CloseOpen()
        {
            if (_open < 0)
            {
                yield break;
            }

            var closing = _open;
            var item = _items[closing];
            _open = -1;

            if (item.Kind is ItemKind.FunctionCall)
            {
                yield return new ItemEvent(
                    ItemEventKind.ArgumentsDone,
                    closing,
                    0,
                    item.Id,
                    false,
                    Text: item.Buffer.ToString(),
                    Name: item.Name);
            }
            else
            {
                var reasoning = item.Kind is ItemKind.Reasoning;
                var text = item.Buffer.ToString();

                yield return new ItemEvent(ItemEventKind.TextDone, closing, 0, item.Id, reasoning, Text: text);
                yield return new ItemEvent(
                    ItemEventKind.PartDone,
                    closing,
                    0,
                    item.Id,
                    reasoning,
                    Part: Part(item.Kind, text));
            }

            yield return new ItemEvent(
                ItemEventKind.ItemDone,
                closing,
                0,
                item.Id,
                false,
                Item: Materialize(item, "completed"));
        }

        public List<ResponsesOutputItemDto> Materialize()
            => [.. _items.Select(item => Materialize(item, "completed"))];

        private string Identify(string prefix, int outputIndex)
            => string.Create(CultureInfo.InvariantCulture, $"{prefix}{_suffix}_{outputIndex}");

        private static ResponsesContentPartDto Part(ItemKind kind, string text) => kind is ItemKind.Reasoning ? new ResponsesContentPartDto { Type = "reasoning_text", Text = text }
            : new ResponsesContentPartDto
            {
                Type = "output_text",
                Text = text,

                // Required on an output_text part. `logprobs` is not, and is left off rather than
                // written empty, because the part shape and the event shape disagree about it.
                Annotations = RawJson.EmptyArray,
            };

        private static ResponsesOutputItemDto Materialize(Item item, string status) => item.Kind switch
        {
            ItemKind.FunctionCall => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "function_call",
                Status = status,
                CallId = item.CallId,
                Name = item.Name,
                Arguments = item.Buffer.ToString(),
            },

            ItemKind.Reasoning => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "reasoning",
                Status = status,

                // Required on a reasoning item and empty on purpose: the raw thinking goes in
                // `content`, because calling it a summary would be a claim about text nobody
                // summarised.
                Summary = RawJson.EmptyArray,
                Content = status is "in_progress"
                    ? []
                    : [Part(ItemKind.Reasoning, item.Buffer.ToString())],
            },

            _ => new ResponsesOutputItemDto
            {
                Id = item.Id,
                Type = "message",
                Status = status,
                Role = "assistant",
                Content = status is "in_progress" ? [] : [Part(ItemKind.Message, item.Buffer.ToString())],
            },
        };

        private IEnumerable<ItemEvent> Append(ItemKind kind, string text)
        {
            if (text.Length == 0)
            {
                yield break;
            }

            if (_open < 0 || _items[_open].Kind != kind)
            {
                foreach (var closing in CloseOpen())
                {
                    yield return closing;
                }

                _open = _items.Count;
                var opened = new Item(kind, Identify(kind is ItemKind.Reasoning ? "rs_" : "msg_", _open));

                _items.Add(opened);

                yield return new ItemEvent(
                    ItemEventKind.ItemAdded,
                    _open,
                    0,
                    opened.Id,
                    kind is ItemKind.Reasoning,
                    Item: Materialize(opened, "in_progress"));

                // Opened even for reasoning, which llama.cpp does not do. The Node accumulator
                // subscripts `output.content[content_index]` on a reasoning delta and throws
                // OpenAIError("missing content at index 0") when nothing announced the part.
                yield return new ItemEvent(
                    ItemEventKind.PartAdded,
                    _open,
                    0,
                    opened.Id,
                    kind is ItemKind.Reasoning,
                    Part: Part(kind, string.Empty));
            }

            _items[_open].Buffer.Append(text);

            yield return new ItemEvent(
                ItemEventKind.TextDelta,
                _open,
                0,
                _items[_open].Id,
                kind is ItemKind.Reasoning,
                Text: text);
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

            public StringBuilder Buffer { get; } = new();
        }
    }
}
