// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Allocating sequential Anthropic content block indices and buffering deferred parallel tool calls.</summary>
internal static partial class AnthropicMessagesTranslator
{
    private enum BlockEventKind
    {
        StartText,
        StartThinking,
        StartTool,
        TextDelta,
        ThinkingDelta,
        SignatureDelta,
        InputJsonDelta,
        Stop,
    }

    private readonly record struct BlockEvent(
        BlockEventKind Kind,
        int Index,
        string? Primary = null,
        string? Secondary = null);

    /// <summary>
    /// Allocates content blocks and describes the transitions between them while enforcing
    /// Anthropic's strictly sequential block lifecycle.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Indices come from a counter incremented when a block is actually opened, never from a
    /// calculation over which kinds of block the response turned out to contain. The SDKs use the
    /// index as a direct subscript into the accumulated content array — a server that reserved an
    /// index for a text block it then never emitted crashed the Python SDK with
    /// <c>IndexError</c> at <c>_messages.py:465</c>
    /// (<see href="https://github.com/jundot/omlx/issues/1353">omlx#1353</see>, and
    /// <see href="https://github.com/anthropics/anthropic-sdk-python/issues/1192">#1192</see>).
    /// </para>
    /// <para>
    /// Interleaved parallel tool calls are serialized without losing deltas: the active call
    /// streams incrementally while concurrently started calls buffer their partial JSON until the
    /// active block closes, guaranteeing no delta is ever emitted after <c>content_block_stop</c>.
    /// Streaming instances pass <paramref name="retainContent"/> as <see langword="false"/> so
    /// generated text and thinking history are never retained in memory.
    /// </para>
    /// </remarks>
    private sealed class BlockSequencer(bool retainContent)
    {
        private readonly bool _retainContent = retainContent;
        private readonly List<RetainedBlock>? _retained = retainContent ? [] : null;
        private Dictionary<string, ToolState>? _toolsById;
        private Queue<DeferredEntry>? _deferred;
        private DeferredNonTool? _deferredTail;
        private ActiveKind _activeKind;
        private int _activeIndex = -1;
        private ToolState? _activeTool;
        private RetainedBlock? _activeRetained;
        private int _nextIndex;

        public bool HasToolCalls { get; private set; }

        public void Text(string text, List<BlockEvent>? emit) => Append(ActiveKind.Text, text, emit);

        public void Thinking(string text, List<BlockEvent>? emit) => Append(ActiveKind.Thinking, text, emit);

        public void StartTool(string callId, string toolName, List<BlockEvent>? emit)
        {
            _toolsById ??= new Dictionary<string, ToolState>(StringComparer.Ordinal);
            if (_toolsById.ContainsKey(callId))
            {
                return;
            }

            HasToolCalls = true;

            if (_activeKind is ActiveKind.Text or ActiveKind.Thinking)
            {
                CloseActiveNonTool(emit);
            }

            var tool = new ToolState(callId, toolName);
            _toolsById[callId] = tool;

            if (_activeKind is ActiveKind.Tool)
            {
                _deferred ??= new Queue<DeferredEntry>();
                _deferred.Enqueue(DeferredEntry.ForTool(tool));
                _deferredTail = null;
                return;
            }

            ActivateTool(tool, emit);
        }

        public void ToolArguments(string callId, string fragment, List<BlockEvent>? emit)
        {
            if (fragment.Length == 0
                || _toolsById is null
                || !_toolsById.TryGetValue(callId, out var tool))
            {
                return;
            }

            switch (tool.State)
            {
                case ToolLifecycle.Active:
                    if (_retainContent)
                    {
                        tool.Retained!.Buffer.Append(fragment);
                    }

                    // Forwarded as it arrives. The specification describes these as partial JSON strings
                    // that the client concatenates and parses only at content_block_stop, so a renderer
                    // that waits for the whole document defeats the design.
                    emit?.Add(new BlockEvent(BlockEventKind.InputJsonDelta, tool.Index, fragment));
                    break;

                case ToolLifecycle.Deferred:
                    if (tool.CompletedSignaled)
                    {
                        return;
                    }

                    tool.DeferredBuffer ??= new StringBuilder();
                    tool.DeferredBuffer.Append(fragment);
                    break;
            }
        }

        public void CompleteTool(string callId, List<BlockEvent>? emit)
        {
            if (_toolsById is null || !_toolsById.TryGetValue(callId, out var tool))
            {
                return;
            }

            switch (tool.State)
            {
                case ToolLifecycle.Deferred:
                    tool.CompletedSignaled = true;
                    break;

                case ToolLifecycle.Active:
                    tool.CompletedSignaled = true;
                    CloseActiveTool(emit);
                    PromoteDeferred(emit);
                    break;
            }
        }

        public void CloseAll(List<BlockEvent>? emit)
        {
            if (_activeKind is ActiveKind.Text or ActiveKind.Thinking)
            {
                CloseActiveNonTool(emit);
            }
            else if (_activeKind is ActiveKind.Tool)
            {
                CloseActiveTool(emit);
            }

            _deferredTail = null;
            while (_deferred is { Count: > 0 })
            {
                var entry = _deferred.Dequeue();
                if (entry.Tool is { } nextTool)
                {
                    ActivateTool(nextTool, emit);
                    FlushDeferredBuffer(nextTool, emit);
                    CloseActiveTool(emit);
                }
                else if (entry.NonTool is { } block)
                {
                    OpenNonTool(block.Kind, block.Buffer.ToString(), emit);
                    CloseActiveNonTool(emit);
                }
            }
        }

        public List<AnthropicContentBlockDto> Materialize()
        {
            if (_retained is null)
            {
                return [];
            }

            var result = new List<AnthropicContentBlockDto>(_retained.Count);
            foreach (var block in _retained)
            {
                result.Add(block.Kind switch
                {
                    ActiveKind.Tool => new AnthropicContentBlockDto
                    {
                        Type = "tool_use",
                        Id = block.Id,
                        Name = block.Name,
                        Input = ReadArguments(block.Buffer.ToString()),
                    },
                    ActiveKind.Thinking => new AnthropicContentBlockDto
                    {
                        Type = "thinking",
                        Thinking = block.Buffer.ToString(),
                        Signature = string.Empty,
                    },
                    _ => new AnthropicContentBlockDto { Type = "text", Text = block.Buffer.ToString() },
                });
            }

            return result;
        }

        private void ActivateTool(ToolState tool, List<BlockEvent>? emit)
        {
            tool.State = ToolLifecycle.Active;
            tool.Index = _nextIndex++;
            _activeKind = ActiveKind.Tool;
            _activeIndex = tool.Index;
            _activeTool = tool;

            if (_retainContent)
            {
                var retained = new RetainedBlock(ActiveKind.Tool) { Id = tool.CallId, Name = tool.Name };
                _retained!.Add(retained);
                tool.Retained = retained;
            }

            emit?.Add(new BlockEvent(BlockEventKind.StartTool, tool.Index, tool.CallId, tool.Name));
        }

        private void FlushDeferredBuffer(ToolState tool, List<BlockEvent>? emit)
        {
            if (tool.DeferredBuffer is not { Length: > 0 } buffered)
            {
                return;
            }

            var text = buffered.ToString();
            tool.DeferredBuffer = null;

            if (_retainContent)
            {
                tool.Retained!.Buffer.Append(text);
            }

            emit?.Add(new BlockEvent(BlockEventKind.InputJsonDelta, tool.Index, text));
        }

        private void PromoteDeferred(List<BlockEvent>? emit)
        {
            while (_deferred is { Count: > 0 })
            {
                var entry = _deferred.Dequeue();
                if (_deferred.Count == 0)
                {
                    _deferredTail = null;
                }

                if (entry.Tool is { } nextTool)
                {
                    ActivateTool(nextTool, emit);
                    FlushDeferredBuffer(nextTool, emit);

                    if (!nextTool.CompletedSignaled)
                    {
                        break;
                    }

                    CloseActiveTool(emit);
                }
                else if (entry.NonTool is { } block)
                {
                    OpenNonTool(block.Kind, block.Buffer.ToString(), emit);

                    // Keep the promoted non-tool block open only when it is the tail of the queue
                    // so subsequent deltas of the same kind continue into it without extra blocks.
                    if (_deferred.Count > 0)
                    {
                        CloseActiveNonTool(emit);
                    }
                }
            }
        }

        private void OpenNonTool(ActiveKind kind, string text, List<BlockEvent>? emit)
        {
            _activeIndex = _nextIndex++;
            _activeKind = kind;

            if (_retainContent)
            {
                _activeRetained = new RetainedBlock(kind);
                _activeRetained.Buffer.Append(text);
                _retained!.Add(_activeRetained);
            }

            emit?.Add(new BlockEvent(
                kind is ActiveKind.Thinking ? BlockEventKind.StartThinking : BlockEventKind.StartText,
                _activeIndex));
            emit?.Add(new BlockEvent(
                kind is ActiveKind.Thinking ? BlockEventKind.ThinkingDelta : BlockEventKind.TextDelta,
                _activeIndex,
                text));
        }

        private void CloseActiveNonTool(List<BlockEvent>? emit)
        {
            var closing = _activeIndex;
            var wasThinking = _activeKind is ActiveKind.Thinking;
            _activeKind = ActiveKind.None;
            _activeIndex = -1;
            _activeRetained = null;

            // A signature is required on a thinking block and arrives immediately before its stop.
            // It is empty because it attests that a block came from Anthropic's models, which is
            // not a claim this daemon can make for a local one.
            if (wasThinking)
            {
                emit?.Add(new BlockEvent(BlockEventKind.SignatureDelta, closing));
            }

            emit?.Add(new BlockEvent(BlockEventKind.Stop, closing));
        }

        private void CloseActiveTool(List<BlockEvent>? emit)
        {
            var closing = _activeIndex;
            var tool = _activeTool!;
            tool.State = ToolLifecycle.Closed;
            tool.DeferredBuffer = null;
            _activeTool = null;
            _activeKind = ActiveKind.None;
            _activeIndex = -1;

            emit?.Add(new BlockEvent(BlockEventKind.Stop, closing));
        }

        private void Append(ActiveKind kind, string text, List<BlockEvent>? emit)
        {
            if (text.Length == 0)
            {
                return;
            }

            // Preserve any open incomplete tool call until ToolCallCompleted or terminal drain;
            // defer interleaved text/reasoning so subsequent tool argument fragments are never dropped.
            if (_activeKind is ActiveKind.Tool)
            {
                if (_deferredTail is not null && _deferredTail.Kind == kind)
                {
                    _deferredTail.Buffer.Append(text);
                }
                else
                {
                    var deferred = new DeferredNonTool(kind, text);
                    _deferred ??= new Queue<DeferredEntry>();
                    _deferred.Enqueue(DeferredEntry.ForNonTool(deferred));
                    _deferredTail = deferred;
                }

                return;
            }

            if (_activeKind != kind)
            {
                if (_activeKind is ActiveKind.Text or ActiveKind.Thinking)
                {
                    CloseActiveNonTool(emit);
                }

                OpenNonTool(kind, text, emit);
                return;
            }

            if (_retainContent)
            {
                _activeRetained!.Buffer.Append(text);
            }

            emit?.Add(new BlockEvent(
                kind is ActiveKind.Thinking ? BlockEventKind.ThinkingDelta : BlockEventKind.TextDelta,
                _activeIndex,
                text));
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
                    ? JsonShape.ToCompactRawJson(document.RootElement)
                    : RawJson.EmptyObject;
            }
            catch (JsonException)
            {
                return RawJson.EmptyObject;
            }
        }

        private enum ActiveKind
        {
            None,
            Text,
            Thinking,
            Tool,
        }

        private enum ToolLifecycle
        {
            Deferred,
            Active,
            Closed,
        }

        private readonly record struct DeferredEntry(ToolState? Tool, DeferredNonTool? NonTool)
        {
            public static DeferredEntry ForTool(ToolState tool) => new(tool, null);

            public static DeferredEntry ForNonTool(DeferredNonTool block) => new(null, block);
        }

        private sealed class DeferredNonTool(ActiveKind kind, string initialText)
        {
            public ActiveKind Kind { get; } = kind;

            public StringBuilder Buffer { get; } = new(initialText);
        }

        private sealed class ToolState(string callId, string name)
        {
            public string CallId { get; } = callId;

            public string Name { get; } = name;

            public ToolLifecycle State { get; set; } = ToolLifecycle.Deferred;

            public bool CompletedSignaled { get; set; }

            public int Index { get; set; } = -1;

            public StringBuilder? DeferredBuffer { get; set; }

            public RetainedBlock? Retained { get; set; }
        }

        private sealed class RetainedBlock(ActiveKind kind)
        {
            public ActiveKind Kind { get; } = kind;

            public string? Id { get; init; }

            public string? Name { get; init; }

            public StringBuilder Buffer { get; } = new();
        }
    }
}
