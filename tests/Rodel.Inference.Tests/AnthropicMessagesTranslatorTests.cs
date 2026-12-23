// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;
using System.IO.Pipelines;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the exact bytes an Anthropic client receives.
/// </summary>
/// <remarks>
/// Every assertion is on the literal frame text. The two upstream implementations this project read
/// both pass their own tests while disagreeing with the specification, because their tests assert
/// that a field is present rather than what it says.
/// </remarks>
[TestClass]
public sealed class AnthropicMessagesTranslatorTests
{
    private const string Id = "msg_test";
    private const string Model = "qwen3:0.6b";

    // ---- Framing -------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_FramesEveryEventWithItsNameAndMatchingType()
    {
        // The specification: "Each event uses an SSE event name (for example, event: message_stop),
        // and includes the matching event type in its data."
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        foreach (var frame in frames)
        {
            Assert.StartsWith("event: ", frame);
            Assert.EndsWith("\n\n", frame);

            var name = frame["event: ".Length..frame.IndexOf('\n', StringComparison.Ordinal)];
            StringAssert.Contains(frame, $"\ndata: {{\"type\":\"{name}\"");
        }
    }

    [TestMethod]
    public async Task ToStream_FollowsTheDocumentedEventOrder()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("Hello"),
            new InferenceEvent.TextDelta("!"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(25, 15)),
        ]);

        CollectionAssert.AreEqual(
            new[]
            {
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            },
            Names(frames));
    }

    [TestMethod]
    public async Task ToStream_AlwaysEndsWithMessageStop()
    {
        // Every SDK settles its accumulated message on this event. Without it the client waits until
        // its own timeout and cannot tell a finished response from a dropped connection.
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        Assert.AreEqual("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n", frames[^1]);
    }

    [TestMethod]
    public async Task ToStream_OpensWithAnEmptyMessage()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        Assert.AreEqual(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_test\","
                + "\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"qwen3:0.6b\","
                + "\"stop_reason\":null,\"stop_sequence\":null,"
                + "\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n",
            frames[0]);
    }

    [TestMethod]
    public async Task ToStream_EmitsOneDeltaPerTextDelta()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("He"),
            new InferenceEvent.TextDelta("llo"),
        ]);

        Assert.AreEqual(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                + "\"delta\":{\"type\":\"text_delta\",\"text\":\"He\"}}\n\n",
            frames[2]);

        Assert.AreEqual(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                + "\"delta\":{\"type\":\"text_delta\",\"text\":\"llo\"}}\n\n",
            frames[3]);
    }

    [TestMethod]
    public async Task ToStream_WritesNonAsciiTextVerbatim()
    {
        // The default encoder escapes every non-ASCII character as \uXXXX, which roughly triples a
        // Chinese token stream and writes \u0022 where the specification writes \".
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("你好")]);

        StringAssert.Contains(frames[2], "\"text\":\"你好\"");
    }

    // ---- Content block indices -----------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_NumbersContentBlocksConsecutivelyFromZero()
    {
        // The SDKs use index as a direct subscript into the accumulated content array. A server that
        // reserved an index for a block it then never emitted crashed the Python SDK with IndexError
        // at _messages.py:465 — jundot/omlx#1353, anthropics/anthropic-sdk-python#1192.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ReasoningDelta("thinking"),
            new InferenceEvent.TextDelta("answer"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, Indices(frames, "content_block_start"));
        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, Indices(frames, "content_block_stop"));
    }

    [TestMethod]
    public async Task ToStream_DoesNotReserveAnIndexForABlockItNeverEmits()
    {
        // Thinking straight to a tool call, with no text in between. llama.cpp derives the tool
        // block's index from whether a text block exists, so the arithmetic has to be right in two
        // places; a counter incremented on open cannot get this wrong.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ReasoningDelta("thinking"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1 }, Indices(frames, "content_block_start"));
    }

    [TestMethod]
    public async Task ToStream_NumbersParallelToolCallsConsecutively()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":1}"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":2}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1 }, Indices(frames, "content_block_start"));
        CollectionAssert.AreEqual(new[] { 0, 1 }, Indices(frames, "content_block_stop"));
    }

    [TestMethod]
    public async Task ToStream_ClosesABlockBeforeOpeningTheNext()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("answer"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(
            new[]
            {
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_stop",
                "message_delta",
                "message_stop",
            },
            Names(frames));
    }

    [TestMethod]
    public async Task ToStream_ReturnsToATextBlockWithANewIndex()
    {
        // Anthropic's content is a sequence of blocks, so text after a tool call is a new block
        // rather than a continuation of the first one.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("before"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.TextDelta("after"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, Indices(frames, "content_block_start"));
    }

    // ---- Tool use ------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_OpensAToolBlockWithAnEmptyInputObject()
    {
        // "input": {} is required by the specification's ToolUseBlock and is what the SDKs merge
        // the fragments into. llama.cpp omits the key entirely.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("toolu_01", 0, "get_weather"),
        ]);

        Assert.AreEqual(
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,"
                + "\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\","
                + "\"input\":{}}}\n\n",
            frames[1]);
    }

    [TestMethod]
    public async Task ToStream_ForwardsToolArgumentsAsFragments()
    {
        // Partial JSON strings the client concatenates, not one complete document. Buffering the
        // whole call and emitting it once is the shape that breaks incremental clients.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("toolu_01", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "{\"location\": \"San Fra"),
            new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "ncisco\"}"),
        ]);

        Assert.AreEqual(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                + "\"delta\":{\"type\":\"input_json_delta\","
                + "\"partial_json\":\"{\\\"location\\\": \\\"San Fra\"}}\n\n",
            frames[2]);

        StringAssert.Contains(frames[3], "\"partial_json\":\"ncisco\\\"}\"");
    }

    [TestMethod]
    public async Task ToStream_AttributesArgumentsToTheCallThatOwnsThem()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":2}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        var arguments = frames.Single(frame => frame.Contains("input_json_delta", StringComparison.Ordinal));

        StringAssert.Contains(arguments, "\"index\":1");
        StringAssert.Contains(arguments, "\"partial_json\":\"{\\\"b\\\":2}\"");
    }

    // ---- Thinking ------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_SendsASignatureDeltaBeforeClosingAThinkingBlock()
    {
        // Required by the specification, and the SDKs' ThinkingBlock types carry signature as a
        // required member. It is empty because a signature attests the block came from Anthropic's
        // models, which is not a claim a local model can make.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ReasoningDelta("because"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        Assert.AreEqual(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                + "\"delta\":{\"type\":\"signature_delta\",\"signature\":\"\"}}\n\n",
            frames[^4]);

        StringAssert.Contains(frames[^3], "\"type\":\"content_block_stop\"");
    }

    [TestMethod]
    public async Task ToStream_OpensAThinkingBlockWithAThinkingDelta()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.ReasoningDelta("because")]);

        StringAssert.Contains(frames[1], "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}");
        StringAssert.Contains(frames[2], "\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"because\"}");
    }

    // ---- Stop reasons --------------------------------------------------------------------------

    [TestMethod]
    [DataRow(InferenceFinishReason.Stop, "\"stop_reason\":\"end_turn\"")]
    [DataRow(InferenceFinishReason.Length, "\"stop_reason\":\"max_tokens\"")]
    [DataRow(InferenceFinishReason.ToolCalls, "\"stop_reason\":\"tool_use\"")]
    [DataRow(InferenceFinishReason.Cancelled, "\"stop_reason\":null")]
    public async Task ToStream_MapsEveryFinishReason(InferenceFinishReason reason, string expected)
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.Completed(reason, null)]);

        StringAssert.Contains(frames[^2], expected);
    }

    [TestMethod]
    [DataRow(InferenceFinishReason.Stop)]
    [DataRow(InferenceFinishReason.Length)]
    [DataRow(InferenceFinishReason.ToolCalls)]
    [DataRow(InferenceFinishReason.Cancelled)]
    public async Task ToStream_ReportsToolUseWheneverTheTurnCalledATool(InferenceFinishReason reason)
    {
        // Clients dispatch their agent loop on this exact string. A proxy that reported end_turn for
        // a turn holding a tool_use block made SDK consumers drop the call — maximhq/bifrost#4065.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{}"),
            new InferenceEvent.Completed(reason, null),
        ]);

        StringAssert.Contains(frames[^2], "\"stop_reason\":\"tool_use\"");
    }

    [TestMethod]
    [DataRow(InferenceFinishReason.Stop)]
    [DataRow(InferenceFinishReason.Length)]
    [DataRow(InferenceFinishReason.ToolCalls)]
    [DataRow(InferenceFinishReason.Cancelled)]
    public async Task ToStream_NeverClaimsAStopSequenceFired(InferenceFinishReason reason)
    {
        // The worker's OpenAI surface reports one finish reason for an end-of-sequence token and for
        // a matched stop string alike, and removes the matched string from the output, so this
        // daemon cannot know one fired. ollama emits stop_sequence for anything it does not
        // recognise, including a closed connection, which tells a client something that did not
        // happen; the field is always present and always null here instead.
        var frames = await StreamAsync([Started(), new InferenceEvent.Completed(reason, null)]);

        StringAssert.Contains(frames[^2], "\"stop_sequence\":null");
        Assert.DoesNotContain("\"stop_reason\":\"stop_sequence\"", frames[^2]);
    }

    [TestMethod]
    public async Task ToStream_ReportsCumulativeUsageInMessageDelta()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(25, 15)),
        ]);

        Assert.AreEqual(
            "event: message_delta\ndata: {\"type\":\"message_delta\","
                + "\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},"
                + "\"usage\":{\"input_tokens\":25,\"output_tokens\":15}}\n\n",
            frames[^2]);
    }

    [TestMethod]
    public async Task ToStream_ClosesAStreamThatEndedWithoutATerminalEvent()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        CollectionAssert.AreEqual(
            new[]
            {
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            },
            Names(frames));
    }

    // ---- Errors --------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_RendersAMidStreamFailureAsAnErrorEvent()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "The worker died.")),
        ]);

        Assert.AreEqual(
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\","
                + "\"message\":\"The worker died.\"}}\n\n",
            frames[^1]);
    }

    [TestMethod]
    public async Task ToStream_TreatsTheErrorEventAsTerminal()
    {
        // Unlike the OpenAI surface there is no marker to send afterwards: the specification makes
        // the error event itself the end of the stream, and the SDKs raise on it.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.Internal, "Broken.")),
        ]);

        Assert.DoesNotContain("message_stop", Names(frames));
    }

    [TestMethod]
    public void Envelope_KeepsTheWorkersOwnExplanation()
    {
        // "Worker returned 500" while the worker had already said what was wrong is the answer
        // being thrown away one layer before the caller.
        var envelope = AnthropicError.Envelope(new InferenceError(
            InferenceErrorKind.Internal,
            "The worker rejected the request.",
            "the current context does not support logits"));

        StringAssert.Contains(envelope.Error.Message, "the current context does not support logits");
    }

    [TestMethod]
    [DataRow(InferenceErrorKind.InvalidRequest, 400, "invalid_request_error")]
    [DataRow(InferenceErrorKind.Unauthorized, 401, "authentication_error")]
    [DataRow(InferenceErrorKind.ModelNotFound, 404, "not_found_error")]
    [DataRow(InferenceErrorKind.ModelLoadFailed, 529, "overloaded_error")]
    [DataRow(InferenceErrorKind.Overloaded, 529, "overloaded_error")]
    [DataRow(InferenceErrorKind.WorkerCrashed, 500, "api_error")]
    [DataRow(InferenceErrorKind.Internal, 500, "api_error")]
    public void Error_MapsEveryKindOntoTheDocumentedVocabulary(
        InferenceErrorKind kind,
        int status,
        string type)
    {
        // Taken from the published error reference. 529 rather than 503 for a load failure: it is
        // the status assigned to "temporarily overloaded" and the one the SDKs retry.
        Assert.AreEqual(status, AnthropicError.StatusOf(kind));
        Assert.AreEqual(
            type,
            AnthropicError.Envelope(new InferenceError(kind, "message")).Error.Type);
    }

    // ---- Cancellation --------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_StopsProducingFramesWhenTheCallerDisconnects()
    {
        using var cancellation = new CancellationTokenSource();
        var frames = new List<string>();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var frame in AnthropicMessagesTranslator.ToStream(
                Endless(cancellation),
                Id,
                Model,
                cancellation.Token).ConfigureAwait(false))
            {
                frames.Add(frame);
            }
        });

        Assert.IsLessThan(8, frames.Count);
        Assert.DoesNotContain("message_stop", Names([.. frames]));
    }

    // ---- The complete message ------------------------------------------------------------------

    [TestMethod]
    public void ToMessage_ProducesTheDocumentedShape()
    {
        var (message, error) = AnthropicMessagesTranslator.ToMessage(
            [
                Started(),
                new InferenceEvent.TextDelta("Hello"),
                new InferenceEvent.TextDelta("!"),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(25, 15)),
            ],
            Id,
            Model);

        Assert.IsNull(error);
        Assert.AreEqual(
            "{\"id\":\"msg_test\",\"type\":\"message\",\"role\":\"assistant\","
                + "\"content\":[{\"type\":\"text\",\"text\":\"Hello!\"}],\"model\":\"qwen3:0.6b\","
                + "\"stop_reason\":\"end_turn\",\"stop_sequence\":null,"
                + "\"usage\":{\"input_tokens\":25,\"output_tokens\":15}}",
            JsonSerializer.Serialize(message!, AnthropicJson.Message));
    }

    [TestMethod]
    public void ToMessage_ParsesToolArgumentsIntoAnObject()
    {
        // The deltas are partial JSON strings; the final block's input is always an object.
        var (message, _) = AnthropicMessagesTranslator.ToMessage(
            [
                Started(),
                new InferenceEvent.ToolCallStarted("toolu_01", 0, "get_weather"),
                new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "{\"location\":"),
                new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "\"SF\"}"),
                new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
            ],
            Id,
            Model);

        StringAssert.Contains(
            JsonSerializer.Serialize(message!, AnthropicJson.Message),
            "{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\","
                + "\"input\":{\"location\":\"SF\"}}");
    }

    [TestMethod]
    public void ToMessage_FallsBackToAnEmptyObjectForAToolThatTookNoArguments()
    {
        var (message, _) = AnthropicMessagesTranslator.ToMessage(
            [
                Started(),
                new InferenceEvent.ToolCallStarted("toolu_01", 0, "now"),
                new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
            ],
            Id,
            Model);

        StringAssert.Contains(JsonSerializer.Serialize(message!, AnthropicJson.Message), "\"input\":{}");
    }

    [TestMethod]
    public void ToMessage_OrdersBlocksExactlyAsTheStreamNumberedThem()
    {
        // The specification says a streamed block's index "corresponds to its index in the final
        // Message content array". Two algorithms producing the two shapes is how they diverge, so
        // both are driven from one sequencer and this asserts they agree.
        var events = new InferenceEvent[]
        {
            Started(),
            new InferenceEvent.ReasoningDelta("thinking"),
            new InferenceEvent.TextDelta("answer"),
            new InferenceEvent.ToolCallStarted("toolu_01", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        };

        var (message, _) = AnthropicMessagesTranslator.ToMessage(events, Id, Model);

        CollectionAssert.AreEqual(
            new[] { "thinking", "text", "tool_use" },
            message!.Content.ConvertAll(block => block.Type));
    }

    [TestMethod]
    public async Task ToMessage_AgreesWithTheStreamAboutBlockIndices()
    {
        var events = new InferenceEvent[]
        {
            Started(),
            new InferenceEvent.TextDelta("before"),
            new InferenceEvent.ToolCallStarted("toolu_01", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("toolu_01", "{}"),
            new InferenceEvent.TextDelta("after"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        };

        var streamed = Indices(await StreamAsync(events), "content_block_start");
        var (message, _) = AnthropicMessagesTranslator.ToMessage(events, Id, Model);

        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, streamed);
        Assert.AreEqual(3, message!.Content.Count);
    }

    [TestMethod]
    public void ToMessage_ReturnsTheFailureThatEndedTheStream()
    {
        var (message, error) = AnthropicMessagesTranslator.ToMessage(
            [
                Started(),
                new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.ModelLoadFailed, "No room.")),
            ],
            Id,
            Model);

        Assert.IsNull(message);
        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, error!.Kind);
    }

    // ---- Reading a request ---------------------------------------------------------------------

    [TestMethod]
    public void ToInferenceRequest_RequiresMaxTokens()
    {
        // Required by the specification and typed as required by every official SDK. Substituting a
        // default, as llama.cpp does, silently caps a response at a budget nobody chose.
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(
            Simple(body => body.MaxTokens = null));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "'max_tokens' is required");
    }

    [TestMethod]
    public void ToInferenceRequest_RequiresMessages()
    {
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(
            Simple(body => body.Messages = []));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "'messages' is required");
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsSystemAsAString()
    {
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(
            Simple(body => body.System = Json("\"You are terse.\"")));

        Assert.AreEqual(ChatRole.System, request!.Messages[0].Role);
        Assert.AreEqual("You are terse.", Text(request.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsSystemAsBlocks()
    {
        // Clients send both forms, and the array form is what a client using cache_control sends.
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(
            Simple(body => body.System = Json(
                "[{\"type\":\"text\",\"text\":\"You are \"},{\"type\":\"text\",\"text\":\"terse.\"}]")));

        Assert.AreEqual(ChatRole.System, request!.Messages[0].Role);
        Assert.AreEqual("You are terse.", Text(request.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesASystemRoleInMessages()
    {
        // There is no system role in this API, and the SDKs declined to add one
        // (anthropics/anthropic-sdk-python#382). Saying so beats accepting it and ignoring it.
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(
            Simple(body => body.Messages![0].Role = "system"));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "top-level 'system' field");
    }

    [TestMethod]
    public void ToInferenceRequest_CarriesAnAssistantTurnsOwnToolCalls()
    {
        // A client replays both halves of a tool exchange. Dropping the half that says what was
        // called stops every tool conversation after the first call.
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message("user", "\"What is the weather?\""),
                Message(
                    "assistant",
                    "[{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\","
                        + "\"input\":{\"location\":\"SF\"}}]"),
                Message(
                    "user",
                    "[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_01\",\"content\":\"18C\"}]"),
            ]));

        var assistant = request!.Messages[1];
        Assert.AreEqual(ChatRole.Assistant, assistant.Role);
        Assert.AreEqual("toolu_01", assistant.ToolCalls![0].Id);
        Assert.AreEqual("get_weather", assistant.ToolCalls[0].ToolName);
        Assert.AreEqual("{\"location\":\"SF\"}", assistant.ToolCalls[0].ArgumentsJson);

        var result = request.Messages[2];
        Assert.AreEqual(ChatRole.Tool, result.Role);
        Assert.AreEqual("toolu_01", result.ToolCallId);
        Assert.AreEqual("18C", Text(result));
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsAToolResultWithBlockContent()
    {
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "user",
                    "[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_01\",\"content\":"
                        + "[{\"type\":\"text\",\"text\":\"18C\"}]}]"),
            ]));

        Assert.AreEqual("18C", Text(request!.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_KeepsAToolResultAdjacentToTheCallItAnswers()
    {
        // A user turn carrying both a result and text has to put the result first, or the pair is
        // separated. llama.cpp appends results after the text of the same turn.
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "user",
                    "[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_01\",\"content\":\"18C\"},"
                        + "{\"type\":\"text\",\"text\":\"and now?\"}]"),
            ]));

        Assert.AreEqual(ChatRole.Tool, request!.Messages[0].Role);
        Assert.AreEqual(ChatRole.User, request.Messages[1].Role);
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsAThinkingBlockInHistory()
    {
        // Replayed reasoning belongs to the assistant turn, separate from its visible answer.
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "assistant",
                    "[{\"type\":\"thinking\",\"thinking\":\"hmm\",\"signature\":\"\"},"
                        + "{\"type\":\"text\",\"text\":\"Yes.\"}]"),
            ]));

        Assert.IsNull(rejection);
        Assert.AreEqual("Yes.", Text(request!.Messages[0]));
        Assert.AreEqual("hmm", request.Messages[0].ReasoningContent);
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsABase64ImageBlock()
    {
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "user",
                    "[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\","
                        + "\"data\":\"AAEC\"}}]"),
            ]));

        Assert.IsNull(rejection);
        var image = request!.Messages[0].Content.OfType<ContentPart.Image>().Single();
        Assert.AreEqual("image/png", image.MediaType);
        CollectionAssert.AreEqual(new byte[] { 0x00, 0x01, 0x02 }, image.Data.ToArray());
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAUrlImageSourceRatherThanFetchingIt()
    {
        // Fetching would make this machine issue a request the caller chose, which is the SSRF
        // vLLM shipped as GHSA-3f6c-7fw2-ppm4. Upstream's own server does fetch it and offers no
        // switch, so refusing here is what keeps the worker from being handed the URL.
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "user",
                    "[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://example.com/a.png\"}}]"),
            ]));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "not fetched by this server");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAnUnsupportedImageMediaType()
    {
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages =
            [
                Message(
                    "user",
                    "[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/bmp\","
                        + "\"data\":\"AAEC\"}}]"),
            ]));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "image/bmp");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAContentBlockItCannotServe()
    {
        // Still refused, and still for the reason images were: a block accepted and dropped is a
        // question answered without the thing it was about.
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Messages = [Message("user", "[{\"type\":\"document\",\"source\":{}}]")]));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "'document' content blocks are not supported");
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsToolsFromInputSchema()
    {
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Tools =
            [
                new AnthropicToolDto
                {
                    Name = "get_weather",
                    Description = "Get the weather.",
                    InputSchema = Json("{\"type\":\"object\",\"properties\":{}}"),
                },
            ]));

        Assert.AreEqual("get_weather", request!.Tools![0].Name);
        Assert.AreEqual("Get the weather.", request.Tools[0].Description);
        Assert.AreEqual("{\"type\":\"object\",\"properties\":{}}", request.Tools[0].ParametersSchema);
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAToolWithNoInputSchema()
    {
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Tools = [new AnthropicToolDto { Name = "get_weather" }]));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "needs an 'input_schema' object");
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsToolChoiceAuto()
    {
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "auto" }));

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
    }

    [TestMethod]
    public void ToInferenceRequest_HonoursSupportedToolChoicesAndRejectsInvalidOnes()
    {
        var tool = new AnthropicToolDto
        {
            Name = "get_weather",
            InputSchema = JsonDocument.Parse("{\"type\":\"object\"}").RootElement,
        };

        var (noneReq, noneErr) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Tools = [tool];
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "none" };
        }));
        Assert.IsNull(noneErr);
        Assert.IsNull(noneReq!.Tools);
        Assert.IsInstanceOfType<ToolChoice.None>(noneReq.ToolChoice);

        var (anyReq, anyErr) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Tools = [tool];
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "any" };
        }));
        Assert.IsNull(anyErr);
        Assert.IsInstanceOfType<ToolChoice.Required>(anyReq!.ToolChoice);

        var (namedReq, namedErr) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Tools = [tool];
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "tool", Name = "get_weather" };
        }));
        Assert.IsNull(namedErr);
        Assert.AreEqual(new ToolChoice.Named("get_weather"), namedReq!.ToolChoice);

        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "any" })).Rejection);
        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "tool", Name = "missing" })).Rejection);
        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.ToolChoice = new AnthropicToolChoiceDto { Type = string.Empty })).Rejection);
        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Tools = [tool, tool];
            body.ToolChoice = new AnthropicToolChoiceDto { Type = "any" };
        })).Rejection);
        StringAssert.Contains(
            AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
                body.ToolChoice = new AnthropicToolChoiceDto { Type = "bogus" })).Rejection!,
            "'tool_choice' of type 'bogus' is not supported");
    }

    [TestMethod]
    public void ToInferenceRequest_TranslatesThinkingAndOutputEffort()
    {
        var (enabled, enabledErr) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Thinking = new AnthropicThinkingDto { Type = "enabled", BudgetTokens = 2048 };
            body.OutputConfig = new AnthropicOutputConfigDto { Effort = "high" };
        }));
        Assert.IsNull(enabledErr);
        Assert.AreEqual(2048, enabled!.Sampling!.ReasoningBudgetTokens);
        Assert.AreEqual("high", enabled.Sampling.ReasoningEffort);

        var (disabled, disabledErr) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Thinking = new AnthropicThinkingDto { Type = "disabled" }));
        Assert.IsNull(disabledErr);
        Assert.AreEqual("none", disabled!.Sampling!.ReasoningEffort);
        Assert.AreEqual(0, disabled.Sampling.ReasoningBudgetTokens);

        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
            body.Thinking = new AnthropicThinkingDto { Type = "enabled", BudgetTokens = 0 })).Rejection);
        Assert.IsNotNull(AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Thinking = new AnthropicThinkingDto { Type = "disabled" };
            body.OutputConfig = new AnthropicOutputConfigDto { Effort = "high" };
        })).Rejection);
    }

    [TestMethod]
    public void ToInferenceRequest_CarriesSamplingParameters()
    {
        var (request, _) = AnthropicMessagesTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Temperature = 0.4f;
            body.TopP = 0.8f;
            body.TopK = 20;
            body.MaxTokens = 512;
            body.StopSequences = ["END"];
        }));

        Assert.AreEqual(0.4f, request!.Sampling!.Temperature);
        Assert.AreEqual(0.8f, request.Sampling.TopP);
        Assert.AreEqual(20, request.Sampling.TopK);
        Assert.AreEqual(512, request.Sampling.MaxTokens);
        Assert.AreEqual("END", request.Sampling.StopSequences[0]);
    }

    // ---- Interleaved parallel tool calls, malformed shapes, UTF-8 SSE & non-retention ----------

    [TestMethod]
    public async Task ToStream_SerializesInterleavedParallelToolCallsWithoutDeltasAfterBlockStop()
    {
        // Active call_a streams incrementally while interleaved call_b is buffered until call_a
        // closes, then call_b is promoted and continues streaming incrementally; stray late deltas
        // after ToolCallCompleted are ignored in both streaming and non-streaming shapes.
        InferenceEvent[] interleaved =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "1}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "STRAY"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "2}"),
            new InferenceEvent.ToolCallCompleted("call_b"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertSequentialAnthropicBlocksMatchNonStreamingAsync(
            interleaved,
            expectedCallArgs: [("call_a", "{\"a\":1}"), ("call_b", "{\"b\":2}")]).ConfigureAwait(false);

        // Out-of-order completion: call_b completes while still deferred behind active call_a.
        InferenceEvent[] outOfOrder =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":2}"),
            new InferenceEvent.ToolCallCompleted("call_b"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "STRAY"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":1}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertSequentialAnthropicBlocksMatchNonStreamingAsync(
            outOfOrder,
            expectedCallArgs: [("call_a", "{\"a\":1}"), ("call_b", "{\"b\":2}")]).ConfigureAwait(false);

        // Interleaved without ToolCallCompleted events at all (terminal drain).
        InferenceEvent[] noToolComplete =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "2}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "1}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertSequentialAnthropicBlocksMatchNonStreamingAsync(
            noToolComplete,
            expectedCallArgs: [("call_a", "{\"a\":1}"), ("call_b", "{\"b\":2}")]).ConfigureAwait(false);
    }

    [TestMethod]
    public async Task InterleavedTextAndReasoningDuringOpenToolCall_PreservesArgumentsInStreamPipeWriterAndMessage()
    {
        // TextDelta arriving between ToolCallArgumentsDelta fragments must NOT close the open tool
        // call or drop subsequent argument fragments; both streaming paths and ToMessage agree.
        InferenceEvent[] interleavedText =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "calc"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"x\":"),
            new InferenceEvent.TextDelta("between"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "42}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertInterleavedScriptMatchesAllTransportsAsync(
            interleavedText,
            [
                ("tool_use", "call_a", "{\"x\":42}"),
                ("text", null, "between"),
            ]).ConfigureAwait(false);

        // ReasoningDelta arriving between ToolCallArgumentsDelta fragments preserves complete tool JSON
        // and emits thinking block with signature_delta before stop once the tool call completes.
        InferenceEvent[] interleavedReasoning =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "calc"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"x\":"),
            new InferenceEvent.ReasoningDelta("thinking mid-call"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "42}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertInterleavedScriptMatchesAllTransportsAsync(
            interleavedReasoning,
            [
                ("tool_use", "call_a", "{\"x\":42}"),
                ("thinking", null, "thinking mid-call"),
            ]).ConfigureAwait(false);

        // Parallel open tool calls with interleaved text and reasoning preserve all blocks sequentially.
        InferenceEvent[] parallelWithMixed =
        [
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":"),
            new InferenceEvent.TextDelta("mid-1"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":"),
            new InferenceEvent.ReasoningDelta("thought"),
            new InferenceEvent.TextDelta("mid-2"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "1}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "2}"),
            new InferenceEvent.ToolCallCompleted("call_b"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertInterleavedScriptMatchesAllTransportsAsync(
            parallelWithMixed,
            [
                ("tool_use", "call_a", "{\"a\":1}"),
                ("text", null, "mid-1"),
                ("tool_use", "call_b", "{\"b\":2}"),
                ("thinking", null, "thought"),
                ("text", null, "mid-2"),
            ]).ConfigureAwait(false);
    }

    private static async Task AssertInterleavedScriptMatchesAllTransportsAsync(
        InferenceEvent[] script,
        (string Type, string? CallId, string ExpectedContent)[] expectedBlocks)
    {
        var frames = await StreamAsync(script).ConfigureAwait(false);

        // PipeWriter WriteStreamAsync must match ToStream byte-for-byte.
        using var ms = new MemoryStream();
        var pipeWriter = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await AnthropicMessagesTranslator.WriteStreamAsync(Script(script), pipeWriter, Id, Model)
            .ConfigureAwait(false);
        await pipeWriter.CompleteAsync().ConfigureAwait(false);
        Assert.AreEqual(string.Concat(frames), Encoding.UTF8.GetString(ms.ToArray()));

        var (message, error) = AnthropicMessagesTranslator.ToMessage(script, Id, Model);
        Assert.IsNull(error);
        Assert.IsNotNull(message);

        // Validate strict sequential block lifecycle across streamed frames with zero post-close deltas.
        var openIndex = -1;
        var nextExpectedIndex = 0;
        var closedIndices = new HashSet<int>();
        var blockTypes = new Dictionary<int, string>();
        var blockIds = new Dictionary<int, string?>();
        var blockPayloads = new Dictionary<int, StringBuilder>();
        var signatureSeen = new HashSet<int>();

        foreach (var frame in frames)
        {
            var dataIndex = frame.IndexOf("data: ", StringComparison.Ordinal);
            using var doc = JsonDocument.Parse(frame[(dataIndex + 6)..]);
            var root = doc.RootElement;
            var type = root.GetProperty("type").GetString();

            switch (type)
            {
                case "content_block_start":
                    Assert.AreEqual(-1, openIndex, "Opened a second content block before closing the active one.");
                    var startIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(nextExpectedIndex++, startIndex);
                    openIndex = startIndex;
                    var block = root.GetProperty("content_block");
                    var blockType = block.GetProperty("type").GetString()!;
                    blockTypes[startIndex] = blockType;
                    blockIds[startIndex] = blockType == "tool_use" ? block.GetProperty("id").GetString() : null;
                    blockPayloads[startIndex] = new StringBuilder();
                    break;

                case "content_block_delta":
                    var deltaIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(openIndex, deltaIndex, $"Delta for block {deltaIndex} emitted while open block is {openIndex}.");
                    Assert.IsFalse(closedIndices.Contains(deltaIndex), $"Delta emitted after stop for block {deltaIndex}.");
                    var delta = root.GetProperty("delta");
                    switch (delta.GetProperty("type").GetString())
                    {
                        case "input_json_delta":
                            blockPayloads[deltaIndex].Append(delta.GetProperty("partial_json").GetString());
                            break;
                        case "text_delta":
                            blockPayloads[deltaIndex].Append(delta.GetProperty("text").GetString());
                            break;
                        case "thinking_delta":
                            blockPayloads[deltaIndex].Append(delta.GetProperty("thinking").GetString());
                            break;
                        case "signature_delta":
                            signatureSeen.Add(deltaIndex);
                            break;
                    }

                    break;

                case "content_block_stop":
                    var stopIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(openIndex, stopIndex);
                    if (blockTypes[stopIndex] == "thinking")
                    {
                        Assert.IsTrue(signatureSeen.Contains(stopIndex), "thinking block must emit signature_delta before stop.");
                    }

                    closedIndices.Add(stopIndex);
                    openIndex = -1;
                    break;
            }
        }

        Assert.AreEqual(-1, openIndex, "Stream ended with an unclosed content block.");
        Assert.AreEqual(expectedBlocks.Length, nextExpectedIndex);
        Assert.AreEqual(expectedBlocks.Length, message.Content.Count);

        for (var i = 0; i < expectedBlocks.Length; i++)
        {
            var expected = expectedBlocks[i];
            Assert.AreEqual(expected.Type, blockTypes[i]);
            Assert.AreEqual(expected.CallId, blockIds[i]);
            Assert.AreEqual(expected.ExpectedContent, blockPayloads[i].ToString());

            var dto = message.Content[i];
            Assert.AreEqual(expected.Type, dto.Type);
            if (expected.Type == "tool_use")
            {
                Assert.AreEqual(expected.CallId, dto.Id);
                Assert.AreEqual(expected.ExpectedContent, dto.Input!.Json);
            }
            else if (expected.Type == "thinking")
            {
                Assert.AreEqual(expected.ExpectedContent, dto.Thinking);
            }
            else
            {
                Assert.AreEqual(expected.ExpectedContent, dto.Text);
            }
        }
    }

    [TestMethod]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[null]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[null]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"stop_sequences":[null]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"system":[null],"messages":[{"role":"user","content":"hi"}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"system":[{"type":123}],"messages":[{"role":"user","content":"hi"}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"system":[{"type":"text","text":123}],"messages":[{"role":"user","content":"hi"}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[null]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[123]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":123}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":123}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":123}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":123}}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":123,"data":"AA=="}}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":123,"name":"f","input":{}}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":123,"content":"ok"}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[123]}]}]}""")]
    [DataRow("""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":123}]}]}]}""")]
    public void ToInferenceRequest_RejectsWronglyTypedJsonShapesWithoutThrowing(string json)
    {
        var dto = JsonSerializer.Deserialize(json, AnthropicJson.Request)!;
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(dto);

        Assert.IsNull(request);
        Assert.IsFalse(string.IsNullOrWhiteSpace(rejection));
    }

    [TestMethod]
    public async Task WriteStreamAsync_MatchesToStreamByteForByteDoesNotRetainTextAndMeetsBudget()
    {
        InferenceEvent[] richScript =
        [
            Started(),
            new InferenceEvent.ReasoningDelta("思考"),
            new InferenceEvent.TextDelta("Hello 你好"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":2}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":1}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, new InferenceUsage(25, 15)),
        ];

        var expectedText = string.Concat(await StreamAsync(richScript).ConfigureAwait(false));
        using var ms = new MemoryStream();
        var pipeWriter = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await AnthropicMessagesTranslator.WriteStreamAsync(Script(richScript), pipeWriter, Id, Model)
            .ConfigureAwait(false);
        await pipeWriter.CompleteAsync().ConfigureAwait(false);
        Assert.AreEqual(expectedText, Encoding.UTF8.GetString(ms.ToArray()));

        // Stream 2,000 x 100-char text deltas (200 KB generated text) to verify both >=50% allocation
        // reduction and that streaming BlockSequencer does NOT retain generated text history.
        const int DeltaCount = 2_000;
        var payload = new string('x', 100);
        var deltas = new InferenceEvent[DeltaCount + 2];
        deltas[0] = Started();
        for (var i = 0; i < DeltaCount; i++)
        {
            deltas[i + 1] = new InferenceEvent.TextDelta(payload);
        }

        deltas[^1] = new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(10, DeltaCount));

        var sink = new ReusablePipeWriter();
        await AnthropicMessagesTranslator.WriteStreamAsync(SyncScript(deltas), sink, Id, Model)
            .ConfigureAwait(false);

        var beforeUtf8 = GC.GetAllocatedBytesForCurrentThread();
        await AnthropicMessagesTranslator.WriteStreamAsync(SyncScript(deltas), sink, Id, Model)
            .ConfigureAwait(false);
        var utf8BytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeUtf8) / (double)DeltaCount;

        // If BlockSequencer retained 100-char UTF-16 text in a StringBuilder, StringBuilder growth
        // alone would allocate >200 B/delta; direct non-retaining UTF-8 streaming stays < 100 B/delta.
        Assert.IsLessThan(100.0, utf8BytesPerDelta, $"Direct UTF-8 SSE allocated {utf8BytesPerDelta:F1} B/delta.");

        await foreach (var _ in AnthropicMessagesTranslator.ToStream(SyncScript(deltas), Id, Model)
            .ConfigureAwait(false))
        {
        }

        var beforeStrings = GC.GetAllocatedBytesForCurrentThread();
        await foreach (var _ in AnthropicMessagesTranslator.ToStream(SyncScript(deltas), Id, Model)
            .ConfigureAwait(false))
        {
        }

        var stringBytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeStrings) / (double)DeltaCount;
        Assert.IsLessThan(550.0, stringBytesPerDelta, $"String ToStream allocated {stringBytesPerDelta:F1} B/delta.");
    }

    private static async Task AssertSequentialAnthropicBlocksMatchNonStreamingAsync(
        InferenceEvent[] script,
        (string CallId, string ExpectedJson)[] expectedCallArgs)
    {
        var frames = await StreamAsync(script).ConfigureAwait(false);
        var (message, error) = AnthropicMessagesTranslator.ToMessage(script, Id, Model);
        Assert.IsNull(error);
        Assert.IsNotNull(message);

        var openIndex = -1;
        var nextExpectedIndex = 0;
        var closedIndices = new HashSet<int>();
        var streamedIds = new Dictionary<int, string>();
        var streamedArgs = new Dictionary<int, StringBuilder>();

        foreach (var frame in frames)
        {
            var dataIndex = frame.IndexOf("data: ", StringComparison.Ordinal);
            using var doc = JsonDocument.Parse(frame[(dataIndex + 6)..]);
            var root = doc.RootElement;
            var type = root.GetProperty("type").GetString();

            switch (type)
            {
                case "content_block_start":
                    Assert.AreEqual(-1, openIndex, "Opened a second content block before closing the active one.");
                    var startIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(nextExpectedIndex++, startIndex);
                    openIndex = startIndex;
                    var block = root.GetProperty("content_block");
                    if (block.GetProperty("type").GetString() == "tool_use")
                    {
                        streamedIds[startIndex] = block.GetProperty("id").GetString()!;
                        streamedArgs[startIndex] = new StringBuilder();
                    }

                    break;

                case "content_block_delta":
                    var deltaIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(openIndex, deltaIndex, $"Delta for block {deltaIndex} emitted while open block is {openIndex}.");
                    Assert.IsFalse(closedIndices.Contains(deltaIndex), $"Delta emitted after stop for block {deltaIndex}.");
                    var delta = root.GetProperty("delta");
                    if (delta.GetProperty("type").GetString() == "input_json_delta")
                    {
                        streamedArgs[deltaIndex].Append(delta.GetProperty("partial_json").GetString());
                    }

                    break;

                case "content_block_stop":
                    var stopIndex = root.GetProperty("index").GetInt32();
                    Assert.AreEqual(openIndex, stopIndex);
                    closedIndices.Add(stopIndex);
                    openIndex = -1;
                    break;
            }
        }

        Assert.AreEqual(-1, openIndex, "Stream ended with an unclosed content block.");
        Assert.AreEqual(expectedCallArgs.Length, message.Content.Count);

        for (var i = 0; i < expectedCallArgs.Length; i++)
        {
            Assert.AreEqual(expectedCallArgs[i].CallId, streamedIds[i]);
            Assert.AreEqual(expectedCallArgs[i].ExpectedJson, streamedArgs[i].ToString());
            Assert.AreEqual(expectedCallArgs[i].CallId, message.Content[i].Id);
            Assert.AreEqual(expectedCallArgs[i].ExpectedJson, message.Content[i].Input!.Json);
        }
    }

#pragma warning disable CS1998
    private static async IAsyncEnumerable<InferenceEvent> SyncScript(InferenceEvent[] events)
    {
        foreach (var evt in events)
        {
            yield return evt;
        }
    }
#pragma warning restore CS1998

    private sealed class ReusablePipeWriter : PipeWriter
    {
        private byte[] _buffer = new byte[4096];

        public override void Advance(int bytes)
        {
        }

        public override void CancelPendingFlush()
        {
        }

        public override void Complete(Exception? exception = null)
        {
        }

        public override ValueTask<FlushResult> FlushAsync(CancellationToken cancellationToken = default)
            => ValueTask.FromResult(new FlushResult(isCanceled: false, isCompleted: false));

        public override Memory<byte> GetMemory(int sizeHint = 0)
        {
            EnsureCapacity(sizeHint);
            return _buffer;
        }

        public override Span<byte> GetSpan(int sizeHint = 0)
        {
            EnsureCapacity(sizeHint);
            return _buffer;
        }

        private void EnsureCapacity(int sizeHint)
        {
            if (sizeHint > _buffer.Length)
            {
                _buffer = new byte[Math.Max(sizeHint, _buffer.Length * 2)];
            }
        }
    }

    // ---- Helpers -------------------------------------------------------------------------------

    private static async Task<string[]> StreamAsync(IEnumerable<InferenceEvent> events)
    {
        var frames = new List<string>();
        await foreach (var frame in AnthropicMessagesTranslator
            .ToStream(Script(events), Id, Model)
            .ConfigureAwait(false))
        {
            frames.Add(frame);
        }

        return [.. frames];
    }

    private static async IAsyncEnumerable<InferenceEvent> Script(IEnumerable<InferenceEvent> events)
    {
        foreach (var evt in events)
        {
            yield return evt;
            await Task.Yield();
        }
    }

    private static async IAsyncEnumerable<InferenceEvent> Endless(CancellationTokenSource cancellation)
    {
        yield return Started();

        for (var i = 0; ; i++)
        {
            if (i == 3)
            {
                await cancellation.CancelAsync();
            }

            yield return new InferenceEvent.TextDelta("token");
            await Task.Yield();
        }
    }

    private static InferenceEvent.Started Started()
        => new(Id, new ModelId { Name = Model }, DateTimeOffset.FromUnixTimeSeconds(1785035376));

    private static string[] Names(string[] frames) =>
        [.. frames.Select(frame => frame["event: ".Length..frame.IndexOf('\n', StringComparison.Ordinal)])];

    private static int[] Indices(string[] frames, string name) =>
        [.. frames
            .Where(frame => frame.StartsWith($"event: {name}\n", StringComparison.Ordinal))
            .Select(frame => JsonDocument
                .Parse(frame[(frame.IndexOf("data: ", StringComparison.Ordinal) + 6)..])
                .RootElement.GetProperty("index").GetInt32())];

    private static string Text(ChatMessage message)
        => string.Concat(message.Content.OfType<ContentPart.Text>().Select(part => part.Value));

    private static JsonElement Json(string json) => JsonDocument.Parse(json).RootElement;

    private static AnthropicRequestMessageDto Message(string role, string content)
        => new() { Role = role, Content = Json(content) };

    private static AnthropicMessagesRequestDto Simple(Action<AnthropicMessagesRequestDto>? configure = null)
    {
        var request = new AnthropicMessagesRequestDto
        {
            Model = Model,
            MaxTokens = 1024,
            Messages = [Message("user", "\"hello\"")],
        };

        configure?.Invoke(request);
        return request;
    }
}
