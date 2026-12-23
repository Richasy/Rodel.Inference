// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;
using System.IO.Pipelines;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the exact bytes an OpenAI Responses client receives.
/// </summary>
/// <remarks>
/// Every assertion is on the literal frame text. Both upstream implementations of this surface pass
/// their own tests while omitting fields the specification requires, because those tests assert that
/// a field is present rather than what the wire carries.
/// </remarks>
[TestClass]
public sealed class ResponsesTranslatorTests
{
    private const string Id = "resp_test";
    private const string Model = "qwen3:0.6b";
    private const long Created = 1785035376;

    // ---- The two rules that break clients silently ----------------------------------------------

    [TestMethod]
    public async Task ToStream_NeverSendsTheChatCompletionsTerminalMarker()
    {
        // On this surface `data: [DONE]` is not merely non-conformant. Codex CLI reports
        // "Failed to parse SSE event: expected value at line 1 column 2, data: [DONE]", then ends
        // the session claiming success with no output and no tools run — BerriAI/litellm#14846.
        foreach (var script in EveryShape())
        {
            var frames = await StreamAsync(script);

            foreach (var frame in frames)
            {
                Assert.DoesNotContain("[DONE]", frame);
            }
        }
    }

    [TestMethod]
    public async Task ToStream_EndsWithATerminalLifecycleEvent()
    {
        foreach (var script in EveryShape())
        {
            var names = Names(await StreamAsync(script));

            Assert.IsTrue(
                names[^1] is "response.completed" or "response.incomplete" or "response.failed",
                $"stream ended with '{names[^1]}'");
        }
    }

    [TestMethod]
    public async Task ToStream_ReportsTruncationAsIncomplete()
    {
        // A truncated response reported as `completed` makes the official Node SDK parse the
        // accumulated text believing the model finished, and it throws
        // "SyntaxError: Unterminated string in JSON" — openai/openai-node#1839, fixed by #1852.
        // Both upstream implementations hard-code `completed`.
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("cut"),
            new InferenceEvent.Completed(InferenceFinishReason.Length, null),
        ]);

        Assert.AreEqual("response.incomplete", Names(frames)[^1]);

        var response = Data(frames[^1]).GetProperty("response");
        Assert.AreEqual("incomplete", response.GetProperty("status").GetString());
        Assert.AreEqual(
            "max_output_tokens",
            response.GetProperty("incomplete_details").GetProperty("reason").GetString());
    }

    [TestMethod]
    public async Task ToStream_ReportsAFinishedResponseAsCompletedWithNoIncompleteDetails()
    {
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("done"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        var response = Data(frames[^1]).GetProperty("response");
        Assert.AreEqual("completed", response.GetProperty("status").GetString());
        Assert.AreEqual(JsonValueKind.Null, response.GetProperty("incomplete_details").ValueKind);
    }

    [TestMethod]
    public async Task ToStream_ReportsAToolCallTurnAsCompleted()
    {
        var frames = await StreamAsync(ToolScript());

        Assert.AreEqual("response.completed", Names(frames)[^1]);
    }

    // ---- What the SDK accumulators require -------------------------------------------------------

    [TestMethod]
    public async Task ToStream_OpensWithCreatedThenInProgress()
    {
        // Both accumulators throw outright on anything else first: the Python SDK raises
        // RuntimeError("Expected to have received 'response.created' before ...") and the Node SDK
        // throws OpenAIError. Emitted before the first canonical event so that a worker which fails
        // immediately still produces a stream its client can read.
        var names = Names(await StreamAsync([
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "Boom.")),
        ]));

        Assert.AreEqual("response.created", names[0]);
        Assert.AreEqual("response.in_progress", names[1]);
        Assert.AreEqual("response.failed", names[2]);
    }

    [TestMethod]
    public async Task ToStream_NumbersEveryEventFromZeroWithoutGaps()
    {
        foreach (var script in EveryShape())
        {
            var numbers = Numbers(await StreamAsync(script));

            CollectionAssert.AreEqual(Enumerable.Range(0, numbers.Length).ToArray(), numbers);
        }
    }

    [TestMethod]
    public async Task ToStream_NumbersLifecycleEventsInTheSameSequenceAsContentEvents()
    {
        // One counter for the whole stream, not one per kind. The SDKs order and de-duplicate on it.
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        Assert.AreEqual(0, Number(frames[0]));
        Assert.AreEqual(frames.Length - 1, Number(frames[^1]));
    }

    [TestMethod]
    public async Task ToStream_AllocatesOutputIndicesContiguouslyFromZero()
    {
        // The accumulators use output_index as a direct subscript into the response they are
        // building: the Python SDK raises IndexError and the Node SDK throws
        // OpenAIError("missing output at index N"). An index that names an item never announced
        // crashes the client rather than confusing it.
        var frames = await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("hello"),
            new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, Announced(frames));
    }

    [TestMethod]
    public async Task ToStream_GivesEveryContentEventTheIdOfTheItemItBelongsTo()
    {
        var frames = await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("hello"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        foreach (var frame in frames)
        {
            var data = Data(frame);
            if (!data.TryGetProperty("item_id", out var itemId))
            {
                continue;
            }

            var expected = data.GetProperty("output_index").GetInt32() == 0 ? "rs_test_0" : "msg_test_1";
            Assert.AreEqual(expected, itemId.GetString());
        }
    }

    [TestMethod]
    public async Task ToStream_CarriesEveryFieldTheSpecificationRequiresOnEveryEvent()
    {
        string[] lifecycle = ["type", "sequence_number", "response"];
        string[] outputItem = ["type", "sequence_number", "output_index", "item"];
        string[] contentPart = ["type", "sequence_number", "item_id", "output_index", "content_index", "part"];
        string[] outputText = [.. contentPart[..^1], "logprobs"];
        string[] reasoningText = [.. contentPart[..^1]];
        string[] arguments = ["type", "sequence_number", "item_id", "output_index"];

        foreach (var frame in await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("hello"),
            new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]))
        {
            var data = Data(frame);
            var type = data.GetProperty("type").GetString()!;

            var required = type switch
            {
                "response.output_item.added" or "response.output_item.done" => outputItem,
                "response.content_part.added" or "response.content_part.done" => contentPart,
                "response.output_text.delta" => [.. outputText, "delta"],
                "response.output_text.done" => [.. outputText, "text"],
                "response.reasoning_text.delta" => [.. reasoningText, "delta"],
                "response.reasoning_text.done" => [.. reasoningText, "text"],
                "response.function_call_arguments.delta" => [.. arguments, "delta"],
                "response.function_call_arguments.done" => [.. arguments, "arguments", "name"],
                _ => lifecycle,
            };

            foreach (var field in required)
            {
                Assert.IsTrue(data.TryGetProperty(field, out _), $"{type} is missing '{field}'");
            }
        }
    }

    [TestMethod]
    public async Task ToStream_SendsLogprobsOnTextEventsAndNotOnReasoningEvents()
    {
        // Required on the text events even when none were asked for. SDK 1.97.1 made it mandatory
        // and every third-party server that omitted it started failing validation —
        // openai/openai-python#2489.
        var frames = await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("hello"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        foreach (var frame in frames)
        {
            var data = Data(frame);
            var type = data.GetProperty("type").GetString();

            if (type?.StartsWith("response.output_text.", StringComparison.Ordinal) is true)
            {
                Assert.AreEqual(JsonValueKind.Array, data.GetProperty("logprobs").ValueKind);
            }

            if (type?.StartsWith("response.reasoning_text.", StringComparison.Ordinal) is true)
            {
                Assert.IsFalse(data.TryGetProperty("logprobs", out _));
            }
        }
    }

    [TestMethod]
    public async Task ToStream_NeverReportsANullOutputOnATerminalEvent()
    {
        // A null output crashes the Python SDK inside parse_response with
        // "TypeError: 'NoneType' object is not iterable" — openai/openai-python#3459. An empty
        // response is an empty array.
        var frames = await StreamAsync([new InferenceEvent.Completed(InferenceFinishReason.Stop, null)]);

        var output = Data(frames[^1]).GetProperty("response").GetProperty("output");
        Assert.AreEqual(JsonValueKind.Array, output.ValueKind);
        Assert.AreEqual(0, output.GetArrayLength());
    }

    // ---- Text ------------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_FollowsTheDocumentedEventOrderForText()
    {
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("He"),
            new InferenceEvent.TextDelta("llo"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(25, 15, 8)),
        ]);

        CollectionAssert.AreEqual(
            new[]
            {
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            },
            Names(frames));
    }

    [TestMethod]
    public async Task ToStream_OpensATextItemWithAnEmptyPart()
    {
        var frames = await StreamAsync([new InferenceEvent.TextDelta("hi")]);

        Assert.AreEqual(
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\","
                + "\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"msg_test_0\","
                + "\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\","
                + "\"content\":[]}}\n\n",
            frames[2]);

        Assert.AreEqual(
            "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\","
                + "\"sequence_number\":3,\"item_id\":\"msg_test_0\",\"output_index\":0,"
                + "\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\","
                + "\"annotations\":[]}}\n\n",
            frames[3]);
    }

    [TestMethod]
    public async Task ToStream_EmitsOneDeltaPerTextDelta()
    {
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("He"),
            new InferenceEvent.TextDelta("llo"),
        ]);

        Assert.AreEqual(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\","
                + "\"sequence_number\":4,\"item_id\":\"msg_test_0\",\"output_index\":0,"
                + "\"content_index\":0,\"delta\":\"He\",\"logprobs\":[]}\n\n",
            frames[4]);

        Assert.AreEqual(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\","
                + "\"sequence_number\":5,\"item_id\":\"msg_test_0\",\"output_index\":0,"
                + "\"content_index\":0,\"delta\":\"llo\",\"logprobs\":[]}\n\n",
            frames[5]);
    }

    [TestMethod]
    public async Task ToStream_ClosesATextItemWithTheAccumulatedText()
    {
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("He"),
            new InferenceEvent.TextDelta("llo"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        Assert.AreEqual(
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\","
                + "\"sequence_number\":6,\"item_id\":\"msg_test_0\",\"output_index\":0,"
                + "\"content_index\":0,\"text\":\"Hello\",\"logprobs\":[]}\n\n",
            frames[6]);
    }

    [TestMethod]
    public async Task ToStream_WritesNonAsciiTextUnescaped()
    {
        // The default encoder escapes every non-ASCII character, which roughly triples a Chinese
        // token stream one short token at a time and writes \u0022 where the specification writes
        // an escaped quote.
        var frames = await StreamAsync([new InferenceEvent.TextDelta("你好")]);

        StringAssert.Contains(frames[4], "\"delta\":\"你好\"");
    }

    // ---- Reasoning -------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_AnnouncesAReasoningContentPartBeforeItsDeltas()
    {
        // The Node accumulator subscripts output.content[content_index] on a reasoning delta and
        // throws OpenAIError("missing content at index 0") when nothing announced the part.
        // llama.cpp goes straight from output_item.added to reasoning_text.delta.
        var names = Names(await StreamAsync([new InferenceEvent.ReasoningDelta("think")]));

        Assert.AreEqual("response.output_item.added", names[2]);
        Assert.AreEqual("response.content_part.added", names[3]);
        Assert.AreEqual("response.reasoning_text.delta", names[4]);
    }

    [TestMethod]
    public async Task ToStream_PutsRawReasoningInContentAndLeavesTheSummaryEmpty()
    {
        // ollama routes the same text through response.reasoning_summary_text.* and additionally
        // reports it as encrypted_content, which claims two things about it that are not true.
        var frames = await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        var item = Data(frames[^1]).GetProperty("response").GetProperty("output")[0];

        Assert.AreEqual("reasoning", item.GetProperty("type").GetString());
        Assert.AreEqual(0, item.GetProperty("summary").GetArrayLength());
        Assert.AreEqual("reasoning_text", item.GetProperty("content")[0].GetProperty("type").GetString());
        Assert.AreEqual("think", item.GetProperty("content")[0].GetProperty("text").GetString());
        Assert.IsFalse(item.TryGetProperty("encrypted_content", out _));
    }

    [TestMethod]
    public async Task ToStream_StartsANewItemWhenReasoningGivesWayToText()
    {
        var frames = await StreamAsync([
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("say"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        var output = Data(frames[^1]).GetProperty("response").GetProperty("output");

        Assert.AreEqual(2, output.GetArrayLength());
        Assert.AreEqual("reasoning", output[0].GetProperty("type").GetString());
        Assert.AreEqual("message", output[1].GetProperty("type").GetString());
    }

    // ---- Tool calls ------------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_StreamsToolArgumentsAsFragments()
    {
        var frames = await StreamAsync(ToolScript());

        Assert.AreEqual(
            "event: response.function_call_arguments.delta\ndata: "
                + "{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":3,"
                + "\"item_id\":\"fc_test_0\",\"output_index\":0,\"delta\":\"{\\\"city\\\":\"}\n\n",
            frames[3]);

        Assert.AreEqual(
            "event: response.function_call_arguments.delta\ndata: "
                + "{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":4,"
                + "\"item_id\":\"fc_test_0\",\"output_index\":0,\"delta\":\"\\\"Beijing\\\"}\"}\n\n",
            frames[4]);
    }

    [TestMethod]
    public async Task ToStream_NamesTheFunctionOnTheArgumentsDoneEvent()
    {
        // Required by the specification, and its absence broke the SDK's discriminated union —
        // openai/openai-python#2723. ollama omits it, so a client cannot tell which of several
        // parallel calls was finalized without correlating an earlier event.
        var frames = await StreamAsync(ToolScript());

        Assert.AreEqual(
            "event: response.function_call_arguments.done\ndata: "
                + "{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":5,"
                + "\"item_id\":\"fc_test_0\",\"output_index\":0,"
                + "\"arguments\":\"{\\\"city\\\":\\\"Beijing\\\"}\",\"name\":\"get_weather\"}\n\n",
            frames[5]);
    }

    [TestMethod]
    public async Task ToStream_KeepsTheItemIdAndTheCallIdApart()
    {
        // `id` names the output item; `call_id` is the handle a client puts on the
        // function_call_output it sends back. Conflating them makes a multi-turn tool conversation
        // impossible to correlate.
        var item = Data((await StreamAsync(ToolScript()))[2]).GetProperty("item");

        Assert.AreEqual("fc_test_0", item.GetProperty("id").GetString());
        Assert.AreEqual("call_1", item.GetProperty("call_id").GetString());
    }

    [TestMethod]
    public async Task ToStream_GivesEachParallelCallItsOwnOutputIndex()
    {
        var frames = await StreamAsync([
            new InferenceEvent.ToolCallStarted("call_1", 0, "first"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{}"),
            new InferenceEvent.ToolCallStarted("call_2", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "{}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        CollectionAssert.AreEqual(new[] { 0, 1 }, Announced(frames));

        var output = Data(frames[^1]).GetProperty("response").GetProperty("output");
        Assert.AreEqual("call_1", output[0].GetProperty("call_id").GetString());
        Assert.AreEqual("call_2", output[1].GetProperty("call_id").GetString());
    }

    // ---- Failure and cancellation ----------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_ReportsAMidStreamFailureAsTheTerminalLifecycleEvent()
    {
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "Boom.", "the log")),
        ]);

        var response = Data(frames[^1]).GetProperty("response");

        Assert.AreEqual("response.failed", Names(frames)[^1]);
        Assert.AreEqual("failed", response.GetProperty("status").GetString());
        Assert.AreEqual("server_error", response.GetProperty("error").GetProperty("code").GetString());

        // The worker's own explanation is folded in rather than dropped one layer before the caller.
        Assert.AreEqual("Boom. the log", response.GetProperty("error").GetProperty("message").GetString());
    }

    [TestMethod]
    public async Task ToStream_ClosesAnOpenItemBeforeReportingAFailure()
    {
        var names = Names(await StreamAsync([
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.Internal, "Boom.")),
        ]));

        Assert.AreEqual("response.output_item.done", names[^2]);
    }

    [TestMethod]
    public async Task ToStream_NeverInventsACancelledEvent()
    {
        // The specification's event union has no `response.cancelled`, and the Node accumulator ends
        // its switch in assertNever — inventing one throws inside the client rather than informing
        // it. Sending nothing is worse still: a connected client would wait for a terminal event
        // forever. `response.incomplete` is the one event whose name does not claim completion.
        var frames = await StreamAsync([
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Cancelled, null),
        ]);

        var names = Names(frames);
        Assert.DoesNotContain("response.cancelled", names);
        Assert.AreEqual("response.incomplete", names[^1]);

        var response = Data(frames[^1]).GetProperty("response");
        Assert.AreEqual("cancelled", response.GetProperty("status").GetString());
        Assert.AreEqual(JsonValueKind.Null, response.GetProperty("incomplete_details").ValueKind);
    }

    [TestMethod]
    public async Task ToStream_StopsProducingFramesWhenTheClientGoesAway()
    {
        // An async iterator does not observe its own [EnumeratorCancellation] token, so a renderer
        // that only forwards it keeps rendering for a client that has gone. llama.cpp's Responses
        // endpoint still has this defect — ggml-org/llama.cpp#19173.
        using var cancellation = new CancellationTokenSource();
        var frames = new List<string>();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var frame in ResponsesTranslator
                .ToStream(Endless(cancellation), Envelope(), cancellation.Token)
                .ConfigureAwait(false))
            {
                frames.Add(frame);
            }
        });

        Assert.IsLessThan(20, frames.Count);
    }

    [TestMethod]
    public async Task ToStream_ClosesAStreamThatEndedWithoutATerminalEvent()
    {
        var names = Names(await StreamAsync([new InferenceEvent.TextDelta("hi")]));

        Assert.AreEqual("response.completed", names[^1]);
    }

    // ---- One sequencer drives both shapes --------------------------------------------------------

    [TestMethod]
    public async Task ToResponse_ProducesTheSameOutputArrayAsTheStream()
    {
        // The streamed output_index is a subscript into the array the client accumulates, so the two
        // shapes are one fact. Computing them separately is how they come to disagree.
        InferenceEvent[] script = [
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("hello"),
            new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"city\":\"Beijing\"}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, new InferenceUsage(25, 15, 8)),
        ];

        var frames = await StreamAsync(script);
        var (response, _) = ResponsesTranslator.ToResponse(script, Envelope());

        Assert.AreEqual(
            Data(frames[^1]).GetProperty("response").GetProperty("output").GetRawText(),
            JsonSerializer.Serialize(response!, ResponsesJson.Response) is var body
                ? JsonDocument.Parse(body).RootElement.GetProperty("output").GetRawText()
                : null);
    }

    [TestMethod]
    public void ToResponse_ReportsUsageInTheResponsesShape()
    {
        // Not the Chat Completions shape: input_tokens and output_tokens, each with a required
        // details object, and no prompt_tokens or completion_tokens anywhere.
        var (response, _) = ResponsesTranslator.ToResponse(
            [
                new InferenceEvent.TextDelta("hi"),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(25, 15, 8)),
            ],
            Envelope());

        var usage = JsonDocument
            .Parse(JsonSerializer.Serialize(response!, ResponsesJson.Response))
            .RootElement.GetProperty("usage");

        Assert.AreEqual(25, usage.GetProperty("input_tokens").GetInt32());
        Assert.AreEqual(15, usage.GetProperty("output_tokens").GetInt32());
        Assert.AreEqual(40, usage.GetProperty("total_tokens").GetInt32());
        Assert.AreEqual(8, usage.GetProperty("input_tokens_details").GetProperty("cached_tokens").GetInt32());
        Assert.IsTrue(usage.GetProperty("input_tokens_details").TryGetProperty("cache_write_tokens", out _));
        Assert.IsTrue(usage.GetProperty("output_tokens_details").TryGetProperty("reasoning_tokens", out _));
    }

    [TestMethod]
    public void ToResponse_ReportsTheFailureThatEndedTheStream()
    {
        var (response, error) = ResponsesTranslator.ToResponse(
            [new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.ModelLoadFailed, "No room."))],
            Envelope());

        Assert.IsNull(response);
        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, error?.Kind);
    }

    // ---- Reading a request -----------------------------------------------------------------------

    [TestMethod]
    public void ToInferenceRequest_RefusesPreviousResponseId()
    {
        // Refused rather than ignored. The one open-source server that honours it pays with three
        // unbounded in-process dictionaries its own authors annotate HACK/FIXME and a confirmed bug
        // that drops every tool call from the reconstructed context — vllm-project/vllm#43244.
        // ollama accepts it and does nothing, so the model loses the entire prior conversation with
        // nothing said — ollama/ollama#9659.
        var (request, envelope, rejection) = Read(Simple(body => body.PreviousResponseId = "resp_earlier"));

        Assert.IsNull(request);
        Assert.IsNull(envelope);
        StringAssert.Contains(rejection!, "previous_response_id");
        StringAssert.Contains(rejection!, "stateless");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesBackground()
    {
        var (_, _, rejection) = Read(Simple(body => body.Background = true));

        StringAssert.Contains(rejection!, "background");
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsStoreAndDoesNotEchoIt()
    {
        // `store` is a request-only field: it does not exist on the Response object, so there is
        // nowhere honest to report that it was ignored. ollama invents the field and reports false.
        var (request, envelope, rejection) = Read(Simple(body => body.Store = true));

        Assert.IsNotNull(request);
        Assert.IsNull(rejection);

        var (response, _) = ResponsesTranslator.ToResponse([], envelope!);
        var body = JsonSerializer.Serialize(response!, ResponsesJson.Response);

        Assert.DoesNotContain("\"store\"", body);
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsABareStringAsAUserMessage()
    {
        var (request, _, _) = Read(Simple(body => body.Input = Json("\"hello\"")));

        Assert.AreEqual(1, request!.Messages.Count);
        Assert.AreEqual(ChatRole.User, request.Messages[0].Role);
        Assert.AreEqual("hello", Text(request.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_PutsInstructionsFirstAsASystemMessage()
    {
        // A top-level field, not a message. The specification is explicit that instructions are not
        // carried across turns, which is why they are not part of `input`.
        var (request, _, _) = Read(Simple(body => body.Instructions = "Be brief."));

        Assert.AreEqual(ChatRole.System, request!.Messages[0].Role);
        Assert.AreEqual("Be brief.", Text(request.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsMessageItemsAndBothInstructionRoles()
    {
        var (request, _, _) = Read(Simple(body => body.Input = Json("""
            [
              {"type": "message", "role": "developer", "content": "Be brief."},
              {"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
              {"role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
            ]
            """)));

        CollectionAssert.AreEqual(
            new[] { ChatRole.System, ChatRole.User, ChatRole.Assistant },
            request!.Messages.Select(message => message.Role).ToArray());

        Assert.AreEqual("hello", Text(request.Messages[1]));
    }

    [TestMethod]
    public void ToInferenceRequest_CarriesAToolConversationBackToTheModel()
    {
        var (request, _, _) = Read(Simple(body => body.Input = Json("""
            [
              {"role": "user", "content": "weather?"},
              {"type": "function_call", "id": "fc_1", "call_id": "call_1",
               "name": "get_weather", "arguments": "{\"city\":\"Beijing\"}"},
              {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
            ]
            """)));

        var assistant = request!.Messages[1];
        Assert.AreEqual(ChatRole.Assistant, assistant.Role);
        Assert.AreEqual("call_1", assistant.ToolCalls![0].Id);
        Assert.AreEqual("get_weather", assistant.ToolCalls[0].ToolName);
        Assert.AreEqual("{\"city\":\"Beijing\"}", assistant.ToolCalls[0].ArgumentsJson);

        var result = request.Messages[2];
        Assert.AreEqual(ChatRole.Tool, result.Role);
        Assert.AreEqual("call_1", result.ToolCallId);
        Assert.AreEqual("sunny", Text(result));
    }

    [TestMethod]
    public void ToInferenceRequest_KeepsParallelCallsInOneAssistantTurn()
    {
        var (request, _, _) = Read(Simple(body => body.Input = Json("""
            [
              {"role": "user", "content": "weather?"},
              {"type": "function_call", "call_id": "call_1", "name": "first", "arguments": "{}"},
              {"type": "function_call", "call_id": "call_2", "name": "second", "arguments": "{}"}
            ]
            """)));

        Assert.AreEqual(2, request!.Messages.Count);
        Assert.AreEqual(2, request.Messages[1].ToolCalls!.Count);
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsAStructuredToolResult()
    {
        var (request, _, _) = Read(Simple(body => body.Input = Json("""
            [
              {"type": "function_call_output", "call_id": "call_1", "output": {"c": 21}}
            ]
            """)));

        Assert.AreEqual("{\"c\": 21}", Text(request!.Messages[0]));
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsOpaqueReasoningItemsAndKeepsTheTurnAroundThem()
    {
        // No raw reasoning was supplied. Do not fabricate it from an ID or an empty summary.
        var (request, _, rejection) = Read(Simple(body => body.Input = Json("""
            [
              {"role": "user", "content": "hello"},
              {"type": "reasoning", "id": "rs_1", "summary": []},
              {"role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
            ]
            """)));

        Assert.IsNull(rejection);
        Assert.AreEqual(2, request!.Messages.Count);
        Assert.AreEqual("hi", Text(request.Messages[1]));
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAnItemTypeItCannotServe()
    {
        var (_, _, rejection) = Read(Simple(body => body.Input = Json("""
            [{"type": "web_search_call", "id": "ws_1"}]
            """)));

        StringAssert.Contains(rejection!, "web_search_call");
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsFlatFunctionTools()
    {
        // Flat, not nested. Reading a Responses tool the Chat way finds nothing and reports
        // "Missing required parameter: 'tools[0].name'" — the second defect in BerriAI/litellm#14846.
        var (request, _, _) = Read(Simple(body => body.Tools = Json("""
            [{"type": "function", "name": "get_weather", "description": "Look it up",
              "parameters": {"type": "object"}, "strict": true}]
            """)));

        Assert.AreEqual("get_weather", request!.Tools![0].Name);
        Assert.AreEqual("Look it up", request.Tools[0].Description);
        Assert.AreEqual("{\"type\": \"object\"}", request.Tools[0].ParametersSchema);
    }

    [TestMethod]
    public void ToInferenceRequest_HonoursToolChoiceNoneByWithholdingTheTools()
    {
        var (request, envelope, _) = Read(Simple(body =>
        {
            body.Tools = Json("""[{"type": "function", "name": "get_weather", "parameters": {}}]""");
            body.ToolChoice = Json("\"none\"");
        }));

        Assert.IsNull(request!.Tools);

        // The echo still reports what the request configured; what changed is what the model saw.
        StringAssert.Contains(envelope!.Tools.Json, "get_weather");
    }

    [TestMethod]
    public void ToInferenceRequest_HonoursRequiredNamedToolChoiceAndReasoningEffort()
    {
        var (required, _, requiredErr) = Read(Simple(body =>
        {
            body.Tools = Json("""[{"type": "function", "name": "get_weather", "parameters": {}}]""");
            body.ToolChoice = Json("\"required\"");
            body.Reasoning = new ResponsesReasoningRequestDto { Effort = "high" };
            body.ReasoningBudgetTokens = 1024;
        }));
        Assert.IsNull(requiredErr);
        Assert.IsInstanceOfType<ToolChoice.Required>(required!.ToolChoice);
        Assert.AreEqual("high", required.Sampling!.ReasoningEffort);
        Assert.AreEqual(1024, required.Sampling.ReasoningBudgetTokens);

        var (named, _, namedErr) = Read(Simple(body =>
        {
            body.Tools = Json("""[{"type": "function", "name": "get_weather", "parameters": {}}]""");
            body.ToolChoice = Json("""{"type": "function", "name": "get_weather"}""");
        }));
        Assert.IsNull(namedErr);
        Assert.AreEqual(new ToolChoice.Named("get_weather"), named!.ToolChoice);

        Assert.IsNotNull(Read(Simple(body => body.ToolChoice = Json("\"required\""))).Rejection);
        Assert.IsNotNull(Read(Simple(body =>
            body.ToolChoice = Json("""{"type": "function", "name": "get_weather"}"""))).Rejection);
        Assert.IsNotNull(Read(Simple(body =>
        {
            body.Tools = Json("""[{"type": "function", "name": "get_weather", "parameters": {}}, {"type": "function", "name": "get_weather", "parameters": {}}]""");
        })).Rejection);
        Assert.IsNotNull(Read(Simple(body =>
            body.Reasoning = new ResponsesReasoningRequestDto { Effort = "  " })).Rejection);
        Assert.IsNotNull(Read(Simple(body => body.ReasoningBudgetTokens = -2)).Rejection);
    }

    [TestMethod]
    public void ToInferenceRequest_MapsTextFormatOntoTheOutputConstraint()
    {
        // Accepted and honoured. Accepting it and disregarding it is ggml-org/llama.cpp#26145,
        // still open: the client asks for structured output and receives prose with no hint why.
        var schema = Read(Simple(body => body.Text = Json("""
            {"format": {"type": "json_schema", "name": "reply", "schema": {"type": "object"}}}
            """))).Request;

        Assert.IsInstanceOfType<OutputConstraint.JsonSchema>(schema!.Constraint);

        var json = Read(Simple(body => body.Text = Json("""{"format": {"type": "json_object"}}"""))).Request;
        Assert.IsInstanceOfType<OutputConstraint.Json>(json!.Constraint);

        var plain = Read(Simple(body => body.Text = Json("""{"format": {"type": "text"}}"""))).Request;
        Assert.IsNull(plain!.Constraint);
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesATextFormatItCannotServe()
    {
        var (_, _, rejection) = Read(Simple(body => body.Text = Json("""{"format": {"type": "grammar"}}""")));

        StringAssert.Contains(rejection!, "grammar");
    }

    [TestMethod]
    public void ToInferenceRequest_MapsMaxOutputTokensOntoTheGenerationBudget()
    {
        var (request, envelope, _) = Read(Simple(body =>
        {
            body.MaxOutputTokens = 64;
            body.Temperature = 0.5f;
            body.TopP = 0.9f;
        }));

        Assert.AreEqual(64, request!.Sampling!.MaxTokens);
        Assert.AreEqual(64, envelope!.MaxOutputTokens);
        Assert.AreEqual(0.5f, request.Sampling.Temperature);
    }

    [TestMethod]
    public void ToInferenceRequest_RequiresAnInput()
    {
        var (_, _, rejection) = Read(new ResponsesRequestDto { Model = Model });

        StringAssert.Contains(rejection!, "'input' is required");
    }

    [TestMethod]
    public void ToInferenceRequest_EchoesTheConfigurationVerbatim()
    {
        var (_, envelope, _) = Read(Simple(body =>
        {
            body.Tools = Json("""[{"type": "function", "name": "t", "parameters": {"a": 1}}]""");
            body.ToolChoice = Json("\"auto\"");
            body.Text = Json("""{"format": {"type": "json_object"}}""");
        }));

        Assert.AreEqual("""[{"type":"function","name":"t","parameters":{"a":1}}]""", envelope!.Tools.Json);
        Assert.AreEqual("""{"format":{"type":"json_object"}}""", envelope.Text.Json);
    }

    [TestMethod]
    public void ToInferenceRequest_DefaultsTheEchoedConfigurationWhenTheRequestOmittedIt()
    {
        var (_, envelope, _) = Read(Simple());

        Assert.AreEqual("{\"format\":{\"type\":\"text\"}}", envelope!.Text.Json);
        Assert.AreEqual("\"auto\"", envelope.ToolChoice.Json);
        Assert.AreEqual("[]", envelope.Tools.Json);
    }

    // ---- Multiline RawJson, interleaved parallel tools, pre-cancellation, linear input & SSE ----

    [TestMethod]
    public async Task ToStream_CanonicalizesMultilinePrettyPrintedEchoJsonIntoSingleLineSseFrames()
    {
        const string PrettyRequest = """
            {
              "model": "qwen3:0.6b",
              "input": "hello",
              "text": {
                "format": {
                  "type": "json_object"
                }
              },
              "tool_choice": {
                "type": "function",
                "name": "get_weather"
              },
              "tools": [
                {
                  "type": "function",
                  "name": "get_weather",
                  "description": "查询天气",
                  "parameters": {
                    "type": "object",
                    "properties": {
                      "city": {
                        "type": "string"
                      }
                    }
                  }
                }
              ]
            }
            """;

        var body = JsonSerializer.Deserialize(PrettyRequest, ResponsesJson.Request)!;
        var (request, envelope, rejection) = ResponsesTranslator.ToInferenceRequest(body, Id, Created);

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
        Assert.IsNotNull(envelope);

        Assert.DoesNotContain('\n', envelope.Text.Json);
        Assert.DoesNotContain('\r', envelope.Text.Json);
        Assert.DoesNotContain('\n', envelope.ToolChoice.Json);
        Assert.DoesNotContain('\r', envelope.ToolChoice.Json);
        Assert.DoesNotContain('\n', envelope.Tools.Json);
        Assert.DoesNotContain('\r', envelope.Tools.Json);
        StringAssert.Contains(envelope.Tools.Json, "查询天气");

        var frames = new List<string>();
        await foreach (var frame in ResponsesTranslator.ToStream(
            Script([new InferenceEvent.TextDelta("ok"), new InferenceEvent.Completed(InferenceFinishReason.Stop, null)]),
            envelope).ConfigureAwait(false))
        {
            frames.Add(frame);
            var lines = frame.Split('\n');
            Assert.AreEqual(4, lines.Length, $"SSE frame split across multiple lines: {frame}");
            Assert.StartsWith("event: ", lines[0]);
            Assert.StartsWith("data: ", lines[1]);
            Assert.AreEqual(string.Empty, lines[2]);
            Assert.AreEqual(string.Empty, lines[3]);
            Assert.DoesNotContain('\r', lines[1]);

            using var parsed = JsonDocument.Parse(lines[1]["data: ".Length..]);
            Assert.IsTrue(parsed.RootElement.TryGetProperty("type", out _));
        }

        Assert.IsTrue(frames.Count >= 3);
    }

    [TestMethod]
    public async Task ToStream_MaintainsIndependentlyOpenInterleavedToolCallsWithoutDeltasAfterDone()
    {
        InferenceEvent[] withToolCompleted =
        [
            new InferenceEvent.ToolCallStarted("call_1", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_2", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"a\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "{\"b\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "1}"),
            new InferenceEvent.ToolCallCompleted("call_1"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "STRAY"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "2}"),
            new InferenceEvent.ToolCallCompleted("call_2"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertInterleavedResponsesToolCallsAsync(
            withToolCompleted,
            expectedArgs: [("call_1", "{\"a\":1}"), ("call_2", "{\"b\":2}")]).ConfigureAwait(false);

        InferenceEvent[] withoutToolCompleted =
        [
            new InferenceEvent.ToolCallStarted("call_1", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_2", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "{\"b\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"a\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "2}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "1}"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ];

        await AssertInterleavedResponsesToolCallsAsync(
            withoutToolCompleted,
            expectedArgs: [("call_1", "{\"a\":1}"), ("call_2", "{\"b\":2}")]).ConfigureAwait(false);
    }

    [TestMethod]
    public async Task ToStream_AndWriteStreamAsync_EmitNoLifecycleFramesWhenPreCancelled()
    {
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync().ConfigureAwait(false);

        var frames = new List<string>();
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var frame in ResponsesTranslator.ToStream(
                Script([new InferenceEvent.TextDelta("hi")]),
                Envelope(),
                cts.Token).ConfigureAwait(false))
            {
                frames.Add(frame);
            }
        }).ConfigureAwait(false);
        Assert.AreEqual(0, frames.Count, "Pre-cancelled stream must not emit response.created or response.in_progress.");

        using var ms = new MemoryStream();
        var writer = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await ResponsesTranslator.WriteStreamAsync(
                Script([new InferenceEvent.TextDelta("hi")]),
                writer,
                Envelope(),
                cts.Token).ConfigureAwait(false)).ConfigureAwait(false);
        await writer.CompleteAsync().ConfigureAwait(false);
        Assert.AreEqual(0, ms.Length);
    }

    [TestMethod]
    [DataRow("""{"model":"m","input":[{"role":"user","content":[null]}]}""")]
    [DataRow("""{"model":"m","input":[{"role":"user","content":[123]}]}""")]
    [DataRow("""{"model":"m","input":[{"role":"user","content":[{"type":123}]}]}""")]
    [DataRow("""{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":123}]}]}""")]
    [DataRow("""{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":123}]}]}""")]
    [DataRow("""{"model":"m","input":[{"role":"user","content":123}]}""")]
    [DataRow("""{"model":"m","input":[{"type":123}]}""")]
    [DataRow("""{"model":"m","input":[{"type":"function_call","call_id":"c1","name":"f","arguments":123}]}""")]
    [DataRow("""{"model":"m","input":"hi","tools":"not-array"}""")]
    [DataRow("""{"model":"m","input":"hi","tools":[{"type":123,"name":"f"}]}""")]
    [DataRow("""{"model":"m","input":"hi","text":"not-object"}""")]
    [DataRow("""{"model":"m","input":"hi","text":{"format":123}}""")]
    public void ToInferenceRequest_RejectsWronglyTypedJsonShapesWithoutThrowing(string json)
    {
        var dto = JsonSerializer.Deserialize(json, ResponsesJson.Request)!;
        var (request, envelope, rejection) = ResponsesTranslator.ToInferenceRequest(dto, Id, Created);

        Assert.IsNull(request);
        Assert.IsNull(envelope);
        Assert.IsFalse(string.IsNullOrWhiteSpace(rejection));
    }

    [TestMethod]
    public void ToInferenceRequest_Handles2048ParallelFunctionCallsWithLinearAllocations()
    {
        const int CallCount = 2_048;
        var sb = new StringBuilder(CallCount * 80);
        sb.Append("""{"model":"m","input":[{"role":"user","content":"go"}""");
        for (var i = 0; i < CallCount; i++)
        {
            sb.Append(",{\"type\":\"function_call\",\"call_id\":\"c");
            sb.Append(i);
            sb.Append("\",\"name\":\"tool\",\"arguments\":\"{}\"}");
        }

        sb.Append("]}");
        var dto = JsonSerializer.Deserialize(sb.ToString(), ResponsesJson.Request)!;

        // Warm up once before measuring.
        _ = ResponsesTranslator.ToInferenceRequest(dto, Id, Created);

        var before = GC.GetAllocatedBytesForCurrentThread();
        var (request, _, rejection) = ResponsesTranslator.ToInferenceRequest(dto, Id, Created);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.IsNull(rejection);
        Assert.AreEqual(2, request!.Messages.Count);
        Assert.AreEqual(CallCount, request.Messages[1].ToolCalls!.Count);

        // Quadratic collection-spread copying previously allocated ~17.45 MB; linear builder stays << 2 MB.
        Assert.IsLessThan(2 * 1024 * 1024, allocated, $"2,048 function calls allocated {allocated:N0} bytes.");
    }

    [TestMethod]
    public async Task WriteStreamAsync_MatchesToStreamByteForByteAndMeetsAllocationBudget()
    {
        InferenceEvent[] richScript =
        [
            new InferenceEvent.ReasoningDelta("推理"),
            new InferenceEvent.TextDelta("Hello 你好"),
            new InferenceEvent.ToolCallStarted("call_1", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_2", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"a\":1}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_2", "{\"b\":2}"),
            new InferenceEvent.ToolCallCompleted("call_1"),
            new InferenceEvent.ToolCallCompleted("call_2"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, new InferenceUsage(25, 15, 8)),
        ];

        var expectedText = string.Concat(await StreamAsync(richScript).ConfigureAwait(false));
        using var ms = new MemoryStream();
        var pipeWriter = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await ResponsesTranslator.WriteStreamAsync(Script(richScript), pipeWriter, Envelope())
            .ConfigureAwait(false);
        await pipeWriter.CompleteAsync().ConfigureAwait(false);
        Assert.AreEqual(expectedText, Encoding.UTF8.GetString(ms.ToArray()));

        const int DeltaCount = 2_000;
        var deltas = new InferenceEvent[DeltaCount + 1];
        for (var i = 0; i < DeltaCount; i++)
        {
            deltas[i] = new InferenceEvent.TextDelta("token ");
        }

        deltas[^1] = new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(10, DeltaCount));

        var sink = new ReusablePipeWriter();
        await ResponsesTranslator.WriteStreamAsync(SyncScript(deltas), sink, Envelope())
            .ConfigureAwait(false);

        var beforeUtf8 = GC.GetAllocatedBytesForCurrentThread();
        await ResponsesTranslator.WriteStreamAsync(SyncScript(deltas), sink, Envelope())
            .ConfigureAwait(false);
        var utf8BytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeUtf8) / (double)DeltaCount;

        Assert.IsLessThan(200.0, utf8BytesPerDelta, $"Direct UTF-8 SSE allocated {utf8BytesPerDelta:F1} B/delta.");

        await foreach (var _ in ResponsesTranslator.ToStream(SyncScript(deltas), Envelope())
            .ConfigureAwait(false))
        {
        }

        var beforeStrings = GC.GetAllocatedBytesForCurrentThread();
        await foreach (var _ in ResponsesTranslator.ToStream(SyncScript(deltas), Envelope())
            .ConfigureAwait(false))
        {
        }

        var stringBytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeStrings) / (double)DeltaCount;
        Assert.IsLessThan(550.0, stringBytesPerDelta, $"String ToStream allocated {stringBytesPerDelta:F1} B/delta.");
    }

    private static async Task AssertInterleavedResponsesToolCallsAsync(
        InferenceEvent[] script,
        (string CallId, string ExpectedArgs)[] expectedArgs)
    {
        var frames = await StreamAsync(script).ConfigureAwait(false);
        var (response, error) = ResponsesTranslator.ToResponse(script, Envelope());
        Assert.IsNull(error);
        Assert.IsNotNull(response);

        var closedIndices = new HashSet<int>();
        var streamedDeltas = new Dictionary<int, StringBuilder>();
        var doneArgs = new Dictionary<int, string>();

        foreach (var frame in frames)
        {
            var data = Data(frame);
            var type = data.GetProperty("type").GetString();
            switch (type)
            {
                case "response.output_item.added":
                    streamedDeltas[data.GetProperty("output_index").GetInt32()] = new StringBuilder();
                    break;

                case "response.function_call_arguments.delta":
                    var deltaIndex = data.GetProperty("output_index").GetInt32();
                    Assert.IsFalse(closedIndices.Contains(deltaIndex), $"Arguments delta emitted after close for output_index {deltaIndex}.");
                    streamedDeltas[deltaIndex].Append(data.GetProperty("delta").GetString());
                    break;

                case "response.function_call_arguments.done":
                    var doneIndex = data.GetProperty("output_index").GetInt32();
                    Assert.IsFalse(closedIndices.Contains(doneIndex), $"Duplicate arguments.done for output_index {doneIndex}.");
                    doneArgs[doneIndex] = data.GetProperty("arguments").GetString()!;
                    closedIndices.Add(doneIndex);
                    break;

                case "response.output_item.done":
                    var itemDoneIndex = data.GetProperty("output_index").GetInt32();
                    Assert.AreEqual(doneArgs[itemDoneIndex], data.GetProperty("item").GetProperty("arguments").GetString());
                    break;
            }
        }

        var finalOutput = Data(frames[^1]).GetProperty("response").GetProperty("output");
        Assert.AreEqual(expectedArgs.Length, finalOutput.GetArrayLength());
        Assert.AreEqual(expectedArgs.Length, response.Output.Count);

        for (var i = 0; i < expectedArgs.Length; i++)
        {
            Assert.AreEqual(expectedArgs[i].ExpectedArgs, streamedDeltas[i].ToString());
            Assert.AreEqual(expectedArgs[i].ExpectedArgs, doneArgs[i]);
            Assert.AreEqual(expectedArgs[i].CallId, finalOutput[i].GetProperty("call_id").GetString());
            Assert.AreEqual(expectedArgs[i].ExpectedArgs, finalOutput[i].GetProperty("arguments").GetString());
            Assert.AreEqual(expectedArgs[i].CallId, response.Output[i].CallId);
            Assert.AreEqual(expectedArgs[i].ExpectedArgs, response.Output[i].Arguments);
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

    // ---- Helpers ---------------------------------------------------------------------------------

    private static IEnumerable<InferenceEvent[]> EveryShape() =>
    [
        [new InferenceEvent.Completed(InferenceFinishReason.Stop, null)],
        [new InferenceEvent.TextDelta("hi"), new InferenceEvent.Completed(InferenceFinishReason.Stop, null)],
        [new InferenceEvent.TextDelta("hi"), new InferenceEvent.Completed(InferenceFinishReason.Length, null)],
        [new InferenceEvent.TextDelta("hi"), new InferenceEvent.Completed(InferenceFinishReason.Cancelled, null)],
        [.. ToolScript()],
        [
            new InferenceEvent.ReasoningDelta("think"),
            new InferenceEvent.TextDelta("say"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(1, 2)),
        ],
        [new InferenceEvent.TextDelta("hi")],
        [new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.Internal, "Boom."))],
    ];

    private static InferenceEvent[] ToolScript() =>
    [
        new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"),
        new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"city\":"),
        new InferenceEvent.ToolCallArgumentsDelta("call_1", "\"Beijing\"}"),
        new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
    ];

    private static ResponsesEnvelope Envelope() => new() { Id = Id, Model = Model, CreatedAt = Created };

    private static async Task<string[]> StreamAsync(IEnumerable<InferenceEvent> events)
    {
        var frames = new List<string>();
        await foreach (var frame in ResponsesTranslator
            .ToStream(Script(events), Envelope())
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

    private static (InferenceRequest? Request, ResponsesEnvelope? Envelope, string? Rejection) Read(
        ResponsesRequestDto request) => ResponsesTranslator.ToInferenceRequest(request, Id, Created);

    private static ResponsesRequestDto Simple(Action<ResponsesRequestDto>? configure = null)
    {
        var request = new ResponsesRequestDto { Model = Model, Input = Json("\"hello\"") };

        configure?.Invoke(request);
        return request;
    }

    private static string[] Names(string[] frames) =>
        [.. frames.Select(frame => frame["event: ".Length..frame.IndexOf('\n', StringComparison.Ordinal)])];

    private static JsonElement Data(string frame) => JsonDocument
        .Parse(frame[(frame.IndexOf("data: ", StringComparison.Ordinal) + 6)..])
        .RootElement;

    private static int Number(string frame) => Data(frame).GetProperty("sequence_number").GetInt32();

    private static int[] Numbers(string[] frames) => [.. frames.Select(Number)];

    /// <summary>The output indices announced by <c>response.output_item.added</c>, in order.</summary>
    private static int[] Announced(string[] frames) =>
        [.. frames
            .Where(frame => frame.StartsWith("event: response.output_item.added\n", StringComparison.Ordinal))
            .Select(frame => Data(frame).GetProperty("output_index").GetInt32())];

    private static string Text(ChatMessage message)
        => string.Concat(message.Content.OfType<ContentPart.Text>().Select(part => part.Value));

    private static JsonElement Json(string json) => JsonDocument.Parse(json).RootElement;
}
