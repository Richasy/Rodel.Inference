// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;
using System.IO.Pipelines;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the exact bytes an OpenAI-compatible client receives.
/// </summary>
/// <remarks>
/// "The route is registered" is not the same as "the client works". Every assertion here is on the
/// literal frame text, because that is what a client parses and every incompatibility this project
/// can ship is a difference in it.
/// </remarks>
[TestClass]
public sealed class OpenAiChatTranslatorTests
{
    private const string Id = "chatcmpl-test";
    private const string Model = "qwen3:0.6b";
    private const long Created = 1785035376;

    private static async Task<string[]> StreamAsync(
        IEnumerable<InferenceEvent> events,
        bool includeUsage = false)
    {
        var frames = new List<string>();
        await foreach (var frame in OpenAiChatTranslator
            .ToStream(Script(events), Id, Model, Created, includeUsage)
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

    private static InferenceEvent.Started Started()
        => new(Id, new ModelId { Name = Model }, DateTimeOffset.FromUnixTimeSeconds(Created));

    // ---- Framing -----------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_FramesEveryChunkAsAnSseDataEvent()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        foreach (var frame in frames)
        {
            Assert.StartsWith("data: ", frame);
            Assert.EndsWith("\n\n", frame);
        }
    }

    [TestMethod]
    public async Task ToStream_AlwaysEndsWithTheDoneMarker()
    {
        // A client waits for this frame to know the response finished rather than the connection
        // dropping. Ending the stream without it reports a transport fault instead of an answer.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("hi"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        Assert.AreEqual("data: [DONE]\n\n", frames[^1]);
    }

    [TestMethod]
    public async Task ToStream_OpensWithARoleOnlyChunk()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        StringAssert.Contains(frames[0], "\"delta\":{\"role\":\"assistant\"}");
        StringAssert.Contains(frames[0], "\"finish_reason\":null");
    }

    [TestMethod]
    public async Task ToStream_EmitsOneChunkPerTextDelta()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("He"),
            new InferenceEvent.TextDelta("llo"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        StringAssert.Contains(frames[1], "\"content\":\"He\"");
        StringAssert.Contains(frames[2], "\"content\":\"llo\"");
    }

    [TestMethod]
    public async Task ToStream_KeepsReasoningOnItsOwnField()
    {
        // Merged into content, a model's thinking becomes indistinguishable from its answer.
        var frames = await StreamAsync([Started(), new InferenceEvent.ReasoningDelta("thinking")]);

        StringAssert.Contains(frames[1], "\"reasoning_content\":\"thinking\"");
        Assert.DoesNotContain("\"content\"", frames[1]);
    }

    // ---- Tool calls --------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_AnnouncesAToolCallBeforeItsArguments()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "get_weather"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"city\""),
        ]);

        StringAssert.Contains(frames[1], "\"id\":\"call_a\"");
        StringAssert.Contains(frames[1], "\"type\":\"function\"");
        StringAssert.Contains(frames[1], "\"name\":\"get_weather\"");
        Assert.DoesNotContain("\"arguments\"", frames[1]);
    }

    [TestMethod]
    public async Task ToStream_SendsArgumentsAsIncrementalFragments()
    {
        // The fragments go out as they arrive. Buffering the whole call and emitting it once is
        // what makes streaming look broken to a client that renders arguments as they are produced
        // - ollama#9092, "enabling tools breaks stream=True".
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "f"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"city\":"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "\"Paris\"}"),
            new InferenceEvent.ToolCallCompleted("call_a"),
            new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
        ]);

        StringAssert.Contains(frames[2], "\"arguments\":\"{\\\"city\\\":\"");
        StringAssert.Contains(frames[3], "\"arguments\":\"\\\"Paris\\\"}\"");
    }

    [TestMethod]
    public async Task ToStream_GivesEachParallelCallItsOwnIndex()
    {
        // ollama#15457: every call carried index 0, which merges parallel calls into one on the
        // client and silently loses all but the last.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{}"),
        ]);

        StringAssert.Contains(frames[1], "\"index\":0");
        StringAssert.Contains(frames[2], "\"index\":1");

        // The argument fragments must land on the call they belong to, not on the most recent one.
        StringAssert.Contains(frames[3], "\"index\":1");
        StringAssert.Contains(frames[4], "\"index\":0");
    }

    [TestMethod]
    public async Task ToStream_ReportsToolCallsAsTheFinishReason()
    {
        // A client branches on this to decide whether to run a tool. Reporting "stop" for a turn
        // that asked for one makes the call silently ignored.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "f"),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, null),
        ]);

        StringAssert.Contains(frames[^2], "\"finish_reason\":\"tool_calls\"");
    }

    // ---- Finish reasons and usage ------------------------------------------------------------

    [TestMethod]
    [DataRow(InferenceFinishReason.Stop, "stop")]
    [DataRow(InferenceFinishReason.Length, "length")]
    [DataRow(InferenceFinishReason.ToolCalls, "tool_calls")]
    [DataRow(InferenceFinishReason.Cancelled, "stop")]
    public async Task ToStream_MapsEveryFinishReason(InferenceFinishReason reason, string expected)
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.Completed(reason, null)]);

        StringAssert.Contains(frames[^2], $"\"finish_reason\":\"{expected}\"");
    }

    [TestMethod]
    public async Task ToStream_PutsUsageInItsOwnChunkWithNoChoices()
    {
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(11, 7)),
            ],
            includeUsage: true);

        var usage = frames[^2];
        StringAssert.Contains(usage, "\"choices\":[]");
        StringAssert.Contains(usage, "\"prompt_tokens\":11");
        StringAssert.Contains(usage, "\"completion_tokens\":7");
        StringAssert.Contains(usage, "\"total_tokens\":18");
    }

    [TestMethod]
    public async Task ToStream_ReportsAPrefixCacheHitAsCachedTokens()
    {
        // The one observable that says prefix caching is working. The backend reports it as
        // `cache_n` in its own timings block; here it becomes the field OpenAI clients read.
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(
                    InferenceFinishReason.Stop,
                    new InferenceUsage(421, 8, CachedPromptTokens: 412)),
            ],
            includeUsage: true);

        StringAssert.Contains(frames[^2], "\"prompt_tokens_details\":{\"cached_tokens\":412}");
    }

    [TestMethod]
    public async Task ToStream_OmitsCachedTokensRatherThanReportingAHardZero()
    {
        // "Nothing was cached" and "nobody measured" are different statements, and only one of them
        // is something this daemon can make.
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(11, 7)),
            ],
            includeUsage: true);

        Assert.DoesNotContain("prompt_tokens_details", frames[^2]);
    }

    /// <summary>
    /// Published under llama-server's own field names, so a client already written against it finds
    /// what it looks for rather than a second spelling of the same fact. Pinned as exact bytes:
    /// this is the only channel a client has for throughput.
    /// </summary>
    [TestMethod]
    public async Task ToStream_PublishesTheTimingsBlockOnTheTrailingFrame()
    {
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(
                    InferenceFinishReason.Stop,
                    new InferenceUsage(421, 100, 412, 9, 90, 5_000)),
            ],
            includeUsage: true);

        var trailing = frames[^2];
        StringAssert.Contains(
            trailing,
            "\"timings\":{\"cache_n\":412,\"prompt_n\":9,\"prompt_ms\":90,\"prompt_per_second\":100,"
            + "\"predicted_n\":100,\"predicted_ms\":5000,\"predicted_per_second\":20}");
    }

    /// <summary>
    /// Upstream's two <c>per_token_ms</c> fields are reciprocals of the rates published here, and
    /// nothing in llama.cpp's own web UI, tests or benchmark script reads them. A field this
    /// surface emits is one it has to keep correct forever.
    /// </summary>
    [TestMethod]
    public async Task ToStream_DoesNotPublishTheReciprocalTimingFields()
    {
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(
                    InferenceFinishReason.Stop,
                    new InferenceUsage(421, 100, 412, 9, 90, 5_000)),
            ],
            includeUsage: true);

        Assert.DoesNotContain("per_token_ms", frames[^2]);
    }

    [TestMethod]
    public async Task ToStream_OmitsTheTimingsBlockWhenNoDurationWasMeasured()
    {
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(11, 7)),
            ],
            includeUsage: true);

        Assert.DoesNotContain("timings", frames[^2]);
    }

    /// <summary>
    /// The streamed and the complete shapes are one fact. Answering them from two code paths is how
    /// they come to disagree, so the non-streamed response carries the same block from the same
    /// function — and upstream publishes it on both shapes too.
    /// </summary>
    [TestMethod]
    public void ToCompletion_CarriesTheSameTimingsAsTheStream()
    {
        var (response, error) = OpenAiChatTranslator.ToCompletion(
            [
                Started(),
                new InferenceEvent.TextDelta("hi"),
                new InferenceEvent.Completed(
                    InferenceFinishReason.Stop,
                    new InferenceUsage(421, 100, 412, 9, 90, 5_000)),
            ],
            Id,
            Model,
            Created);

        Assert.IsNull(error);
        Assert.AreEqual(9, response!.Timings!.PromptTokens);
        Assert.AreEqual(90, response.Timings.PromptMilliseconds);
        Assert.AreEqual(20, response.Timings.PredictedPerSecond!.Value, 0.001);
    }

    /// <summary>
    /// A zero-length measurement makes upstream's unguarded quotient infinite, and
    /// <c>System.Text.Json</c> throws rather than writing one. The block is still published,
    /// because the durations themselves are a real measurement.
    /// </summary>
    [TestMethod]
    public async Task ToStream_OmitsARateItCannotDivideRatherThanFailing()
    {
        var frames = await StreamAsync(
            [
                Started(),
                new InferenceEvent.Completed(
                    InferenceFinishReason.Stop,
                    new InferenceUsage(11, 7, 0, 11, 0, 0)),
            ],
            includeUsage: true);

        var trailing = frames[^2];
        StringAssert.Contains(trailing, "\"prompt_ms\":0");
        Assert.DoesNotContain("per_second", trailing);
    }

    [TestMethod]
    public async Task ToStream_OmitsUsageWhenItWasNotAskedFor()
    {
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(11, 7)),
        ]);

        foreach (var frame in frames)
        {
            Assert.DoesNotContain("\"usage\"", frame);
        }
    }

    [TestMethod]
    public async Task ToStream_TerminatesProperlyWhenTheStreamFails()
    {
        // Once headers are out an error cannot become a status code, so it is delivered in the
        // stream - and the stream is still closed the way a client expects.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.TextDelta("partial"),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "worker died")),
        ]);

        StringAssert.Contains(frames[^2], "\"message\":\"worker died\"");
        Assert.AreEqual("data: [DONE]\n\n", frames[^1]);
    }

    [TestMethod]
    public async Task ToStream_ClosesAStreamThatEndedWithoutACompletion()
    {
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("hi")]);

        StringAssert.Contains(frames[^2], "\"finish_reason\":\"stop\"");
        Assert.AreEqual("data: [DONE]\n\n", frames[^1]);
    }

    // ---- Non-streaming -----------------------------------------------------------------------

    [TestMethod]
    public void ToCompletion_JoinsDeltasIntoOneMessage()
    {
        var (response, error) = OpenAiChatTranslator.ToCompletion(
            [
                Started(),
                new InferenceEvent.TextDelta("Hel"),
                new InferenceEvent.TextDelta("lo"),
                new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(3, 2)),
            ],
            Id,
            Model,
            Created);

        Assert.IsNull(error);
        Assert.IsNotNull(response);
        Assert.AreEqual("chat.completion", response.Object);
        Assert.AreEqual("Hello", response.Choices[0].Message.Content);
        Assert.AreEqual("assistant", response.Choices[0].Message.Role);
        Assert.AreEqual(5, response.Usage!.TotalTokens);
    }

    [TestMethod]
    public void ToCompletion_ReassemblesEachToolCallsArguments()
    {
        var (response, _) = OpenAiChatTranslator.ToCompletion(
            [
                Started(),
                new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
                new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
                new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"x\":"),
                new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"y\":2}"),
                new InferenceEvent.ToolCallArgumentsDelta("call_a", "1}"),
                new InferenceEvent.Completed(InferenceFinishReason.ToolCalls, null),
            ],
            Id,
            Model,
            Created);

        var calls = response!.Choices[0].Message.ToolCalls!;
        Assert.HasCount(2, calls);
        Assert.AreEqual("{\"x\":1}", calls[0].Function.Arguments);
        Assert.AreEqual("{\"y\":2}", calls[1].Function.Arguments);
        Assert.AreEqual("tool_calls", response.Choices[0].FinishReason);
    }

    // ---- Encoding ----------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_WritesNonAsciiTextVerbatim()
    {
        // The default .NET encoder escapes every non-ASCII character as \uXXXX, which roughly
        // triples a Chinese token stream on the wire and makes a frame unreadable while debugging.
        var frames = await StreamAsync([Started(), new InferenceEvent.TextDelta("你好，世界")]);

        StringAssert.Contains(frames[1], "\"content\":\"你好，世界\"");
        Assert.DoesNotContain("\\u4f60", frames[1]);
    }

    [TestMethod]
    public async Task ToStream_EscapesQuotesTheWayEveryOtherImplementationDoes()
    {
        // Tool arguments are JSON inside a JSON string, so this is the most quote-dense field on
        // the wire. \u0022 is valid but is what nothing else emits.
        var frames = await StreamAsync([
            Started(),
            new InferenceEvent.ToolCallStarted("call_a", 0, "f"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"city\":\"Paris\"}"),
        ]);

        StringAssert.Contains(frames[2], "\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"");
        Assert.DoesNotContain("\\u0022", frames[2]);
    }

    // ---- Reading requests --------------------------------------------------------------------

    [TestMethod]
    public void ToInferenceRequest_RefusesARequestWithNoMessages()
    {
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(new ChatCompletionRequestDto());

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "messages");
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsBothSpellingsOfTheTokenLimit()
    {
        // Clients send whichever their SDK version knows about; the newer one wins when both are.
        var older = OpenAiChatTranslator.ToInferenceRequest(Simple(request => request.MaxTokens = 64));
        var newer = OpenAiChatTranslator.ToInferenceRequest(Simple(request =>
        {
            request.MaxTokens = 64;
            request.MaxCompletionTokens = 128;
        }));

        Assert.AreEqual(64, older.Request!.Sampling!.MaxTokens);
        Assert.AreEqual(128, newer.Request!.Sampling!.MaxTokens);
    }

    [TestMethod]
    public void ToInferenceRequest_TreatsDeveloperAsASystemMessage()
    {
        var (request, _) = OpenAiChatTranslator.ToInferenceRequest(
            Simple(dto => dto.Messages![0].Role = "developer"));

        Assert.AreEqual(ChatRole.System, request!.Messages[0].Role);
    }

    [TestMethod]
    public void ToInferenceRequest_CarriesAnAssistantsEarlierToolCalls()
    {
        // Without this a tool conversation cannot continue past the first call: the turn that
        // requested the tool would be dropped from the history the model sees.
        var dto = Simple(request => request.Messages!.Add(new RequestMessageDto
        {
            Role = "assistant",
            ToolCalls =
            [
                new ResponseToolCallDto
                {
                    Index = 0,
                    Id = "call_a",
                    Type = "function",
                    Function = new ResponseFunctionDto { Name = "get_weather", Arguments = "{\"city\":\"Paris\"}" },
                },
            ],
        }));

        var (request, _) = OpenAiChatTranslator.ToInferenceRequest(dto);
        var calls = request!.Messages[1].ToolCalls!;

        Assert.HasCount(1, calls);
        Assert.AreEqual("call_a", calls[0].Id);
        Assert.AreEqual("get_weather", calls[0].ToolName);
        Assert.AreEqual("{\"city\":\"Paris\"}", calls[0].ArgumentsJson);
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsAStopSequenceGivenEitherWay()
    {
        var single = OpenAiChatTranslator.ToInferenceRequest(
            Simple(request => request.Stop = System.Text.Json.JsonDocument.Parse("\"END\"").RootElement));

        var many = OpenAiChatTranslator.ToInferenceRequest(
            Simple(request => request.Stop = System.Text.Json.JsonDocument.Parse("[\"A\",\"B\"]").RootElement));

        CollectionAssert.AreEqual(new[] { "END" }, single.Request!.Sampling!.StopSequences.ToArray());
        CollectionAssert.AreEqual(new[] { "A", "B" }, many.Request!.Sampling!.StopSequences.ToArray());
    }

    [TestMethod]
    public void ToInferenceRequest_MapsResponseFormatToAnOutputConstraint()
    {
        var json = OpenAiChatTranslator.ToInferenceRequest(
            Simple(request => request.ResponseFormat = new RequestResponseFormatDto { Type = "json_object" }));

        var schema = OpenAiChatTranslator.ToInferenceRequest(Simple(request =>
            request.ResponseFormat = new RequestResponseFormatDto
            {
                Type = "json_schema",
                JsonSchema = new RequestJsonSchemaDto
                {
                    Schema = System.Text.Json.JsonDocument.Parse("{\"type\":\"object\"}").RootElement,
                },
            }));

        Assert.IsInstanceOfType<OutputConstraint.Json>(json.Request!.Constraint);
        Assert.IsInstanceOfType<OutputConstraint.JsonSchema>(schema.Request!.Constraint);
    }

    // ---- Grammar -----------------------------------------------------------------------------

    [TestMethod]
    public void ToInferenceRequest_ReadsAGrammarIntoTheConstraint()
    {
        // llama-server reads this exact field on this exact route and enforces it at the sampler,
        // so dropping it here would answer a constrained request with unconstrained prose.
        const string Gbnf = "root ::= \"yes\" | \"no\"";

        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(
            Simple(body => body.Grammar = Gbnf));

        Assert.IsNull(rejection);
        var grammar = (OutputConstraint.Grammar)request!.Constraint!;
        Assert.AreEqual(Gbnf, grammar.Gbnf);
    }

    [TestMethod]
    public void ToInferenceRequest_TreatsAnEmptyGrammarAsAbsent()
    {
        // An empty string is how a client spells "no grammar", and it is what the worker treats as
        // absent. Refusing it would reject a request that asked for nothing unusual.
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(
            Simple(body => body.Grammar = string.Empty));

        Assert.IsNull(rejection);
        Assert.IsNull(request!.Constraint);
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAGrammarAlongsideAResponseFormat()
    {
        // The worker refuses this combination itself ("Cannot use both json_schema and grammar"),
        // so the choice is only whether the caller hears it from us or from a process it does not
        // know about.
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Grammar = "root ::= \"yes\"";
            body.ResponseFormat = new RequestResponseFormatDto { Type = "json_object" };
        }));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "grammar");
        StringAssert.Contains(rejection!, "response_format");
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsAGrammarAlongsideAPlainTextResponseFormat()
    {
        // 'text' is the absence of a constraint, not a competing one.
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Grammar = "root ::= \"yes\"";
            body.ResponseFormat = new RequestResponseFormatDto { Type = "text" };
        }));

        Assert.IsNull(rejection);
        Assert.IsInstanceOfType<OutputConstraint.Grammar>(request!.Constraint);
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAGrammarAlongsideTools()
    {
        // A grammar fixes the shape of the whole response, which leaves no room for a tool call.
        // The worker's own message is "Cannot use custom grammar constraints with tools."
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(Simple(body =>
        {
            body.Grammar = "root ::= \"yes\"";
            body.Tools =
            [
                new RequestToolDto
                {
                    Type = "function",
                    Function = new RequestFunctionDto { Name = "get_weather", Description = "w" },
                },
            ];
        }));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "grammar");
        StringAssert.Contains(rejection!, "tools");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAJsonSchemaWithNoSchema()
    {
        // Same defect as a dropped grammar wearing a different hat: the caller asked for a shape
        // and would have received prose. The Responses surface already refuses this exact case.
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(
            Simple(body => body.ResponseFormat = new RequestResponseFormatDto { Type = "json_schema" }));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "schema");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAnUnknownResponseFormatType()
    {
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(
            Simple(body => body.ResponseFormat = new RequestResponseFormatDto { Type = "yaml_object" }));

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "yaml_object");
    }

    [TestMethod]
    [DataRow(null)]
    [DataRow("null")]
    [DataRow("\"auto\"")]
    [DataRow("\"none\"")]
    public void ToInferenceRequest_ReadsToolChoiceFromTheWireWithoutLosingHistory(string? choice)
    {
        var json = """
            {
              "model":"test",
              "messages":[
                {"role":"user","content":"weather?"},
                {"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"17C"}
              ],
              "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]
            }
            """;
        if (choice is not null)
        {
            json = json.Insert(json.LastIndexOf('}'), ",\"tool_choice\":" + choice);
        }

        var dto = System.Text.Json.JsonSerializer.Deserialize(json, OpenAiJsonContext.Default.ChatCompletionRequestDto)!;
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(dto);

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
        Assert.AreEqual(choice == "\"none\"" ? 0 : 1, request.Tools?.Count ?? 0);
        Assert.AreEqual("call_1", request.Messages[1].ToolCalls!.Single().Id);
        Assert.AreEqual("get_weather", request.Messages[1].ToolCalls!.Single().ToolName);
        Assert.AreEqual("call_1", request.Messages[2].ToolCallId);
        Assert.AreEqual("17C", ((ContentPart.Text)request.Messages[2].Content[0]).Value);
    }

    [TestMethod]
    [DataRow("\"required\"")]
    [DataRow("{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}")]
    [DataRow("\"unknown\"")]
    [DataRow("42")]
    public void ToInferenceRequest_RefusesInvalidOrUnmatchedToolChoice(string choice)
    {
        var dto = Simple(body => body.ToolChoice = System.Text.Json.JsonDocument.Parse(choice).RootElement);
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(dto);

        Assert.IsNull(request);
        StringAssert.Contains(rejection!, "'tool_choice'");
    }

    [TestMethod]
    public void ToInferenceRequest_TranslatesRequiredAndNamedToolChoiceAndReasoningControls()
    {
        var requiredDto = Simple(body =>
        {
            body.Tools = [new RequestToolDto { Function = new RequestFunctionDto { Name = "get_weather" } }];
            body.ToolChoice = System.Text.Json.JsonDocument.Parse("\"required\"").RootElement;
            body.ReasoningEffort = "xhigh";
            body.ReasoningBudgetTokens = 4096;
        });
        var (requiredReq, requiredErr) = OpenAiChatTranslator.ToInferenceRequest(requiredDto);
        Assert.IsNull(requiredErr);
        Assert.IsInstanceOfType<ToolChoice.Required>(requiredReq!.ToolChoice);
        Assert.AreEqual("xhigh", requiredReq.Sampling!.ReasoningEffort);
        Assert.AreEqual(4096, requiredReq.Sampling.ReasoningBudgetTokens);

        var namedDto = Simple(body =>
        {
            body.Tools =
            [
                new RequestToolDto { Function = new RequestFunctionDto { Name = "get_weather" } },
                new RequestToolDto { Function = new RequestFunctionDto { Name = "get_time" } },
            ];
            body.ToolChoice = System.Text.Json.JsonDocument.Parse("{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}").RootElement;
        });
        var (namedReq, namedErr) = OpenAiChatTranslator.ToInferenceRequest(namedDto);
        Assert.IsNull(namedErr);
        Assert.AreEqual(new ToolChoice.Named("get_weather"), namedReq!.ToolChoice);

        var workerPayload = System.Text.Json.JsonSerializer.Serialize(
            Rodel.Inference.Runtime.LlamaCpp.LlamaServerWorker.BuildRequest(namedReq with { Sampling = requiredReq.Sampling }),
            Rodel.Inference.Runtime.LlamaCpp.LlamaServerRequestContext.Default.ChatRequestDto);
        StringAssert.Contains(workerPayload, "\"tool_choice\":\"required\"");
        StringAssert.Contains(workerPayload, "\"name\":\"get_weather\"");
        Assert.IsFalse(workerPayload.Contains("\"name\":\"get_time\"", StringComparison.Ordinal));
        StringAssert.Contains(workerPayload, "\"reasoning_effort\":\"xhigh\"");
        StringAssert.Contains(workerPayload, "\"reasoning_budget_tokens\":4096");

        // Duplicate tool names are rejected regardless of tool_choice (omitted, auto, required, or named).
        var duplicateAutoDto = Simple(body =>
        {
            body.Tools =
            [
                new RequestToolDto { Function = new RequestFunctionDto { Name = "get_weather" } },
                new RequestToolDto { Function = new RequestFunctionDto { Name = "get_weather" } },
            ];
        });
        Assert.IsNotNull(OpenAiChatTranslator.ToInferenceRequest(duplicateAutoDto).Rejection);
        Assert.ThrowsExactly<ArgumentException>(() => Rodel.Inference.Runtime.LlamaCpp.LlamaServerWorker.BuildRequest(
            new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "hi")],
                Tools:
                [
                    new ToolDefinition("lookup", "a", "{}"),
                    new ToolDefinition("lookup", "b", "{}"),
                ])));
        Assert.ThrowsExactly<ArgumentException>(() => Rodel.Inference.Runtime.LlamaCpp.LlamaServerWorker.BuildRequest(
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hi")]) { ToolChoice = new ToolChoice.Required() }));

        Assert.IsNotNull(OpenAiChatTranslator.ToInferenceRequest(Simple(b => b.ReasoningEffort = "   ")).Rejection);
        Assert.IsNotNull(OpenAiChatTranslator.ToInferenceRequest(Simple(b => b.ReasoningBudgetTokens = -2)).Rejection);
    }

    [TestMethod]
    public void ToInferenceRequest_AllowsGrammarWhenToolChoiceNoneWithholdsTools()
    {
        var dto = Simple(body =>
        {
            body.ToolChoice = System.Text.Json.JsonDocument.Parse("\"none\"").RootElement;
            body.Tools = [new RequestToolDto { Function = new RequestFunctionDto { Name = "get_weather" } }];
            body.Grammar = "root ::= \"yes\"";
        });
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(dto);

        Assert.IsNull(rejection);
        Assert.IsNull(request!.Tools);
        Assert.IsInstanceOfType<OutputConstraint.Grammar>(request.Constraint);
    }

    // ---- Cancellation ------------------------------------------------------------------------

    [TestMethod]
    public async Task ToStream_StopsProducingFramesWhenTheCallerDisconnects()
    {
        // A client that has gone away is not waiting for a terminal frame, and continuing to render
        // would keep a worker slot busy producing tokens nobody receives.
        using var cancellation = new CancellationTokenSource();
        var frames = new List<string>();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var frame in OpenAiChatTranslator.ToStream(
                Endless(cancellation),
                Id,
                Model,
                Created,
                includeUsage: false,
                cancellation.Token).ConfigureAwait(false))
            {
                frames.Add(frame);
            }
        });

        // It stopped where the cancellation happened rather than draining the source first.
        Assert.IsLessThan(6, frames.Count);
        Assert.DoesNotContain("data: [DONE]\n\n", frames);
    }

    // ---- Malformed JSON shapes, UTF-8 SSE parity & allocation budget -------------------------

    [TestMethod]
    [DataRow("""{"model":"m","messages":[null]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[null]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"assistant","tool_calls":[null]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":null}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[null]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[123]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":123}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":123}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":"flat"}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":123}}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":123}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":123,"data":"AA=="}}]}]}""")]
    [DataRow("""{"model":"m","messages":[{"role":"user","content":123}]}""")]
    public void ToInferenceRequest_RejectsWronglyTypedJsonShapesWithoutThrowing(string json)
    {
        var dto = JsonSerializer.Deserialize(json, OpenAiJson.Request)!;
        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(dto);

        Assert.IsNull(request);
        Assert.IsFalse(string.IsNullOrWhiteSpace(rejection));
    }

    [TestMethod]
    public async Task WriteStreamAsync_MatchesToStreamByteForByteAndMeetsAllocationBudget()
    {
        InferenceEvent[] richScript =
        [
            Started(),
            new InferenceEvent.ReasoningDelta("考虑中"),
            new InferenceEvent.TextDelta("Hello \"world\" 你好"),
            new InferenceEvent.ToolCallStarted("call_a", 0, "first"),
            new InferenceEvent.ToolCallStarted("call_b", 1, "second"),
            new InferenceEvent.ToolCallArgumentsDelta("call_b", "{\"b\":2}"),
            new InferenceEvent.ToolCallArgumentsDelta("call_a", "{\"a\":1}"),
            new InferenceEvent.Completed(
                InferenceFinishReason.ToolCalls,
                new InferenceUsage(421, 100, 412, 9, 90, 5_000)),
        ];

        var expectedText = string.Concat(await StreamAsync(richScript, includeUsage: true).ConfigureAwait(false));
        using var ms = new MemoryStream();
        var pipeWriter = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await OpenAiChatTranslator.WriteStreamAsync(
            Script(richScript),
            pipeWriter,
            Id,
            Model,
            Created,
            includeUsage: true).ConfigureAwait(false);
        await pipeWriter.CompleteAsync().ConfigureAwait(false);

        Assert.AreEqual(expectedText, Encoding.UTF8.GetString(ms.ToArray()));

        InferenceEvent[] errorScript =
        [
            Started(),
            new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.WorkerCrashed, "died")),
        ];
        var expectedErr = string.Concat(await StreamAsync(errorScript, includeUsage: false).ConfigureAwait(false));
        using var errMs = new MemoryStream();
        var errWriter = PipeWriter.Create(errMs, new StreamPipeWriterOptions(leaveOpen: true));
        await OpenAiChatTranslator.WriteStreamAsync(
            Script(errorScript),
            errWriter,
            Id,
            Model,
            Created,
            includeUsage: false).ConfigureAwait(false);
        await errWriter.CompleteAsync().ConfigureAwait(false);
        Assert.AreEqual(expectedErr, Encoding.UTF8.GetString(errMs.ToArray()));

        const int DeltaCount = 2_000;
        var deltas = new InferenceEvent[DeltaCount + 2];
        deltas[0] = Started();
        for (var i = 0; i < DeltaCount; i++)
        {
            deltas[i + 1] = new InferenceEvent.TextDelta("token ");
        }

        deltas[^1] = new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(10, DeltaCount));

        // Warm up JIT and static initializers.
        var sink = new ReusablePipeWriter();
        await OpenAiChatTranslator.WriteStreamAsync(
            SyncScript(deltas),
            sink,
            Id,
            Model,
            Created,
            includeUsage: false).ConfigureAwait(false);

        var beforeUtf8 = GC.GetAllocatedBytesForCurrentThread();
        await OpenAiChatTranslator.WriteStreamAsync(
            SyncScript(deltas),
            sink,
            Id,
            Model,
            Created,
            includeUsage: false).ConfigureAwait(false);
        var utf8BytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeUtf8) / (double)DeltaCount;

        // Direct UTF-8 SSE writes into a single request-scoped buffer with near-zero per-delta allocations.
        Assert.IsLessThan(128.0, utf8BytesPerDelta, $"Direct UTF-8 SSE allocated {utf8BytesPerDelta:F1} B/delta.");

        await foreach (var _ in OpenAiChatTranslator.ToStream(
            SyncScript(deltas), Id, Model, Created, includeUsage: false).ConfigureAwait(false))
        {
        }

        var beforeStrings = GC.GetAllocatedBytesForCurrentThread();
        await foreach (var _ in OpenAiChatTranslator.ToStream(
            SyncScript(deltas), Id, Model, Created, includeUsage: false).ConfigureAwait(false))
        {
        }

        var stringBytesPerDelta = (GC.GetAllocatedBytesForCurrentThread() - beforeStrings) / (double)DeltaCount;
        Assert.IsLessThan(420.0, stringBytesPerDelta, $"String ToStream allocated {stringBytesPerDelta:F1} B/delta.");
    }

#pragma warning disable CS1998 // Synchronous IAsyncEnumerable avoids Task.Yield scheduling allocations in budget assertions.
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

    private static ChatCompletionRequestDto Simple(Action<ChatCompletionRequestDto>? configure = null)
    {
        var request = new ChatCompletionRequestDto
        {
            Model = Model,
            Messages =
            [
                new RequestMessageDto
                {
                    Role = "user",
                    Content = System.Text.Json.JsonDocument.Parse("\"hello\"").RootElement,
                },
            ],
        };

        configure?.Invoke(request);
        return request;
    }
}
