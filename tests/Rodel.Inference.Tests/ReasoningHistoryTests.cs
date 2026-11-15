// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;
using Rodel.Inference.Server;
using System.Text;
using System.Text.Json;
using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference.Tests;

/// <summary>Request replay must preserve what the preceding response actually produced.</summary>
[TestClass]
public sealed class ReasoningHistoryTests
{
    [TestMethod]
    public void Meai_ReplaysReasoningAlongsideVisibleTextAndToolCalls()
    {
        var request = ChatRequestTranslator.ToRequest(
            [new MeaiChatMessage(MeaiChatRole.Assistant,
            [
                new TextReasoningContent("Need "),
                new TextReasoningContent("the inventory."),
                new TextContent("Checking."),
                new FunctionCallContent("call-1", "inventory", new Dictionary<string, object?> { ["limit"] = 2 }),
            ])],
            new ChatOptions { TopK = 20, FrequencyPenalty = 0.4f });

        var message = request.Messages.Single();
        Assert.AreEqual("Need the inventory.", message.ReasoningContent);
        Assert.AreEqual("Checking.", ((ContentPart.Text)message.Content.Single()).Value);
        Assert.AreEqual("call-1", message.ToolCalls!.Single().Id);
        Assert.AreEqual(20, request.Sampling!.TopK);
        Assert.AreEqual(0.4f, request.Sampling.FrequencyPenalty);
        Assert.IsNull(request.Sampling.RepeatPenalty);
    }

    [TestMethod]
    public void Meai_KeepsAReasoningOnlyMessage()
    {
        var request = ChatRequestTranslator.ToRequest(
            [new MeaiChatMessage(MeaiChatRole.Assistant, [new TextReasoningContent("Still working.")])], null);

        Assert.AreEqual("Still working.", request.Messages.Single().ReasoningContent);
    }

    [TestMethod]
    public void Meai_KeepsReasoningWhenTheMessageContainsMedia()
    {
        var request = ChatRequestTranslator.ToRequest(
            [new MeaiChatMessage(MeaiChatRole.Assistant,
            [
                new TextReasoningContent("Inspecting."),
                new DataContent(new byte[] { 1, 2 }, "image/png"),
                new TextContent("An image."),
            ])], null);

        var message = request.Messages.Single();
        Assert.AreEqual("Inspecting.", message.ReasoningContent);
        Assert.IsInstanceOfType<ContentPart.Image>(message.Content[0]);
    }

    [TestMethod]
    public async Task Client_AndDaemon_AndWorkerPreserveTheCompleteRequest()
    {
        var request = new InferenceRequest(
        [
            ChatMessage.FromText(ChatRole.User, "Check the inventory."),
            new ChatMessage(ChatRole.Assistant, [new ContentPart.Text("Checking.")],
                ToolCalls: [new ToolCall("call-1", "inventory", "{\"limit\":2}")])
            { ReasoningContent = "Need the current inventory.\nThen compare." },
            new ChatMessage(ChatRole.Tool, [new ContentPart.Text("{\"count\":2}")], "call-1"),
        ],
        new SamplingOptions
        {
            Temperature = 0.3f,
            TopP = 0.95f,
            TopK = 20,
            MaxTokens = 512,
            RepeatPenalty = 1.1f,
            FrequencyPenalty = 0.4f,
            Seed = 42,
            StopSequences = ["END"],
        });

        var (canonical, body) = await RoundTripAsync(request);
        var assistant = canonical.Messages[1];
        Assert.AreEqual(request.Messages[1].ReasoningContent, assistant.ReasoningContent);
        Assert.AreEqual("Checking.", ((ContentPart.Text)assistant.Content.Single()).Value);
        Assert.AreEqual("call-1", assistant.ToolCalls!.Single().Id);
        Assert.AreEqual("{\"limit\":2}", assistant.ToolCalls!.Single().ArgumentsJson);
        Assert.AreEqual("call-1", canonical.Messages[2].ToolCallId);
        Assert.AreEqual(20, canonical.Sampling!.TopK);
        Assert.AreEqual(1.1f, canonical.Sampling.RepeatPenalty);
        Assert.AreEqual(0.4f, canonical.Sampling.FrequencyPenalty);

        using var worker = JsonDocument.Parse(JsonSerializer.Serialize(
            LlamaServerWorker.BuildRequest(canonical), LlamaServerRequestContext.Default.ChatRequestDto));
        var root = worker.RootElement;
        Assert.AreEqual(assistant.ReasoningContent, root.GetProperty("messages")[1].GetProperty("reasoning_content").GetString());
        Assert.AreEqual("Checking.", root.GetProperty("messages")[1].GetProperty("content").GetString());
        Assert.AreEqual(20, root.GetProperty("top_k").GetInt32());
        Assert.AreEqual(1.1f, root.GetProperty("repeat_penalty").GetSingle());
        Assert.AreEqual(0.4f, root.GetProperty("frequency_penalty").GetSingle());
        Assert.AreEqual(0.3f, root.GetProperty("temperature").GetSingle());
        Assert.AreEqual(0.95f, root.GetProperty("top_p").GetSingle());
        Assert.AreEqual(512, root.GetProperty("max_tokens").GetInt32());
        Assert.AreEqual(42UL, root.GetProperty("seed").GetUInt64());
        Assert.AreEqual("END", root.GetProperty("stop")[0].GetString());
        StringAssert.Contains(body, "\"reasoning_content\"");
    }

    [TestMethod]
    public async Task UnsetFields_RemainOmittedOnBothWires()
    {
        var (canonical, body) = await RoundTripAsync(new InferenceRequest([ChatMessage.FromText(ChatRole.User, "Hello.")]));
        var worker = JsonSerializer.Serialize(LlamaServerWorker.BuildRequest(canonical), LlamaServerRequestContext.Default.ChatRequestDto);
        foreach (var json in new[] { body, worker })
        {
            using var parsed = JsonDocument.Parse(json);
            Assert.IsFalse(parsed.RootElement.TryGetProperty("top_k", out _));
            Assert.IsFalse(parsed.RootElement.TryGetProperty("repeat_penalty", out _));
            Assert.IsFalse(parsed.RootElement.TryGetProperty("frequency_penalty", out _));
            Assert.IsFalse(parsed.RootElement.GetProperty("messages")[0].TryGetProperty("reasoning_content", out _));
        }
    }

    [TestMethod]
    public void Profiles_DoNotConfusePenaltyKinds()
    {
        var merged = ProfileApplication.Merge(
            new SamplingOptions { RepeatPenalty = 1.1f, FrequencyPenalty = 0.2f },
            new SamplingOptions { FrequencyPenalty = 0f });
        Assert.AreEqual(1.1f, merged!.RepeatPenalty);
        Assert.AreEqual(0f, merged.FrequencyPenalty);
        var fallback = ProfileApplication.Merge(merged, new SamplingOptions { Temperature = 0.3f });
        Assert.AreEqual(0f, fallback!.FrequencyPenalty);
    }

    [TestMethod]
    public void Anthropic_KeepsThinkingWithToolsAndIgnoresOnlyOpaqueRedactedState()
    {
        var body = JsonSerializer.Deserialize("""
            {"model":"test","max_tokens":32,"messages":[{"role":"assistant","content":[
              {"type":"thinking","thinking":"First. "},
              {"type":"thinking","thinking":"Second."},
              {"type":"redacted_thinking","data":"opaque"},
              {"type":"tool_use","id":"call-1","name":"inventory","input":{}}
            ]}]}
            """, AnthropicJsonContext.Default.AnthropicMessagesRequestDto);
        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(body!);
        Assert.IsNull(rejection);
        Assert.AreEqual("First. Second.", request!.Messages.Single().ReasoningContent);
        Assert.AreEqual("call-1", request.Messages.Single().ToolCalls!.Single().Id);
    }

    [TestMethod]
    public void Responses_ReassemblesReasoningTextAndParallelCallsWithinEachTurn()
    {
        var body = JsonSerializer.Deserialize("""
            {"model":"test","input":[
              {"role":"user","content":"Check."},
              {"type":"reasoning","content":[{"type":"reasoning_text","text":"Need data. "},{"type":"reasoning_text","text":"Now."}],"summary":[]},
              {"role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
              {"type":"function_call","call_id":"one","name":"inventory","arguments":"{}"},
              {"type":"function_call","call_id":"two","name":"status","arguments":"{}"},
              {"type":"function_call_output","call_id":"one","output":"1"},
              {"type":"function_call_output","call_id":"two","output":"ok"},
              {"type":"reasoning","content":[{"type":"reasoning_text","text":"Ready."}]},
              {"role":"assistant","content":[{"type":"output_text","text":"Done."}]}
            ]}
            """, ResponsesJsonContext.Default.ResponsesRequestDto);
        var (request, _, rejection) = ResponsesTranslator.ToInferenceRequest(body!, "response-test", 0);
        Assert.IsNull(rejection);
        Assert.AreEqual(5, request!.Messages.Count);
        Assert.AreEqual("Need data. Now.", request.Messages[1].ReasoningContent);
        Assert.AreEqual("Checking.", ((ContentPart.Text)request.Messages[1].Content.Single()).Value);
        Assert.AreEqual(2, request.Messages[1].ToolCalls!.Count);
        Assert.AreEqual("one", request.Messages[2].ToolCallId);
        Assert.AreEqual("Ready.", request.Messages[4].ReasoningContent);
        Assert.AreEqual("Done.", ((ContentPart.Text)request.Messages[4].Content.Single()).Value);
    }

    [TestMethod]
    public void Responses_KeepsReasoningOnlyHistory()
    {
        var body = JsonSerializer.Deserialize("""
            {"model":"test","input":[{"type":"reasoning","content":[{"type":"reasoning_text","text":"One."}]},
              {"type":"reasoning","content":[{"type":"reasoning_text","text":"Two."}]}]}
            """, ResponsesJsonContext.Default.ResponsesRequestDto);
        var (request, _, rejection) = ResponsesTranslator.ToInferenceRequest(body!, "response-test", 0);
        Assert.IsNull(rejection);
        Assert.AreEqual("One.Two.", request!.Messages.Single().ReasoningContent);
    }

    [TestMethod]
    public void Onnx_MessageJsonCarriesReasoningToTheModelsOwnTemplate()
    {
        var messages = new[] { new OnnxGenAiChatMessageDto("assistant", "Done.") { ReasoningContent = "Prior reasoning." } };
        using var parsed = JsonDocument.Parse(OnnxGenAiProtocol.WriteMessages(messages));
        Assert.AreEqual("Prior reasoning.", parsed.RootElement[0].GetProperty("reasoning_content").GetString());
        Assert.AreEqual("Done.", parsed.RootElement[0].GetProperty("content").GetString());
    }

    private static async Task<(InferenceRequest Request, string Body)> RoundTripAsync(InferenceRequest request)
    {
        using var handler = new CaptureHandler();
        using var http = new HttpClient(handler);
        await using var session = ClientSession.Create(new Uri("http://127.0.0.1:11922/"), null, http, ownsHttp: false);
        await foreach (var _ in session.InferAsync("test", request))
        {
        }

        var parsed = JsonSerializer.Deserialize(handler.Body!, OpenAiJsonContext.Default.ChatCompletionRequestDto);
        var (canonical, rejection) = OpenAiChatTranslator.ToInferenceRequest(parsed!);
        Assert.IsNull(rejection);
        Assert.IsNotNull(canonical);
        return (canonical, handler.Body!);
    }

    private sealed class CaptureHandler : HttpMessageHandler
    {
        public string? Body { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Body = await request.Content!.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
            return new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent("data: [DONE]\n\n", Encoding.UTF8, "text/event-stream"),
            };
        }
    }
}
