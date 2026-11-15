// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Runtime.Onnx;
using Rodel.Inference.Server;
using System.Text.Json;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class SpeculativeDecodingTests
{
    [TestMethod]
    public void Ngram_UsesItsOwnLengthParameterAndChangesWorkerIdentity()
    {
        var normal = new ModelLoadOptions();
        var speculative = normal with { Speculation = new SpeculationOptions { MaxDraftTokens = 32 } };
        var args = LlamaServerArguments.Build("model.gguf", 1234, "secret", speculative);
        StringAssert.Contains(string.Join(' ', args), "--spec-type ngram-simple --spec-ngram-simple-size-m 32 --slots");
        Assert.IsFalse(args.Contains("--spec-draft-n-max"));
        Assert.IsFalse(SchedulerPolicy.CanReuse(normal, speculative, out _));
        Assert.IsFalse(SchedulerPolicy.CanReuse(speculative, speculative with { Speculation = new SpeculationOptions { MaxDraftTokens = 64 } }, out _));
        Assert.IsTrue(SchedulerPolicy.CanReuse(speculative, speculative with { KeepAlive = TimeSpan.Zero }, out _));
    }

    [TestMethod]
    public void Profile_ExpressesFp8AndNgramWithoutExtraCliFlags()
    {
        Assert.IsTrue(ProfileDocument.TryParse("code", "---\nmodel: hf:org/model:Q4_0\nkvCache: f8_e4m3\nspeculation: ngram-simple\nspeculationMaxTokens: 32\n---\n", out var profile, out var error), error?.Message);
        Assert.AreEqual(KvCacheType.F8_E4M3, profile.Load.KvCacheType);
        Assert.AreEqual(32, profile.Load.Speculation!.MaxDraftTokens);
        Assert.IsFalse(ProfileDocument.TryParse("bad", "---\nmodel: test\nspeculationMaxTokens: 2\n---", out _, out _));
        Assert.IsFalse(ProfileDocument.TryParse("bad", "---\nmodel: test\nspeculation: ngram-simple\nspeculationMaxTokens: 0\n---", out _, out _));
        Assert.IsFalse(ProfileDocument.TryParse("bad", "---\nmodel: test\nspeculation: ngram-simple\nspeculationMaxTokens: 1025\n---", out _, out _));
        new SpeculationOptions { MaxDraftTokens = 1024 }.Validate();
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new SpeculationOptions { MaxDraftTokens = 1025 }.Validate());
    }

    [TestMethod]
    public void Fp8_PricesOneByteElementsAndKeepsQ4Remedies()
    {
        var model = FitFixtures.Model();
        var f16 = new ModelLoadOptions { ContextLength = 8192 };
        var fp8 = f16 with { KvCacheType = KvCacheType.F8_E4M3 };
        Assert.AreEqual(LlamaCppMemoryEstimator.KvCacheBytes(model, f16, 8192) / 2,
            LlamaCppMemoryEstimator.KvCacheBytes(model, fp8, 8192));
        var args = LlamaServerArguments.Build("model.gguf", 1234, "secret", fp8);
        StringAssert.Contains(string.Join(' ', args), "--cache-type-k f8_e4m3 --cache-type-v f8_e4m3 --flash-attn on");
        var hardware = FitFixtures.Gpu(5 * FitFixtures.Gib);
        var plan = ModelFitPlanner.Plan(new EstimatingRuntime(hardware), model, fp8, hardware);
        Assert.IsTrue(plan.Remedies.Any(remedy => remedy.Kind == FitRemedyKind.KvCacheType && remedy.Options.KvCacheType == KvCacheType.Q4_0));
    }

    [TestMethod]
    public void Ngram_EstimateIsAKnownFloorAndOtherBackendsRefuseIt()
    {
        var options = new ModelLoadOptions { Speculation = new SpeculationOptions() };
        var plain = LlamaCppMemoryEstimator.Estimate(FitFixtures.Model(), new ModelLoadOptions(), FitFixtures.Gpu(16 * FitFixtures.Gib));
        var estimate = LlamaCppMemoryEstimator.Estimate(FitFixtures.Model(), options, FitFixtures.Gpu(16 * FitFixtures.Gib));
        Assert.IsFalse(estimate.IsComplete);
        Assert.AreEqual(plain.TotalBytes, estimate.TotalBytes);
        StringAssert.Contains(OnnxGenAiRuntime.DescribeUnsupportedLoadOptions(options)!, "Speculative");
        StringAssert.Contains(AudioCppRuntime.DescribeUnsupportedLoadOptions(options with { Purpose = WorkerPurpose.Synthesize })!, "Speculative");
        Assert.ThrowsExactly<ArgumentException>(() => LlamaServerArguments.Build("model.gguf", 1234, "key", options with { Purpose = WorkerPurpose.Embed }));
    }

    [TestMethod]
    [DataRow("[]", false)]
    [DataRow("[{\"speculative\":true}]", true)]
    [DataRow("[{\"speculative\":true},{\"speculative\":false}]", false)]
    [DataRow("[{}]", false)]
    public void Readiness_RequiresActualSpeculationOnEverySlot(string json, bool expected)
    {
        using var document = JsonDocument.Parse(json);
        Assert.AreEqual(expected, LlamaServerCapabilities.HasSpeculativeSlots(document.RootElement));
    }

    [TestMethod]
    public async Task DraftCounters_SurviveWorkerDaemonAndClientExactlyOnce()
    {
        const string sse = "data: {\"id\":\"a\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5},\"timings\":{\"draft_n\":20,\"draft_n_accepted\":15,\"predicted_ms\":100}}\n\ndata: [DONE]\n";
        using var reader = new StringReader(sse);
        var events = new List<InferenceEvent>();
        await foreach (var item in LlamaServerStreamReader.ReadAsync(reader, new ModelId { Name = "model" })) events.Add(item);
        var usage = events.OfType<InferenceEvent.Completed>().Single().Usage!.Value;
        Assert.AreEqual(0.75, usage.DraftAcceptanceRate);
        var sdkUsage = new Microsoft.Extensions.AI.UsageDetails().Record(usage).ToInferenceUsage();
        Assert.AreEqual(20, sdkUsage.DraftTokens);
        Assert.AreEqual(15, sdkUsage.AcceptedDraftTokens);
        var wire = OpenAiChatTranslator.ToStream(Script(events), "a", "model", 0, includeUsage: true);
        var client = new OpenAiEventReader();
        var returned = new List<InferenceEvent>();
        await foreach (var frame in wire)
        {
            foreach (var line in frame.Split('\n').Where(line => line.StartsWith("data: ", StringComparison.Ordinal) && line != "data: [DONE]"))
                returned.AddRange(client.Read(line[6..]));
        }
        returned.AddRange(client.Complete(true));
        Assert.AreEqual(usage, returned.OfType<InferenceEvent.Completed>().Single().Usage!.Value);
        var session = SessionUsage.Empty.Add(usage);
        Assert.AreEqual(20, session.DraftTokens);
        Assert.AreEqual(15, session.AcceptedDraftTokens);
        Assert.IsTrue(SessionUsageView.Rows(session).Count > 3);
        Assert.IsNull(new InferenceUsage { DraftTokens = 0, AcceptedDraftTokens = 0 }.DraftAcceptanceRate);
        Assert.IsNull(new InferenceUsage { DraftTokens = 1, AcceptedDraftTokens = 2 }.DraftAcceptanceRate);
        var partial = SessionUsage.Empty.Add(new InferenceUsage { DraftTokens = 20 })
            .Add(new InferenceUsage { AcceptedDraftTokens = 15 })
            .Add(new InferenceUsage { DraftTokens = 2, AcceptedDraftTokens = 3 });
        Assert.IsNull(partial.DraftTokens);
        Assert.IsNull(partial.AcceptedDraftTokens);
        var valid = partial.Add(usage);
        Assert.AreEqual(20, valid.DraftTokens);
        Assert.AreEqual(15, valid.AcceptedDraftTokens);
    }

    [TestMethod]
    [DataRow(1UL)]
    [DataRow(64UL)]
    public void Ngram_LowerBoundNeverClaimsFitOrOffersNumericRemedies(ulong memoryGib)
    {
        var hardware = FitFixtures.Gpu(memoryGib * FitFixtures.Gib);
        var plan = ModelFitPlanner.Plan(new EstimatingRuntime(hardware), FitFixtures.Model(),
            new ModelLoadOptions { Speculation = new SpeculationOptions() }, hardware);
        Assert.IsFalse(plan.Fits);
        Assert.IsFalse(plan.Estimate.IsComplete);
        Assert.AreEqual(0, plan.Remedies.Count);
    }

    private static async IAsyncEnumerable<InferenceEvent> Script(IEnumerable<InferenceEvent> events)
    {
        foreach (var item in events)
        {
            yield return item;
            await Task.Yield();
        }
    }
}
