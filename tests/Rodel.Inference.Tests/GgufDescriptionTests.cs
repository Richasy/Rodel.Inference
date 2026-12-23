// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

/// <summary>
/// What a model file says about itself, and what is done with it.
/// </summary>
/// <remarks>
/// The key names here are taken from upstream's own constants — <c>tokenizer.chat_template</c>,
/// <c>tokenizer.chat_template.{name}</c> and <c>tokenizer.chat_templates</c> in
/// <c>gguf-py/gguf/constants.py</c> — and the selection rule from <c>common_chat_templates_init</c>,
/// which asks for the name <c>tool_use</c> by hand. This repository has twice written a fixture that
/// invented the metadata it asserted against; these are checked against the source that writes them.
/// </remarks>
[TestClass]
public sealed class GgufDescriptionTests
{
    private const string ToolTemplate = "{% for m in messages %}{{ m.content }}{% endfor %}"
        + "{% if tools %}<tool_call>{% endif %}";

    private static GgufDescription Describe(Action<GgufBuilder> configure)
    {
        var builder = GgufBuilder.Model("qwen3");
        configure(builder);

        using var stream = builder.Stream();
        return GgufModelInspector.DescribeFile(GgufMetadata.Read(stream));
    }

    // ---- Named templates -----------------------------------------------------------------------

    [TestMethod]
    public void Templates_ReportsTheNamedOnesBesideThePlainOne()
    {
        // The defect this command exists for. Qwen3-Coder published its tool-call syntax in
        // `tokenizer.chat_template.tool_use`, ollama read only the plain template, and tool calling
        // silently returned nothing — ollama#11621, 79 reactions.
        var description = Describe(builder =>
        {
            builder.String("tokenizer.chat_template", "{{ plain }}");
            builder.String("tokenizer.chat_template.tool_use", ToolTemplate);
            builder.String("tokenizer.chat_template.fim", "{{ fim }}");
        });

        CollectionAssert.AreEqual(
            new[] { "default", "fim", "tool_use" },
            description.Templates.Select(template => template.Name).ToArray());
    }

    [TestMethod]
    public void Templates_MarksOnlyTheOnesUpstreamEverApplies()
    {
        // `common_chat_templates_init` reads the plain template and asks for exactly one name —
        // `llama_model_chat_template(model, "tool_use")`. Nothing carries any other, so a `fim`
        // template is a fact about the file rather than something that will ever run.
        var description = Describe(builder =>
        {
            builder.String("tokenizer.chat_template", "{{ plain }}");
            builder.String("tokenizer.chat_template.tool_use", ToolTemplate);
            builder.String("tokenizer.chat_template.fim", "{{ fim }}");
        });

        Assert.IsTrue(description.Templates.Single(t => t.Name == "default").IsUsed);
        Assert.IsTrue(description.Templates.Single(t => t.Name == "tool_use").IsUsed);
        Assert.IsFalse(description.Templates.Single(t => t.Name == "fim").IsUsed);
    }

    [TestMethod]
    public void Capabilities_FindToolsInTheNamedTemplateToo()
    {
        // The half that is a real defect rather than a display gap: a model whose tool syntax lives
        // only in the named template was reported as having no tools, because the derivation read
        // the plain one alone.
        var description = Describe(builder =>
        {
            builder.String("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");
            builder.String("tokenizer.chat_template.tool_use", ToolTemplate);
        });

        Assert.IsTrue(description.Capabilities.HasFlag(ModelCapabilities.Tools));
    }

    [TestMethod]
    public void Capabilities_IgnoreATemplateNothingApplies()
    {
        // A `fim` template mentioning tools does not make the model tool-capable: upstream never
        // selects it, so a request carrying tools would be formatted by the plain one.
        var description = Describe(builder =>
        {
            builder.String("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");
            builder.String("tokenizer.chat_template.fim", ToolTemplate);
        });

        Assert.IsFalse(description.Capabilities.HasFlag(ModelCapabilities.Tools));
    }

    [TestMethod]
    public void Capabilities_AreChatCapableWhenOnlyANamedTemplateExists()
    {
        // A file carrying a named template and no plain one still has a chat template, and the rule
        // this replaced would have reported it as a completion-only model.
        var description = Describe(builder =>
            builder.String("tokenizer.chat_template.tool_use", ToolTemplate));

        Assert.IsTrue(description.Capabilities.HasFlag(ModelCapabilities.Chat));
        Assert.IsTrue(description.Capabilities.HasFlag(ModelCapabilities.Tools));
    }

    [TestMethod]
    public void Templates_AreEmptyForACompletionModel()
    {
        var description = Describe(_ => { });

        Assert.IsEmpty(description.Templates);
        Assert.IsNull(description.ActiveTemplate);
        Assert.IsFalse(description.Capabilities.HasFlag(ModelCapabilities.Chat));
    }

    // ---- Tokenizer -----------------------------------------------------------------------------

    [TestMethod]
    public void Tokenizer_ReportsTheTokensThatFrameATurn()
    {
        // The first diagnostic step for generation that never stops. These are the keys the real
        // Qwen2.5 model in this store carries, read from its header.
        var description = Describe(builder =>
        {
            builder.String("tokenizer.ggml.model", "gpt2");
            builder.UInt32Value("tokenizer.ggml.bos_token_id", 151643);
            builder.UInt32Value("tokenizer.ggml.eos_token_id", 151645);
            builder.BoolValue("tokenizer.ggml.add_bos_token", false);
        });

        Assert.AreEqual("gpt2", description.Tokenizer.Model);
        Assert.AreEqual(151643, description.Tokenizer.BosTokenId);
        Assert.AreEqual(151645, description.Tokenizer.EosTokenId);
        Assert.IsFalse(description.Tokenizer.AddBos);
        Assert.IsNull(description.Tokenizer.EotTokenId);
    }

    [TestMethod]
    public void Tokenizer_DistinguishesAbsentFromFalse()
    {
        // A declared `false` is an answer; presence alone would report a model that suppresses BOS
        // as one that adds it.
        var absent = Describe(_ => { });
        var declared = Describe(builder => builder.BoolValue("tokenizer.ggml.add_bos_token", false));

        Assert.IsNull(absent.Tokenizer.AddBos);
        Assert.IsFalse(declared.Tokenizer.AddBos);
    }

    // ---- Context -------------------------------------------------------------------------------

    [TestMethod]
    public void Rope_IsReportedOnlyWhenScalingIsActive()
    {
        // "Trained for 8K and extended to 128K" and "trained for 128K" are different facts about
        // the same number, and only one explains quality falling off before the limit.
        var plain = Describe(_ => { });
        var scaled = Describe(builder =>
        {
            builder.String("qwen3.rope.scaling.type", "yarn");
            builder.UInt32Value("qwen3.rope.scaling.original_context_length", 32768);
        });

        var none = Describe(builder => builder.String("qwen3.rope.scaling.type", "none"));

        Assert.IsNull(plain.Rope);
        Assert.IsNull(none.Rope);
        Assert.AreEqual("yarn", scaled.Rope!.Type);
        Assert.AreEqual(32768, scaled.Rope.OriginalContextLength);
    }

    [TestMethod]
    public void Rope_ReadsFloat32AndFloat64ScalingFactors()
    {
        var float32 = Describe(builder =>
        {
            builder.String("qwen3.rope.scaling.type", "yarn");
            builder.Float32Value("qwen3.rope.scaling.factor", 2.5f);
        });

        var float64 = Describe(builder =>
        {
            builder.String("qwen3.rope.scaling.type", "linear");
            builder.Float64Value("qwen3.rope.scaling.factor", 4.25d);
        });

        Assert.AreEqual(2.5, float32.Rope!.Factor!.Value, 1e-6);
        Assert.AreEqual(4.25, float64.Rope!.Factor!.Value, 1e-9);
    }

    // ---- Identity ------------------------------------------------------------------------------

    [TestMethod]
    public void Identity_ReadsTheNamesTheFileCarries()
    {
        var description = Describe(builder =>
        {
            builder.String("general.name", "Qwen2.5 0.5B Instruct");
            builder.String("general.size_label", "0.5B");
            builder.String("general.finetune", "instruct");
        });

        Assert.AreEqual("Qwen2.5 0.5B Instruct", description.Name);
        Assert.AreEqual("0.5B", description.SizeLabel);
        Assert.AreEqual("instruct", description.Finetune);
        Assert.AreEqual("qwen3", description.Architecture);
    }

    [TestMethod]
    public void KeysStartingWith_DoesNotApplyTheArchitecturePrefix()
    {
        // It answers "what does this file carry", which is a different question from "what is the
        // value of this known key" — and nothing can ask for a template name it does not know.
        var builder = GgufBuilder.Model("qwen3");
        builder.String("tokenizer.chat_template.tool_use", ToolTemplate);
        builder.String("tokenizer.chat_template", "{{ plain }}");

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        CollectionAssert.AreEqual(
            new[] { "tokenizer.chat_template.tool_use" },
            metadata.KeysStartingWith("tokenizer.chat_template.").ToArray());
    }
}
