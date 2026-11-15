// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>One chat template a model publishes.</summary>
/// <param name="Name">
/// The template's name — <c>default</c> for the plain one, otherwise the suffix upstream appends to
/// <c>tokenizer.chat_template.</c>.
/// </param>
/// <param name="Body">The Jinja source.</param>
/// <param name="IsUsed">Whether the backend will ever apply it.</param>
public sealed record ChatTemplate(string Name, string Body, bool IsUsed);

/// <summary>The tokens that decide where a turn starts and stops.</summary>
/// <param name="Model">The tokenizer family, from <c>tokenizer.ggml.model</c>.</param>
/// <param name="BosTokenId">Beginning-of-sequence token id.</param>
/// <param name="EosTokenId">End-of-sequence token id.</param>
/// <param name="EotTokenId">End-of-turn token id, when the model declares one.</param>
/// <param name="AddBos">Whether the tokenizer prepends BOS itself.</param>
/// <param name="VocabularySize">Number of tokens in the vocabulary.</param>
public sealed record TokenizerFacts(
    string? Model,
    long? BosTokenId,
    long? EosTokenId,
    long? EotTokenId,
    bool? AddBos,
    long? VocabularySize);

/// <summary>How a model's context was extended beyond what it was trained at.</summary>
/// <param name="Type">The scaling type, for example <c>yarn</c> or <c>linear</c>.</param>
/// <param name="Factor">The scaling factor.</param>
/// <param name="OriginalContextLength">The length before extension.</param>
public sealed record RopeScaling(string Type, double? Factor, int? OriginalContextLength);

/// <summary>
/// What a model file says about itself.
/// </summary>
/// <remarks>
/// <para>
/// Separate from <see cref="ModelInfo"/>, which is the scheduler's view and belongs to the stable
/// contract: everything there is an input to an arithmetic decision. These are facts a person asks
/// about, and adding them to the contract would make every consumer of a memory estimate carry a
/// tokenizer.
/// </para>
/// <para>
/// Read from the file rather than from a running worker. <c>llama-server</c> does publish the active
/// chat template and the trained context over HTTP — <c>GET /props</c> and <c>GET /v1/models</c> —
/// but not the named templates, the token ids, the architecture or any identity field, and a model
/// that is not loaded has no server to ask.
/// </para>
/// </remarks>
/// <param name="Name">Human-readable name, from <c>general.name</c>.</param>
/// <param name="Architecture">Architecture, from <c>general.architecture</c>.</param>
/// <param name="SizeLabel">Parameter-count label such as <c>0.5B</c>, when declared.</param>
/// <param name="Finetune">Fine-tune label, when this is one.</param>
/// <param name="Quantization">Quantization name, derived from the tensor types.</param>
/// <param name="ParameterCount">Total parameters.</param>
/// <param name="TrainedContextLength">The context length the model was trained at.</param>
/// <param name="Rope">Context extension, when the model declares one.</param>
/// <param name="Tokenizer">The tokens that frame a turn.</param>
/// <param name="Templates">Every chat template the file carries.</param>
/// <param name="Capabilities">What the model can be asked to do.</param>
public sealed record GgufDescription(
    string? Name,
    string Architecture,
    string? SizeLabel,
    string? Finetune,
    string? Quantization,
    long? ParameterCount,
    int TrainedContextLength,
    RopeScaling? Rope,
    TokenizerFacts Tokenizer,
    IReadOnlyList<ChatTemplate> Templates,
    ModelCapabilities Capabilities)
{
    /// <summary>The template the backend applies, or null when the model carries none.</summary>
    public ChatTemplate? ActiveTemplate => Templates.FirstOrDefault(template => template.Name == DefaultTemplateName);

    /// <summary>The name upstream gives the unnamed template.</summary>
    public const string DefaultTemplateName = "default";

    /// <summary>The name upstream gives the template it selects when tools are offered.</summary>
    /// <remarks>
    /// <c>common_chat_templates_init</c> asks for exactly this name — <c>llama_model_chat_template(
    /// model, "tool_use")</c> — and applies it in place of the default whenever a request carries
    /// tools. Every other name in the file is carried by nothing.
    /// </remarks>
    public const string ToolUseTemplateName = "tool_use";
}
