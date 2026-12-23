// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Applies a profile to a request.
/// </summary>
/// <remarks>
/// One place, on the path both the daemon and an embedded engine take. Two copies would be two
/// definitions of what a profile means, and the mode a caller happened to be in would decide which
/// one they got — the failure ADR 0008 D11 refused to introduce and this feature exists to avoid.
/// </remarks>
public static class ProfileApplication
{
    /// <summary>
    /// Produces the request the worker is actually sent.
    /// </summary>
    /// <param name="profile">The profile selected by the caller.</param>
    /// <param name="request">The request as it arrived.</param>
    /// <returns>The request with the profile's prompt, prefix and sampling folded in.</returns>
    public static InferenceRequest Apply(InferenceProfile profile, InferenceRequest request)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentNullException.ThrowIfNull(request);

        var messages = Compose(profile, request.Messages);
        return request with
        {
            Messages = messages,
            Sampling = Merge(profile.Sampling, request.Sampling),
        };
    }

    /// <summary>
    /// Builds the message list: one system message, then the profile's prefix, then the caller's.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The system prompts are joined rather than one replacing the other. Replacement is ollama's
    /// rule, and it means any client that sends a boilerplate system message of its own — which
    /// many send without being asked — silently erases the instruction the profile exists to
    /// carry. The character card specification reached the same conclusion from the other side,
    /// inventing an <c>{{original}}</c> placeholder so a card could augment rather than replace.
    /// </para>
    /// <para>
    /// They are joined into <em>one</em> message because that is the only shape all three
    /// protocols can express: Anthropic's <c>system</c> is a single top-level field and the
    /// Responses API's is <c>instructions</c>, so a second system message could not be rendered.
    /// It is also what chat templates expect — Gemma's has no system role at all and folds the
    /// content into the first user turn.
    /// </para>
    /// </remarks>
    private static List<ChatMessage> Compose(
        InferenceProfile profile,
        IReadOnlyList<ChatMessage> incoming)
    {
        var leading = 0;
        while (leading < incoming.Count && incoming[leading].Role == ChatRole.System)
        {
            leading++;
        }

        var parts = new List<string>();
        if (profile.System is { Length: > 0 } prompt)
        {
            parts.Add(prompt);
        }

        for (var index = 0; index < leading; index++)
        {
            if (ReadText(incoming[index]) is { Length: > 0 } text)
            {
                parts.Add(text);
            }
        }

        var composed = new List<ChatMessage>();
        if (parts.Count > 0)
        {
            composed.Add(ChatMessage.FromText(ChatRole.System, string.Join("\n\n", parts)));
        }

        composed.AddRange(profile.Messages);

        for (var index = leading; index < incoming.Count; index++)
        {
            composed.Add(incoming[index]);
        }

        return composed;
    }

    /// <summary>
    /// Fills in the sampling values the caller left unset.
    /// </summary>
    /// <remarks>
    /// Field by field, because the alternative — taking whichever object is non-null whole — makes
    /// a caller who set only <c>temperature</c> lose every other value the profile carried. ollama
    /// has the field-by-field merge and still loses the profile's temperature for OpenAI clients,
    /// because its compatibility layer substitutes <c>1.0</c> before the merge can see that
    /// nothing was asked for. Nothing here substitutes: an unset field arrives null and stays null
    /// until the profile or the backend answers it.
    /// </remarks>
    /// <param name="profile">The profile's defaults, or null when it declared none.</param>
    /// <param name="request">The caller's values, or null when the request carried none.</param>
    /// <returns>The merged options, or null when neither side set anything.</returns>
    public static SamplingOptions? Merge(SamplingOptions? profile, SamplingOptions? request)
    {
        if (profile is null)
        {
            return request;
        }

        if (request is null)
        {
            return profile;
        }

        return new SamplingOptions
        {
            Temperature = request.Temperature ?? profile.Temperature,
            TopP = request.TopP ?? profile.TopP,
            TopK = request.TopK ?? profile.TopK,
            MaxTokens = request.MaxTokens ?? profile.MaxTokens,
            RepeatPenalty = request.RepeatPenalty ?? profile.RepeatPenalty,
            FrequencyPenalty = request.FrequencyPenalty ?? profile.FrequencyPenalty,
            Seed = request.Seed ?? profile.Seed,
            StopSequences = request.StopSequences is { Count: > 0 }
                ? request.StopSequences
                : profile.StopSequences,
            ReasoningEffort = request.ReasoningEffort ?? profile.ReasoningEffort,
            ReasoningBudgetTokens = request.ReasoningBudgetTokens ?? profile.ReasoningBudgetTokens,
        };
    }

    /// <summary>
    /// Applies command-line overrides to a profile's load options.
    /// </summary>
    /// <remarks>
    /// The ordered list is command line, then profile, then the backend's own default — the same
    /// shape as <see cref="StorePaths"/>, and one list rather than nested fallbacks so there is
    /// nothing that can disagree with the table the documentation prints.
    /// </remarks>
    /// <param name="profile">The profile's options.</param>
    /// <param name="contextLength">A command-line context length, if one was given.</param>
    /// <param name="gpuLayers">A command-line layer count, if one was given.</param>
    /// <returns>The options a worker is started with.</returns>
    public static ModelLoadOptions WithOverrides(
        ModelLoadOptions profile,
        int? contextLength,
        int? gpuLayers)
    {
        ArgumentNullException.ThrowIfNull(profile);

        return profile with
        {
            ContextLength = contextLength ?? profile.ContextLength,
            GpuLayers = gpuLayers ?? profile.GpuLayers,
        };
    }

    private static string ReadText(ChatMessage message) =>
        string.Join(
            "\n\n",
            message.Content.OfType<ContentPart.Text>().Select(part => part.Value));
}
