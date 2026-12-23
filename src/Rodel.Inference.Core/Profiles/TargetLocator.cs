// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>What a caller's model name resolved to.</summary>
/// <param name="Model">The model that will be loaded.</param>
/// <param name="Profile">The profile that selected it, or null when the name was a model.</param>
public readonly record struct InferenceTarget(LocatedModel Model, InferenceProfile? Profile)
{
    /// <summary>The name to echo back, which is what the caller can use again.</summary>
    public string Name => Profile?.Name ?? Model.DisplayName;

    /// <summary>Whether the selected profile carries a conversation system prompt or message prefix.</summary>
    internal bool HasConversationPrompt =>
        Profile is { } profile
        && (profile.System is { Length: > 0 } || profile.Messages.Count > 0);

    /// <summary>
    /// The options a worker for this target is started with.
    /// </summary>
    /// <param name="purpose">What the worker is being built to do.</param>
    /// <returns>The profile's options, or the defaults when a plain model was named.</returns>
    /// <remarks>
    /// Purpose is applied over the top rather than read from the profile, because it is decided by
    /// the route the request arrived on — an embedding request is served by a worker launched with
    /// a flag that restricts it to embeddings, whoever asked.
    /// </remarks>
    public ModelLoadOptions GetLoadOptions(WorkerPurpose purpose = WorkerPurpose.Generate) =>
        (Profile?.Load ?? new ModelLoadOptions()) with { Purpose = purpose };

    /// <summary>Folds the profile into a request, or returns it unchanged for a plain model.</summary>
    /// <param name="request">The request as it arrived.</param>
    /// <returns>The request to send to the worker.</returns>
    public InferenceRequest Apply(InferenceRequest request) =>
        Profile is { } profile ? ProfileApplication.Apply(profile, request) : request;

    /// <summary>
    /// Validates whether this target is compatible with the requested worker purpose.
    /// Returns <see langword="null"/> when allowed, or an actionable refusal message otherwise.
    /// </summary>
    internal string? ValidatePurpose(WorkerPurpose purpose) =>
        TargetLocator.ValidatePurpose(this, purpose);
}

/// <summary>Why a name could not be turned into something loadable.</summary>
/// <param name="Message">What is wrong, in terms of what the caller asked for.</param>
/// <param name="Invalid">
/// True when a profile of that name exists and is unusable, false when nothing of that name is
/// here. The two are different answers: one is a file to fix, the other is a thing to fetch.
/// </param>
public sealed record TargetFailure(string Message, bool Invalid = false);

/// <summary>
/// Turns the name in a request into a model and, when one was named, the profile that chose it.
/// </summary>
/// <remarks>
/// <para>
/// A profile is looked for first. The two namespaces are separate in practice — a profile name is
/// a bare word chosen by the person running the machine, and a model reference is qualified or an
/// index alias — but they are typed into the same field, so the order has to be stated rather than
/// left to whichever lookup happens to succeed. Which one answered is reported wherever the answer
/// is shown, because a silently shadowed name is the failure that cannot be diagnosed from the
/// symptom.
/// </para>
/// <para>
/// In Core, and not beside the HTTP surface, for the same reason <see cref="ModelLocator"/> is: the
/// answer must be identical whether the request arrived over the wire or was made in-process.
/// </para>
/// </remarks>
public static class TargetLocator
{
    /// <summary>
    /// Resolves a caller's name.
    /// </summary>
    /// <param name="profiles">The profiles on this machine.</param>
    /// <param name="store">The model store.</param>
    /// <param name="name">The name as written by the caller.</param>
    /// <param name="failure">Why the name could not be resolved, when this returns null.</param>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The target, or null when nothing of that name can be run.</returns>
    public static async ValueTask<InferenceTarget?> LocateAsync(
        ProfileStore profiles,
        ModelStore store,
        string name,
        Action<TargetFailure>? failure = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(profiles);
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(name);

        ProfileParseError? broken = null;
        var profile = await profiles
            .ReadAsync(name, error => broken = error, cancellationToken)
            .ConfigureAwait(false);

        if (broken is { } parse)
        {
            // Named, found, and unreadable. Falling through to the model store would answer "not
            // in the store" for a file the author is looking at, which is the least useful true
            // statement available.
            failure?.Invoke(new TargetFailure(parse.Describe(profiles.GetPath(name)), Invalid: true));
            return null;
        }

        if (profile is null)
        {
            var plain = await ModelLocator.LocateAsync(store, name, cancellationToken).ConfigureAwait(false);
            if (plain is { } located)
            {
                return new InferenceTarget(located, null);
            }

            failure?.Invoke(new TargetFailure(
                $"'{name}' is not a profile or a model in the store. {ModelLocator.DescribeHowToGet(name)}"));
            return null;
        }

        var backing = await ModelLocator
            .LocateAsync(store, profile.Model, cancellationToken)
            .ConfigureAwait(false);

        if (backing is not { } target)
        {
            // The profile is fine; what it names is missing. Saying so names the profile, the model
            // and the remedy, rather than reporting the profile's own name as an absent model.
            failure?.Invoke(new TargetFailure(
                $"Profile '{name}' runs '{profile.Model}', which is not in the store. "
                    + ModelLocator.DescribeHowToGet(profile.Model)));
            return null;
        }

        try
        {
            var (Artifacts, Options) = await DraftModelResolver.ResolveAsync(store, target.Artifacts, profile.Load, cancellationToken).ConfigureAwait(false);
            return new InferenceTarget(target with { Artifacts = Artifacts }, profile with { Load = Options });
        }
        catch (Exception error) when (error is ArgumentException or ModelLoadException)
        {
            failure?.Invoke(new TargetFailure($"Profile '{name}': {error.Message}", Invalid: true));
            return null;
        }
    }

    /// <summary>
    /// Shared target-purpose validation for both the embedded SDK and HTTP control plane.
    /// </summary>
    internal static string? ValidatePurpose(InferenceTarget target, WorkerPurpose purpose)
    {
        if (ValidateProfilePurpose(target.Profile, purpose) is { } profileRefusal)
        {
            return profileRefusal;
        }

        if (purpose is not WorkerPurpose.Synthesize
            && target.Model.Artifacts.Format == ModelArtifactFormat.AudioCppDirectory)
        {
            return $"'{target.Name}' is a speech-synthesis model and cannot serve this endpoint.";
        }

        if (purpose is WorkerPurpose.Embed or WorkerPurpose.Rerank
            && target.Model.Artifacts.Format == ModelArtifactFormat.OnnxGenAiDirectory)
        {
            return purpose is WorkerPurpose.Embed
                ? $"'{target.Name}' is served by the ONNX Runtime GenAI backend, which does not serve "
                    + "embeddings. Use the llama.cpp backend with an embedding model."
                : $"'{target.Name}' is served by the ONNX Runtime GenAI backend, which does not serve "
                    + "reranking. Use the llama.cpp backend for a cross-encoder such as "
                    + "bge-reranker-v2-m3.";
        }

        return null;
    }

    /// <summary>
    /// Rejects prompt-bearing profiles on non-generation purposes (such as embedding or reranking)
    /// so conversation prompts are never silently ignored.
    /// </summary>
    internal static string? ValidateProfilePurpose(InferenceProfile? profile, WorkerPurpose purpose)
    {
        if (purpose is not WorkerPurpose.Generate
            && profile is not null
            && (profile.System is { Length: > 0 } || profile.Messages.Count > 0))
        {
            return $"Profile '{profile.Name}' carries a system prompt or a message prefix, which this "
                + $"endpoint cannot apply. Name the model itself, '{profile.Model}', or use a "
                + "profile that only sets load options.";
        }

        return null;
    }
}
