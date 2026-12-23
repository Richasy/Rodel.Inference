// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>A model in the store, ready to be handed to the scheduler.</summary>
/// <param name="Id">Its identity, name and digest together.</param>
/// <param name="Artifacts">The files it consists of, weights and projector together.</param>
public readonly record struct LocatedModel(ModelId Id, ModelArtifacts Artifacts)
{
    private readonly string? _displayName;

    /// <summary>Caller-facing spelling preserved separately from canonical stored identity.</summary>
    internal string DisplayName
    {
        get => _displayName ?? Id?.Name ?? string.Empty;
        init => _displayName = value;
    }
}

/// <summary>
/// Turns the model name in a request into something that can actually be loaded.
/// </summary>
/// <remarks>
/// <para>
/// Only what is already in the store is served. Downloading several gigabytes because a chat
/// request named something unfamiliar would turn one mistyped model into a long stall with no way
/// to see what is happening; pulling stays an explicit act.
/// </para>
/// <para>
/// This sits in Core rather than beside the HTTP surface because the answer must be identical
/// whether a request arrived over the wire or was made in-process by an embedded engine. Two copies
/// of this rule would be two definitions of what "the model exists" means.
/// </para>
/// </remarks>
public static class ModelLocator
{
    /// <summary>
    /// Finds a stored model by the name a caller used.
    /// </summary>
    /// <param name="store">The store to search.</param>
    /// <param name="name">The model reference as written by the caller.</param>
    /// <param name="cancellationToken">Cancels reading the manifest.</param>
    /// <returns>The model, or null when it is not in the store.</returns>
    public static async ValueTask<LocatedModel?> LocateAsync(
        ModelStore store,
        string name,
        CancellationToken cancellationToken = default)
        => await LocateCoreAsync(store, name, false, cancellationToken).ConfigureAwait(false);

    /// <summary>Resolves a GGUF draft, including explicitly acquired draft-only heads.</summary>
    public static ValueTask<LocatedModel?> LocateDraftAsync(ModelStore store, string name, CancellationToken cancellationToken = default) =>
        LocateCoreAsync(store, name, true, cancellationToken);

    private static async ValueTask<LocatedModel?> LocateCoreAsync(
        ModelStore store, string name, bool allowDraft, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(store);

        if (!ModelReference.TryParse(name, out var reference))
        {
            return null;
        }

        var manifest = await store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null || manifest.IsDraft && !allowDraft)
        {
            return null;
        }

        if (allowDraft && manifest.IsSplit && !manifest.IsDraft)
            throw new ModelLoadException("Acquire a split draft under its own draft-only tag using --draft-file so its complete shard identity and presentation stay immutable.");

        var digest = manifest.ModelDigest;
        if (!manifest.Layers.All(layer => store.Blobs.Contains(layer.Digest)))
        {
            // Every shard, not just the first. A split model missing a later shard cannot load, and
            // reporting it as present would move the failure to load time with nothing pointing at
            // the cause. The same completeness check covers every file of an ONNX directory.
            return null;
        }

        var canonicalName = ArtifactIdentity.CanonicalizeStoredName(reference);
        var displayName = reference.ToString();
        var modelId = new ModelId { Name = canonicalName, Digest = digest };
        var artifacts = ResolveArtifacts(store, manifest);

        return new LocatedModel(modelId, artifacts) { DisplayName = displayName };
    }

    /// <summary>
    /// Resolves verified on-disk load artifacts for a stored manifest, shared across both
    /// <see cref="LocateAsync"/> and CLI acquisition commands so legacy presentations and
    /// rematerialization follow one exact rule.
    /// </summary>
    internal static ModelArtifacts ResolveArtifacts(ModelStore store, ModelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(manifest);

        if (manifest.IsDirectory)
        {
            var directory = ArtifactMaterializer.ResolveForLoad(store.Layout, store.Blobs, manifest);
            return manifest.Format switch
            {
                ModelArtifactFormat.OnnxGenAiDirectory => ModelArtifacts.OnnxGenAiDirectory(directory),
                ModelArtifactFormat.AudioCppDirectory => ModelArtifacts.AudioCppDirectory(
                    directory,
                    manifest.RuntimeFamily
                        ?? throw new InvalidOperationException(
                            $"Manifest for '{manifest.Repository}' has no audio.cpp runtime family.")),
                _ => throw new InvalidOperationException(
                    $"Directory manifest for '{manifest.Repository}' has unsupported format '{manifest.Format}'."),
            };
        }

        var loadPath = manifest.IsSplit
            ? Path.Combine(
                ArtifactMaterializer.ResolveForLoad(store.Layout, store.Blobs, manifest),
                Path.GetFileName(manifest.ModelLayers[0].Path))
            : store.Blobs.GetPath(manifest.GetModelLayer().Digest);

        return new ModelArtifacts(
            loadPath,

            // Resolved here rather than at each call site, because every one of them would have
            // to remember, and the one that forgot is what made a downloaded projector never
            // reach the worker.
            manifest.ProjectorLayer is { } projector
                ? store.Blobs.GetPath(projector.Digest)
                : null);
    }

    /// <summary>
    /// Says how to obtain a model that is not in the store.
    /// </summary>
    /// <remarks>
    /// Beside <see cref="LocateAsync"/> for the same reason it is in Core: the advice has to match
    /// what the tool will actually accept, and a copy per surface is a copy that can disagree. A
    /// short name cannot be pulled (ADR 0002 D3), so advising it would send the reader to a command
    /// that refuses — which is what every one of these messages used to do.
    /// </remarks>
    /// <param name="name">The model reference as written by the caller.</param>
    /// <returns>One sentence naming a command that works.</returns>
    public static string DescribeHowToGet(string name)
    {
        if (!ModelReference.TryParse(name, out var reference))
        {
            return "Name a repository to pull, as in: rin pull hf:owner/repository:QUANT";
        }

        return reference.IsQualified
            ? $"Pull it first with: rin pull {name}"
            : $"'{reference.Name}' is a short name, which is not executable. Find what it names "
                + $"with: rin search {reference.Name}";
    }
}
