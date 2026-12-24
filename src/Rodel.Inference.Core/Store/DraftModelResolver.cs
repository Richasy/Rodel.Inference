// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>Binds one draft reference and its immutable artifacts before scheduler reuse is considered.</summary>
public static class DraftModelResolver
{
    /// <summary>Resolves stored references, or explicit caller-owned draft artifacts, without downloading.</summary>
    public static async ValueTask<(ModelArtifacts Artifacts, ModelLoadOptions Options)> ResolveAsync(
        ModelStore store, ModelArtifacts artifacts, ModelLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(artifacts);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Speculation is not { } spec)
        {
            if (artifacts.Draft is not null) throw new ArgumentException("Draft artifacts require a speculative algorithm.", nameof(artifacts));
            return (artifacts, options);
        }

        LocatedModel? draft = null;
        if (artifacts.Draft is { } files)
        {
            if (spec.DraftModel is not null || files.Draft is not null || files.HasProjector || files.Format != ModelArtifactFormat.Gguf)
                throw new ArgumentException("Provide either a stored draft reference or standalone GGUF draft artifacts, without a projector or nested draft.", nameof(artifacts));
            draft = await LocalModelFiles.ResolveAsync(files, cancellationToken).ConfigureAwait(false);
        }
        else if (spec.DraftModel is { } reference)
        {
            if (!ModelReference.TryParse(reference.Name, out var parsed) || !parsed.IsQualified)
                throw new ArgumentException("Profiles and stored bindings require a qualified stored draft reference; local files use explicit draft artifacts.", nameof(options));
            draft = await ModelLocator.LocateDraftAsync(store, reference.Name, cancellationToken).ConfigureAwait(false)
                ?? throw new ModelLoadException($"Draft '{reference.Name}' is not in the store. Pull it explicitly before inference.");
            if (reference.Digest is not null && !string.Equals(reference.Digest, draft.Value.Id.Digest, StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException($"Draft '{reference.Name}' no longer resolves to the requested digest. Select its current revision explicitly instead of silently replacing a pinned draft.", nameof(options));
        }

        if (draft is { } resolved)
        {
            if (resolved.Artifacts.Format != ModelArtifactFormat.Gguf || resolved.Artifacts.HasProjector)
                throw new ArgumentException("A draft must be a standalone GGUF model or head.", nameof(options));
            spec = spec with { DraftModel = resolved.Id };
            artifacts = artifacts with { Draft = resolved.Artifacts };
        }

        spec = spec with { MaxDraftTokens = spec.MaxDraftTokens };
        spec.Validate();
        return (artifacts, options with { Speculation = spec });
    }
}
