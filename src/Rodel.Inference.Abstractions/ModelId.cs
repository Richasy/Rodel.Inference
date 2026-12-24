// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Identifies a model by a mutable, human-facing name plus the immutable digest it resolved to.
/// </summary>
/// <remarks>
/// Storing the digest alongside the name is deliberate: a tag such as <c>qwen3:8b</c> can be
/// repointed upstream, so a record that keeps only the name cannot describe what actually ran.
/// Provenance, cache lookup and reproducibility all key off <see cref="Digest"/>.
/// </remarks>
public sealed record ModelId
{
    /// <summary>The mutable reference a user types, for example <c>qwen3:8b</c>.</summary>
    public required string Name { get; init; }

    /// <summary>
    /// The immutable content digest the name resolved to, formatted as <c>sha256:{hex}</c>.
    /// Null only while a name has not yet been resolved against the store.
    /// </summary>
    public string? Digest { get; init; }

    /// <inheritdoc />
    public override string ToString() => Digest is null ? Name : $"{Name}@{Digest}";
}
