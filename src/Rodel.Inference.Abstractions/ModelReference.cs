// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference;

/// <summary>Which registry a model reference points at.</summary>
public enum ModelSourceId
{
    /// <summary>No registry was named; the engine picks one.</summary>
    Auto,

    /// <summary>Hugging Face Hub.</summary>
    HuggingFace,

    /// <summary>ModelScope, the registry commonly used where Hugging Face is impractical.</summary>
    ModelScope,
}

/// <summary>
/// A parsed model reference, in the form <c>[source:]name[:tag]</c>.
/// </summary>
/// <remarks>
/// <para>
/// Two shapes are accepted. A <em>qualified</em> reference names a registry repository directly
/// (<c>hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL</c>) and always resolves without consulting the model
/// index. An <em>alias</em> names a model in short form (<c>qwen3.6:27b</c>) and needs the index to
/// resolve. Keeping the qualified form always available is what stops the index from becoming a
/// prerequisite for running a model.
/// </para>
/// <para>
/// The two are told apart structurally: a name containing <c>/</c> is a repository path, and a
/// leading segment matching a known source prefix names the registry.
/// </para>
/// </remarks>
public sealed record ModelReference
{
    private const string HuggingFacePrefix = "hf";
    private const string ModelScopePrefix = "ms";

    private ModelReference(ModelSourceId source, string name, string? tag)
    {
        Source = source;
        Name = name;
        Tag = tag;
    }

    /// <summary>The registry named by the reference, or <see cref="ModelSourceId.Auto"/>.</summary>
    public ModelSourceId Source { get; }

    /// <summary>Either <c>owner/repository</c> or a short alias.</summary>
    public string Name { get; }

    /// <summary>
    /// The tag: a quantization for a qualified reference (<c>IQ4_NL</c>), or a size for an alias
    /// (<c>27b</c>). Null when the reference did not specify one.
    /// </summary>
    public string? Tag { get; }

    /// <summary>Whether <see cref="Name"/> is a registry repository path rather than an alias.</summary>
    public bool IsQualified => Name.Contains('/', StringComparison.Ordinal);

    /// <summary>
    /// Parses a model reference.
    /// </summary>
    /// <param name="value">The reference text.</param>
    /// <returns>The parsed reference.</returns>
    /// <exception cref="FormatException">The reference is not well formed.</exception>
    public static ModelReference Parse(string value)
    {
        if (!TryParse(value, out var reference, out var error))
        {
            throw new FormatException(error);
        }

        return reference;
    }

    /// <summary>
    /// Attempts to parse a model reference.
    /// </summary>
    /// <param name="value">The reference text.</param>
    /// <param name="reference">The parsed reference, when parsing succeeds.</param>
    /// <returns><see langword="true"/> when the reference is well formed.</returns>
    public static bool TryParse(string value, [NotNullWhen(true)] out ModelReference? reference) =>
        TryParse(value, out reference, out _);

    private static bool TryParse(
        string value,
        [NotNullWhen(true)] out ModelReference? reference,
        [NotNullWhen(false)] out string? error)
    {
        reference = null;
        error = null;

        if (string.IsNullOrWhiteSpace(value))
        {
            error = "A model reference must not be empty.";
            return false;
        }

        var parts = value.Split(':');
        if (parts.Length > 3)
        {
            error = $"Too many ':' separators in model reference '{value}'.";
            return false;
        }

        var source = ModelSourceId.Auto;
        var index = 0;

        if (parts.Length > 1 && TryParseSource(parts[0], out var parsedSource))
        {
            source = parsedSource;
            index = 1;
        }

        var remaining = parts.Length - index;
        if (remaining is < 1 or > 2)
        {
            error = $"Model reference '{value}' must be in the form [source:]name[:tag].";
            return false;
        }

        var name = parts[index];
        var tag = remaining == 2 ? parts[index + 1] : null;

        if (string.IsNullOrWhiteSpace(name))
        {
            error = $"Model reference '{value}' has an empty name.";
            return false;
        }

        if (name.Contains('\\', StringComparison.Ordinal))
        {
            error = $"Model name '{name}' must not contain backslashes.";
            return false;
        }

        var slashIndex = name.IndexOf('/', StringComparison.Ordinal);
        if (slashIndex >= 0)
        {
            var owner = name.AsSpan(0, slashIndex);
            var repo = name.AsSpan(slashIndex + 1);
            if (repo.Contains('/'))
            {
                error = $"Repository '{name}' must be in the form owner/repository.";
                return false;
            }

            if (!IsValidSegment(owner) || !IsValidSegment(repo))
            {
                error = $"Repository '{name}' must be in the form owner/repository with valid path segments.";
                return false;
            }
        }
        else if (!IsValidSegment(name.AsSpan()))
        {
            error = $"Model name '{name}' contains invalid characters or traversal segments.";
            return false;
        }

        if (tag is not null)
        {
            if (string.IsNullOrWhiteSpace(tag))
            {
                error = $"Model reference '{value}' has an empty tag.";
                return false;
            }

            if (tag.Contains('/', StringComparison.Ordinal)
                || tag.Contains('\\', StringComparison.Ordinal))
            {
                error = $"Tag '{tag}' must be one name, not a path.";
                return false;
            }

            if (!IsValidSegment(tag.AsSpan()))
            {
                error = $"Tag '{tag}' contains invalid characters or traversal segments.";
                return false;
            }
        }

        reference = new ModelReference(source, name, tag);
        return true;
    }

    private static bool IsValidSegment(ReadOnlySpan<char> segment)
    {
        if (segment.Length == 0 || segment is "." or "..")
        {
            return false;
        }

        foreach (var c in segment)
        {
            if (char.IsWhiteSpace(c)
                || char.IsControl(c)
                || c is '/' or '\\' or ':' or '<' or '>' or '"' or '|' or '?' or '*')
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryParseSource(string value, out ModelSourceId source)
    {
        switch (value)
        {
            case HuggingFacePrefix:
                source = ModelSourceId.HuggingFace;
                return true;
            case ModelScopePrefix:
                source = ModelSourceId.ModelScope;
                return true;
            default:
                source = ModelSourceId.Auto;
                return false;
        }
    }

    /// <inheritdoc />
    public override string ToString()
    {
        var prefix = Source switch
        {
            ModelSourceId.HuggingFace => HuggingFacePrefix + ":",
            ModelSourceId.ModelScope => ModelScopePrefix + ":",
            _ => string.Empty,
        };

        return Tag is null ? prefix + Name : $"{prefix}{Name}:{Tag}";
    }
}
