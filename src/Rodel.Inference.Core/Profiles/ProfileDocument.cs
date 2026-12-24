// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference.Core;

/// <summary>
/// Reads a profile document: front matter for the settings, the body for the prose.
/// </summary>
/// <remarks>
/// <para>
/// The format is Markdown with front matter because the document is overwhelmingly prose — a
/// system prompt and a few example exchanges — and every alternative makes prose the awkward part.
/// JSON has no multi-line string, so a prompt becomes one escaped line that no diff can read. YAML
/// puts the prose under a key, so it must be indented, and pasting in text that carries its own
/// indentation is a hazard. TOML quotes each block. Here the prose sits at column zero, code
/// samples are ordinary fenced blocks, and any editor already renders it.
/// </para>
/// <para>
/// This is a line scanner, not a Markdown parser, and deliberately so: <c>Rodel.Inference.Markdown</c>
/// is not packable and this assembly is, so referencing it would ship a package missing an
/// assembly. What matters is preserved — fenced content is opaque, so the realistic way somebody
/// writes <c>## user</c> into a prompt, which is showing what the format looks like, cannot be
/// mistaken for a separator.
/// </para>
/// </remarks>
public static class ProfileDocument
{
    /// <summary>The suffix identifying a profile document.</summary>
    public const string FileSuffix = ".profile.md";

    /// <summary>
    /// Parses a profile document.
    /// </summary>
    /// <param name="name">The profile's name, which comes from the file rather than the text.</param>
    /// <param name="text">The document.</param>
    /// <param name="profile">The parsed profile, when this returns true.</param>
    /// <param name="error">What is wrong and where, when this returns false.</param>
    /// <returns>Whether the document could be read.</returns>
    public static bool TryParse(
        string name,
        string text,
        [NotNullWhen(true)] out InferenceProfile? profile,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(text);

        profile = null;
        var lines = ProfileFrontMatterParser.SplitLines(text.TrimStart('\uFEFF'));

        if (!ProfileFrontMatterParser.TryParse(lines, out var settings, out var bodyStartIndex, out error))
        {
            return false;
        }

        if (!settings.TryGetValue("model", out var model) || model.Value.Length == 0)
        {
            error = new ProfileParseError(0, "A profile must name a model with 'model:'.");
            return false;
        }

        if (!ProfileBodyParser.TryParse(lines, bodyStartIndex, out var system, out var messages, out error))
        {
            return false;
        }

        if (!ProfileOptionsParser.TryBuildLoad(settings, out var load, out error)
            || !ProfileOptionsParser.TryBuildSampling(settings, out var sampling, out error))
        {
            return false;
        }

        settings.TryGetValue("description", out var description);

        profile = new InferenceProfile
        {
            Name = name,
            Model = model.Value,
            Description = description.Value is { Length: > 0 } note ? note : null,
            System = system,
            Messages = messages,
            Load = load,
            Sampling = sampling,
        };

        error = null;
        return true;
    }
}
