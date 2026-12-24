// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// Document-level link reference state carried across streamed Markdown blocks so definitions
/// collected in earlier blocks resolve later references and late/orphan definitions can be
/// preserved visibly instead of being silently dropped.
/// </summary>
internal sealed class MarkdownReferenceScope
{
    internal const int MaxUnresolvedReferenceKeys = 1024;
    internal const int MaxUnresolvedReferenceChars = 64 * 1024;

    private int _unresolvedChars;

    public Dictionary<string, LinkDefinition> Definitions { get; } = new(StringComparer.Ordinal);

    public HashSet<string> ResolvedKeys { get; } = new(StringComparer.Ordinal);

    public HashSet<string> UnresolvedReferenceKeys { get; } = new(StringComparer.Ordinal);

    public bool CanTrackMoreUnresolved =>
        UnresolvedReferenceKeys.Count < MaxUnresolvedReferenceKeys
        && _unresolvedChars < MaxUnresolvedReferenceChars;

    public bool TryTrackUnresolved(string normalizedKey)
    {
        if (normalizedKey.Length == 0
            || normalizedKey.Length > MarkdownLinkSyntax.MaxLabelLength
            || UnresolvedReferenceKeys.Contains(normalizedKey)
            || UnresolvedReferenceKeys.Count >= MaxUnresolvedReferenceKeys
            || _unresolvedChars + normalizedKey.Length > MaxUnresolvedReferenceChars)
        {
            return false;
        }

        _ = UnresolvedReferenceKeys.Add(normalizedKey);
        _unresolvedChars += normalizedKey.Length;
        return true;
    }

    public bool RemoveUnresolved(string normalizedKey)
    {
        if (!UnresolvedReferenceKeys.Remove(normalizedKey))
        {
            return false;
        }

        _unresolvedChars = Math.Max(0, _unresolvedChars - normalizedKey.Length);
        return true;
    }
}

/// <summary>
/// The per-parse threaded state: the collected link reference + footnote definitions (filled by the block pass and read
/// by the inline pass — the two-pass reference resolution) plus the active <see cref="MarkdownParseOptions"/>. One
/// instance is created per <see cref="MarkdownDocument.Parse(string?, MarkdownParseOptions)"/> and threaded through the
/// block and inline parsers, so a deeply-nested construct (a table cell, a list item) sees the same definitions and the
/// same options without a forest of parameters.
/// </summary>
internal sealed class ParseContext
{
    public ParseContext(MarkdownParseOptions options)
    {
        Options = options;
        Definitions = new Dictionary<string, LinkDefinition>(StringComparer.Ordinal);
    }

    public ParseContext(
        MarkdownParseOptions options,
        MarkdownReferenceScope referenceScope,
        List<DefinedLinkReference> newlyDefinedReferences)
    {
        Options = options;
        ReferenceScope = referenceScope;
        Definitions = referenceScope.Definitions;
        NewlyDefinedReferences = newlyDefinedReferences;
    }

    /// <summary>The link reference definitions collected in the block pass (label -> destination/title), first wins.</summary>
    public Dictionary<string, LinkDefinition> Definitions { get; }

    /// <summary>Optional cross-block reference scope used by streaming renderers.</summary>
    public MarkdownReferenceScope? ReferenceScope { get; }

    /// <summary>Optional sink recording newly registered definitions in this parse pass.</summary>
    public List<DefinedLinkReference>? NewlyDefinedReferences { get; }

    /// <summary>The GFM footnote definitions + first-use numbering collected across both passes.</summary>
    public FootnoteContext Footnotes { get; } = new();

    /// <summary>The active parse options.</summary>
    public MarkdownParseOptions Options { get; }

    /// <summary>Whether the GFM extensions are enabled (a shorthand for <c>Options.GfmExtensions</c>).</summary>
    public bool Gfm => Options.GfmExtensions;

    /// <summary>Whether <c>$$…$$</c> display-math recognition is enabled (a shorthand for <c>Options.MathExtensions</c>).</summary>
    public bool Math => Options.MathExtensions;

    /// <summary>Whether any generic <c>:::</c> container type is registered (a shorthand for <c>Options.Containers.Count &gt; 0</c>).</summary>
    public bool HasContainers => Options.Containers.Count > 0;

    /// <summary>Whether the extended emphasis-class inline marks (sub/sup/ins/mark) are enabled (a shorthand for <c>Options.ExtendedInline</c>).</summary>
    public bool ExtendedInline => Options.ExtendedInline;

    /// <summary>Whether Pandoc definition lists are enabled (a shorthand for <c>Options.DefinitionLists</c>).</summary>
    public bool DefinitionLists => Options.DefinitionLists;

    /// <summary>Whether abbreviation definitions are enabled (a shorthand for <c>Options.Abbreviations</c>).</summary>
    public bool Abbreviations => Options.Abbreviations;

    /// <summary>Whether a single in-paragraph newline becomes a hard break (a shorthand for <c>Options.Breaks</c>).</summary>
    public bool Breaks => Options.Breaks;

    /// <summary>Whether <c>[[toc]]</c> expands to a table of contents (a shorthand for <c>Options.Toc</c>).</summary>
    public bool Toc => Options.Toc;

    /// <summary>Whether headings get a slug anchor (implied by <see cref="Toc"/>; a shorthand for <c>Options.HeadingAnchors || Options.Toc</c>).</summary>
    public bool HeadingAnchors => Options.HeadingAnchors || Options.Toc;

    /// <summary>The abbreviation definitions collected in the block pass (label -&gt; title); first definition of a label wins.</summary>
    public Dictionary<string, string> AbbreviationDefinitions { get; } = [];

    /// <summary>Whether <paramref name="name"/> is a registered generic-container type (the markdown-it "validate claims it" check).</summary>
    public bool IsRegisteredContainer(string name)
    {
        foreach (var registered in Options.Containers)
        {
            if (string.Equals(registered, name, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }
}
