// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// The document-wide footnote state (the GitHub footnotes extension): the collected definitions and the first-reference
/// numbering. Footnotes are a two-pass construct like link reference definitions — definitions are collected in the
/// block pass (and hidden from their original position), references are resolved in the inline pass, and the definitions
/// are rendered in a single section at the document end. Numbering follows the order references FIRST appear (1, 2, 3),
/// not definition order; the rendered section is sorted by that order.
/// </summary>
internal sealed class FootnoteContext
{
    private readonly Dictionary<string, List<string>> _definitions = [];
    private readonly Dictionary<string, int> _numbers = [];
    private readonly List<string> _order = [];

    /// <summary>The referenced footnote labels, in first-reference order (the rendering order of the bottom section).</summary>
    public IReadOnlyList<string> Order => _order;

    /// <summary>Whether any footnote was both defined and referenced (so a bottom section should be rendered).</summary>
    public bool HasReferences => _order.Count > 0;

    public bool HasSyntax { get; private set; }

    /// <summary>Registers a footnote definition (first definition of a label wins). The content is the raw lines.</summary>
    public void Define(string normalizedLabel, List<string> contentLines)
    {
        HasSyntax = true;
        if (normalizedLabel.Length > 0)
        {
            _ = _definitions.TryAdd(normalizedLabel, contentLines);
        }
    }

    /// <summary>Whether a definition exists for a label (so an inline <c>[^label]</c> is a footnote reference, not text).</summary>
    public bool IsDefined(string normalizedLabel) => _definitions.ContainsKey(normalizedLabel);

    /// <summary>
    /// Resolves an inline footnote reference: assigns (on first use) and returns the 1-based number for a defined label,
    /// or 0 when no definition exists (so the caller leaves the <c>[^label]</c> as literal text).
    /// </summary>
    public int Reference(string normalizedLabel)
    {
        HasSyntax = true;
        if (!_definitions.ContainsKey(normalizedLabel))
        {
            return 0;
        }

        if (!_numbers.TryGetValue(normalizedLabel, out var number))
        {
            number = _order.Count + 1;
            _numbers[normalizedLabel] = number;
            _order.Add(normalizedLabel);
        }

        return number;
    }

    /// <summary>The raw content lines of a referenced definition (used to build the bottom section).</summary>
    public List<string> ContentOf(string normalizedLabel) => _definitions[normalizedLabel];
}
