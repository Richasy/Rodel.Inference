// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text;

namespace Rodel.Inference.Markdown;

/// <summary>A resolved link reference definition: the destination URL and the optional title <c>[label]: dest "title"</c> maps to.</summary>
/// <param name="Destination">The link destination (already escape/entity-decoded).</param>
/// <param name="Title">The optional title, or null.</param>
internal readonly record struct LinkDefinition(string Destination, string? Title);

/// <summary>Records one newly registered link reference definition along with its raw label and normalized key.</summary>
internal readonly record struct DefinedLinkReference(string Label, string NormalizedKey, LinkDefinition Definition);

/// <summary>
/// The block-pass collector of CommonMark link reference definitions (<c>[label]: destination "title"</c>). A paragraph's
/// raw text may begin with one or more definitions; <see cref="Extract"/> peels them, registers each (first wins) into
/// the document's normalized-label map, and returns the remaining paragraph text (empty if the paragraph was nothing but
/// definitions). The inline pass then resolves reference links against the map — the two-pass parse CommonMark requires
/// (a definition can be referenced before it appears). Label matching follows §6.3: strip the brackets, trim, collapse
/// internal whitespace to one space, and case-fold.
/// </summary>
internal static class LinkReferenceDefinitions
{
    public static string Extract(
        string paragraphText,
        Dictionary<string, LinkDefinition> definitions,
        List<DefinedLinkReference>? newlyDefined)
    {
        var pos = 0;
        while (pos < paragraphText.Length && TryParse(paragraphText, pos, out var label, out var def, out var next))
        {
            var key = NormalizeLabel(label);
            if (key.Length > 0 && definitions.TryAdd(key, def))
            {
                newlyDefined?.Add(new DefinedLinkReference(label.Trim(), key, def));
            }

            pos = next;
        }

        return pos == 0 ? paragraphText : paragraphText[pos..].TrimStart('\n');
    }

    /// <summary>Normalizes a link label for matching: trim, collapse internal whitespace to one space, case-fold.</summary>
    public static string NormalizeLabel(string label) => NormalizeLabel(label.AsSpan());

    /// <summary>Normalizes a link label span for matching without requiring an intermediate substring allocation.</summary>
    public static string NormalizeLabel(ReadOnlySpan<char> label)
    {
        var trimmed = label.Trim();
        var sb = new StringBuilder(trimmed.Length);
        var prevSpace = false;
        foreach (var c in trimmed)
        {
            if (char.IsWhiteSpace(c))
            {
                if (!prevSpace)
                {
                    sb.Append(' ');
                    prevSpace = true;
                }
            }
            else
            {
                sb.Append(c);
                prevSpace = false;
            }
        }

        return sb.ToString().ToLowerInvariant();
    }

    // Parses one definition at `pos` (the commonmark.js parseReference algorithm): [label] : <spnl> destination
    // [<spnl> title] then only whitespace to the line end. Returns the consumed end position. A trailing-junk title is
    // retried as a title-less definition (the dest's line must then be whitespace-terminated).
    private static bool TryParse(string text, int pos, out string label, out LinkDefinition definition, out int next)
    {
        label = string.Empty;
        definition = default;
        next = pos;

        var i = pos;
        while (i < text.Length && (text[i] == ' ' || text[i] == '\t'))
        {
            i++;
        }

        if (i >= text.Length || text[i] != '[' || !MarkdownLinkSyntax.TryParseLabel(text, i, out var rawLabel, out var afterLabel))
        {
            return false;
        }

        i = afterLabel;
        if (i >= text.Length || text[i] != ':')
        {
            return false;
        }

        i++;
        MarkdownLinkSyntax.Spnl(text, ref i);
        if (!MarkdownLinkSyntax.TryParseDestination(text, ref i, out var destination) || destination.Length == 0)
        {
            return false;
        }

        var beforeTitle = i;
        MarkdownLinkSyntax.Spnl(text, ref i);
        string? title = null;
        if (i != beforeTitle && MarkdownLinkSyntax.TryParseTitle(text, ref i, out var parsedTitle, out _))
        {
            title = parsedTitle;
        }
        else
        {
            i = beforeTitle;
        }

        if (!AtLineEnd(text, ref i))
        {
            // A title that was found but is not at line end: retry as a definition with no title.
            if (title is null)
            {
                return false;
            }

            title = null;
            i = beforeTitle;
            if (!AtLineEnd(text, ref i))
            {
                return false;
            }
        }

        label = rawLabel;
        definition = new LinkDefinition(destination, title);
        next = i;
        return true;
    }

    // Consumes only-spaces-then-(newline | end-of-text); advances past the newline. Returns false on any other char.
    private static bool AtLineEnd(string text, ref int i)
    {
        var j = i;
        while (j < text.Length && (text[j] == ' ' || text[j] == '\t'))
        {
            j++;
        }

        if (j >= text.Length)
        {
            i = j;
            return true;
        }

        if (text[j] == '\n')
        {
            i = j + 1;
            return true;
        }

        return false;
    }
}
