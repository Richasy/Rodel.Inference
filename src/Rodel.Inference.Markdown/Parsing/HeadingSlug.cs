// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Rodel.Inference.Markdown;

/// <summary>
/// The device-free GitHub-style heading slug: it lowercases, removes punctuation / symbols / emoji, hyphenates spaces,
/// and keeps Unicode letters, decimal digits, combining marks, connector punctuation (<c>_</c>), and existing hyphens
/// (the <c>github-slugger</c> rule, what markdown-it-anchor uses for GitHub-compatible ids). Per-document duplicates are
/// deduplicated with a numeric suffix (<c>foo</c>, <c>foo-1</c>, <c>foo-2</c>) by a <see cref="SlugAllocator"/>.
/// </summary>
internal static class HeadingSlug
{
    /// <summary>Computes the base slug for a heading's plain text (before deduplication). An all-punctuation heading yields the empty string.</summary>
    public static string Slug(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return string.Empty;
        }

        // Lowercase first (GitHub slugs are lower), then keep only slug-allowed runes; a literal space becomes a hyphen.
        var lowered = text.ToLowerInvariant();
        var builder = new StringBuilder(lowered.Length);
        Span<char> chars = stackalloc char[2];
        foreach (var rune in lowered.EnumerateRunes())
        {
            if (rune.Value == ' ')
            {
                builder.Append('-');
            }
            else if (rune.Value == '-' || IsKept(rune))
            {
                var n = rune.EncodeToUtf16(chars);
                builder.Append(chars[..n]);
            }
        }

        return builder.ToString();
    }

    // Keep Unicode letters, decimal digits, combining marks and connector punctuation (e.g. '_'); drop everything else
    // (symbols, emoji, most punctuation, controls) — the kept set of GitHub's generated slug regex.
    private static bool IsKept(Rune rune) => Rune.GetUnicodeCategory(rune) switch
    {
        UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
            or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter => true,
        UnicodeCategory.DecimalDigitNumber => true,
        UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark => true,
        UnicodeCategory.ConnectorPunctuation => true,
        _ => false,
    };
}

/// <summary>
/// Allocates per-document-unique slugs: the first occurrence keeps its base slug, later collisions get a numeric suffix
/// (<c>foo</c>, <c>foo-1</c>, <c>foo-2</c>; an empty base goes <c>""</c>, <c>"-1"</c>, <c>"-2"</c>) — the
/// <c>github-slugger</c> deduplication. One instance per document so two identical headings never collide.
/// </summary>
internal sealed class SlugAllocator
{
    private readonly Dictionary<string, int> _occurrences = [];

    /// <summary>Slugifies and deduplicates one heading's text against the slugs already allocated in this document.</summary>
    public string Allocate(string text)
    {
        var baseSlug = HeadingSlug.Slug(text);
        if (!_occurrences.TryGetValue(baseSlug, out var count))
        {
            _occurrences[baseSlug] = 0;
            return baseSlug;
        }

        string candidate;
        do
        {
            count++;
            candidate = baseSlug + "-" + count.ToString(CultureInfo.InvariantCulture);
        }
        while (_occurrences.ContainsKey(candidate));

        _occurrences[baseSlug] = count;
        _occurrences[candidate] = 0;
        return candidate;
    }
}
