// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// A half-open <c>[Start, End)</c> range of UTF-16 offsets into the source markdown that an AST node came from. Coarse
/// (block-level) in this release; it is the seam a future selection-to-markdown round-trip and incremental reparse
/// build on. An unset span is <see cref="Empty"/> (both ends zero).
/// </summary>
/// <param name="Start">The inclusive start offset into the source string.</param>
/// <param name="End">The exclusive end offset into the source string.</param>
public readonly record struct SourceSpan(int Start, int End)
{
    /// <summary>The empty span (both ends zero).</summary>
    public static SourceSpan Empty => default;

    /// <summary>The number of source characters the span covers.</summary>
    public int Length => End - Start;
}
