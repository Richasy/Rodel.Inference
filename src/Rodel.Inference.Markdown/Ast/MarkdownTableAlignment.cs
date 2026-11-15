// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>The column alignment of a GFM table cell, set by the delimiter row's colons (extension 4.10).</summary>
public enum MarkdownTableAlignment
{
    /// <summary>No explicit alignment (<c>---</c>) — the renderer's default (left).</summary>
    None,

    /// <summary>Left-aligned (<c>:---</c>).</summary>
    Left,

    /// <summary>Center-aligned (<c>:--:</c>).</summary>
    Center,

    /// <summary>Right-aligned (<c>---:</c>).</summary>
    Right,
}
