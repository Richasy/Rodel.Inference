// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Markdown;

/// <summary>
/// The severity of a GitHub-flavored Markdown <em>alert</em> (a callout) — a block quote whose first line is
/// <c>[!NOTE]</c> / <c>[!TIP]</c> / <c>[!IMPORTANT]</c> / <c>[!WARNING]</c> / <c>[!CAUTION]</c> (case-insensitive). The
/// alert keeps <see cref="MarkdownBlockKind.BlockQuote"/> as its kind and carries the severity on
/// <see cref="MarkdownBlock.Alert"/>; a block quote that is not an alert carries <see langword="null"/>. The renderer
/// maps the severity to a coloured callout card (accent + icon + a default title + the rest of the quote as the body).
/// </summary>
public enum MarkdownAlertSeverity
{
    /// <summary>A neutral note (<c>[!NOTE]</c>) — useful information the reader should know even when skimming. Rendered in the accent/blue chrome with an info icon.</summary>
    Note,

    /// <summary>A tip (<c>[!TIP]</c>) — helpful advice for doing things better or more easily. Rendered in the success/green chrome with a light-bulb icon.</summary>
    Tip,

    /// <summary>Important information (<c>[!IMPORTANT]</c>) — key information the reader needs to know to achieve their goal. Rendered in the purple chrome with a report icon.</summary>
    Important,

    /// <summary>A warning (<c>[!WARNING]</c>) — urgent information that needs immediate reader attention to avoid problems. Rendered in the caution/amber chrome with a warning-triangle icon.</summary>
    Warning,

    /// <summary>A caution (<c>[!CAUTION]</c>) — advice about risks or negative outcomes of certain actions. Rendered in the critical/red chrome with a stop icon.</summary>
    Caution,
}
