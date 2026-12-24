// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Presents the backend variants a release offers, and lets a person at a terminal pick one.
/// </summary>
/// <remarks>
/// <para>
/// A picker here does not contradict the two rules this repository already has against prompting.
/// ADR 0014 refuses to prompt when resolving a model name and ADR 0010 refuses to ask which worker
/// to use, and both are about <em>automatic</em> paths that may be scripted or reached from the SDK,
/// which can never answer a question. <c>rin backend</c> is a management command a person invokes
/// on purpose.
/// </para>
/// <para>
/// What does carry over is the shape of the refusal. Every prompt has a flag that does the same
/// thing, and a terminal that cannot prompt is answered with the list and a non-zero exit rather
/// than with a question — the winget behaviour <c>ShortNameRefusal</c> already follows. podman's
/// failure was not that it prompted but that prompting was the only route, which broke inside tmux
/// and VS Code (<a href="https://github.com/containers/podman/issues/16629">#16629</a>), in a
/// non-interactive shell (<a href="https://github.com/containers/podman/issues/11489">#11489</a>)
/// and for API clients (<a href="https://github.com/containers/podman/issues/12320">#12320</a>).
/// </para>
/// <para>
/// Measured before being relied on: <c>SelectionPrompt</c> publishes under NativeAOT with zero IL
/// warnings, and on a non-interactive terminal it throws rather than hanging — which is why it is
/// never reached without <see cref="CanPrompt"/> agreeing first.
/// </para>
/// </remarks>
internal static class BackendPicker
{
    /// <summary>
    /// Whether a question may be asked here.
    /// </summary>
    /// <param name="console">The console the prompt would be shown on.</param>
    /// <returns>Whether both streams are a terminal that can draw a prompt.</returns>
    /// <remarks>
    /// Both directions are tested, as <c>gh</c> does: output being a terminal is not enough,
    /// because the answer arrives on input. Spectre's own capability check covers the case where
    /// the terminal exists but cannot render one.
    /// </remarks>
    public static bool CanPrompt(IAnsiConsole console)
    {
        ArgumentNullException.ThrowIfNull(console);

        return !Console.IsInputRedirected
            && !Console.IsOutputRedirected
            && console.Profile.Capabilities.Interactive;
    }

    /// <summary>
    /// Renders the offers as rows.
    /// </summary>
    /// <param name="offers">What the release publishes for this machine.</param>
    /// <param name="glyphs">The glyph set in use.</param>
    /// <returns>The rows, header first.</returns>
    /// <remarks>
    /// Four facts, each earned by a failure rather than by completeness. <b>Size</b>, because the
    /// choice ranges from 17 MB to 308 MB and LM Studio
    /// <a href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089">#2089</a> is
    /// literally a request for this inventory. <b>Detected</b>, because it is this machine's own
    /// answer and the reader is choosing against it. <b>Installed</b>, because that download costs
    /// nothing. <b>Verified</b>, because ADR 0012 exists and a check nobody can see stops happening.
    /// <para>
    /// Deliberately absent: a predicted speed, which ADR 0016 deferred and which would borrow the
    /// credibility of the exact sizes beside it; the digest itself, which is not actionable while
    /// choosing; and the driver version a variant needs, which would require the hand-maintained
    /// table ADR 0016 D4 rejected.
    /// </para>
    /// <para>
    /// The mark reads <em>detected</em> and not <em>recommended</em>. Detection is a file-presence
    /// test, and this repository's own measurement has it being wrong: a Quadro P620 reported CUDA
    /// and the CUDA payload then enumerated no devices at all.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<ConsoleRow> Rows(
        IReadOnlyList<BackendOffer> offers,
        ConsoleGlyphs glyphs)
    {
        ArgumentNullException.ThrowIfNull(offers);
        ArgumentNullException.ThrowIfNull(glyphs);

        var rows = new List<ConsoleRow>
        {
            ConsoleRow.Of(
                ConsoleCell.Left("[grey]VARIANT[/]"),
                ConsoleCell.Right("[grey]SIZE[/]"),
                ConsoleCell.Left("[grey]ON THIS MACHINE[/]"),
                ConsoleCell.Left("[grey]STATE[/]")),
        };

        foreach (var offer in offers)
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(offer.Variant)),
                ConsoleCell.Right(ConsoleReporter.Format(offer.SizeBytes)),
                ConsoleCell.Left(DescribeMachine(offer, glyphs)),
                ConsoleCell.Left(Describe(offer))));
        }

        return rows;
    }

    /// <summary>
    /// Says what this machine has to do with a variant.
    /// </summary>
    /// <param name="offer">The offer.</param>
    /// <param name="glyphs">The glyph set in use.</param>
    /// <returns>The cell text.</returns>
    /// <remarks>
    /// The CPU archive is always a candidate — it is the terminal fallback every machine can run —
    /// so marking it as detected would put a tick beside something no probe found and leave a
    /// reader unable to tell which ticks are hardware findings.
    /// </remarks>
    private static string DescribeMachine(BackendOffer offer, ConsoleGlyphs glyphs)
    {
        if (!offer.Id.IsAccelerated)
        {
            return "  [grey]always works[/]";
        }

        return offer.Detected
            ? $"[green]{glyphs.Ok}[/] [grey]detected[/]"
            : "  [grey]not detected[/]";
    }

    /// <summary>
    /// Asks which variant to use.
    /// </summary>
    /// <param name="console">The console to draw on.</param>
    /// <param name="offers">What the release publishes for this machine.</param>
    /// <returns>The chosen offer.</returns>
    public static BackendOffer Ask(IAnsiConsole console, IReadOnlyList<BackendOffer> offers)
    {
        ArgumentNullException.ThrowIfNull(console);
        ArgumentNullException.ThrowIfNull(offers);

        var prompt = new SelectionPrompt<BackendOffer>()
            .Title("Which backend should this machine use?")
            .PageSize(12)
            .UseConverter(Label);

        prompt.AddChoices(offers);

        return console.Prompt(prompt);
    }

    /// <summary>
    /// Builds one line of the picker.
    /// </summary>
    /// <param name="offer">The offer.</param>
    /// <returns>The label.</returns>
    /// <remarks>
    /// Internal rather than private so the labels can be asserted without a terminal. The prompt
    /// itself cannot be exercised in a test — it needs a real one — so what is testable is what it
    /// would say.
    /// </remarks>
    internal static string Label(BackendOffer offer)
    {
        ArgumentNullException.ThrowIfNull(offer);

        var size = ConsoleReporter.Format(offer.SizeBytes).PadLeft(8);
        var detected = offer.Id.IsAccelerated
            ? offer.Detected ? "detected" : string.Empty
            : "always works";
        var state = offer.IsInstalled ? "installed" : string.Empty;

        var notes = string.Join(" · ", new[] { detected, state }.Where(note => note.Length > 0));

        return notes.Length > 0
            ? $"{offer.Variant,-22} {size}   {notes}"
            : $"{offer.Variant,-22} {size}";
    }

    private static string Describe(BackendOffer offer)
    {
        if (!offer.IsInstalled)
        {
            return offer.HasDigest
                ? "[grey]not installed[/]"
                : "[yellow]not installed, no digest published[/]";
        }

        return BackendCommand.DescribeVerification(offer.InstalledDirectory!) == "verified"
            ? "[green]installed, verified[/]"
            : "[yellow]installed, unverified[/]";
    }
}
