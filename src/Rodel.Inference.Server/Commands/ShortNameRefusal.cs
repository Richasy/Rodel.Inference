// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>
/// Explains why a short name was not run, and names what to run instead.
/// </summary>
/// <remarks>
/// <para>
/// <b>The alternatives are printed, and nothing is prompted for.</b> This is winget's shape: an
/// ambiguous name produces <c>Multiple packages found matching input criteria. Please refine the
/// input.</c> together with the matching rows, and a non-zero exit — pinned by winget's own
/// end-to-end test (<c>src/AppInstallerCLIE2ETests/InstallCommand.cs</c> asserting
/// <c>ERROR_MULTIPLE_APPLICATIONS_FOUND</c>). Podman is the counter-example: its <c>enforcing</c>
/// short-name mode does prompt, through <c>promptui.Select</c>, and the prompt is what broke —
/// <see href="https://github.com/containers/podman/issues/16629">#16629</see> inside tmux and the
/// VS Code terminal, where <c>IsTerminal()</c> reports false,
/// <see href="https://github.com/containers/podman/issues/11489">#11489</see> in a non-interactive
/// VM shell, and <see href="https://github.com/containers/podman/issues/12320">#12320</see> for
/// Docker-compatible API clients.
/// </para>
/// <para>
/// The same resolution serves an interactive <c>rin run</c>, a scriptable <c>rin pull</c> and the
/// SDK, which can never prompt. Deciding by whether standard output is a terminal would mean a
/// command that works in a shell and fails in CI.
/// </para>
/// <para>
/// A pure function of the reference and the index so the wording can be asserted without a console,
/// in the manner of <see cref="RunPlacementPolicy"/>.
/// </para>
/// </remarks>
internal static class ShortNameRefusal
{
    /// <summary>How many quantizations to offer before the list becomes noise.</summary>
    private const int MaxQuantizations = 6;

    /// <summary>How many near-miss aliases to name.</summary>
    private const int MaxSuggestions = 6;

    /// <summary>
    /// Composes the refusal.
    /// </summary>
    /// <param name="reference">The short name as the user wrote it.</param>
    /// <param name="state">The index that was consulted, and how old it is.</param>
    /// <param name="command">The command the user ran, such as <c>run</c> or <c>pull</c>.</param>
    /// <returns>The lines to print, without indentation.</returns>
    public static IReadOnlyList<string> Compose(ModelReference reference, IndexState state, string command)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(state);
        ArgumentException.ThrowIfNullOrWhiteSpace(command);

        var alias = reference.Name;

        if (state.Origin is IndexOrigin.None || state.Index.Models.Count == 0)
        {
            return
            [
                $"'{reference}' is a short name, and no model index is available to say what it names.",
                string.Empty,
                "Fetch the index:              rin index refresh",
                $"Or name a repository:         rin {command} hf:owner/repository:QUANT",
            ];
        }

        return state.Index.Find(alias) is { } model
            ? Names(reference, model, state, command)
            : Unknown(alias, state, command);
    }

    /// <summary>Composes the refusal for a name the index does carry.</summary>
    /// <param name="reference">The short name as written.</param>
    /// <param name="model">What the index says it names.</param>
    /// <param name="state">The index state, for its age.</param>
    /// <param name="command">The command the user ran.</param>
    /// <returns>The lines to print.</returns>
    private static List<string> Names(
        ModelReference reference,
        IndexedModel model,
        IndexState state,
        string command)
    {
        var qualified = $"{model.Source}:{model.Repository}";

        var lines = new List<string>
        {
            $"'{reference}' is a short name. Short names are not executable.",
            string.Empty,
            $"Today the index names {qualified} for it:",
            string.Empty,
        };

        // A tag the caller wrote is a quantization and carries over unchanged, so the one line they
        // are offered is the one they asked for.
        if (reference.Tag is { } tag)
        {
            var size = model.Quantizations
                .FirstOrDefault(q => string.Equals(q.Tag, tag, StringComparison.OrdinalIgnoreCase));

            lines.Add(size is null
                ? $"  rin {command} {qualified}:{tag}"
                : $"  rin {command} {qualified}:{tag}".PadRight(58)
                    + ConsoleReporter.Format(size.SizeBytes));
        }
        else
        {
            lines.Add($"  rin {command} {qualified}".PadRight(58) + "the default quantization");

            foreach (var quantization in model.Quantizations
                .OrderBy(q => q.SizeBytes)
                .Take(MaxQuantizations))
            {
                lines.Add($"  rin {command} {qualified}:{quantization.Tag}".PadRight(58)
                    + ConsoleReporter.Format(quantization.SizeBytes));
            }
        }

        lines.Add(string.Empty);
        lines.Add("That name is one crawl's conclusion about a third-party registry, and a refresh");
        lines.Add($"can point it somewhere else — so it is not run for you · {state}");

        return lines;
    }

    /// <summary>Composes the refusal for a name the index does not carry.</summary>
    /// <param name="alias">The short name as written.</param>
    /// <param name="state">The index consulted.</param>
    /// <param name="command">The command the user ran.</param>
    /// <returns>The lines to print.</returns>
    private static List<string> Unknown(string alias, IndexState state, string command)
    {
        var lines = new List<string> { $"'{alias}' is not a name the model index carries." };

        // Naming the near misses is the difference between a dead end and a next step, and it is
        // the gap RamaLama had to close after shipping: its own hard error left users with no way
        // to discover which names were valid, answered later by `ramalama info` (#1263).
        //
        // The index's own search, so the names offered here are exactly the names `rin search`
        // would return for the same text. Two definitions of "near" would eventually disagree, and
        // the suggestion that is not reproducible by the command it recommends is the wrong one.
        var near = state.Index.Search(alias)
            .Select(m => m.Alias)
            .Take(MaxSuggestions)
            .ToList();

        lines.Add(string.Empty);

        if (near.Count > 0)
        {
            lines.Add($"Close matches: {string.Join(", ", near)}");
            lines.Add(string.Empty);
            lines.Add($"See what those name:          rin search {alias}");
        }
        else
        {
            lines.Add($"Search for one:               rin search {alias}");
        }

        lines.Add($"Or name a repository:         rin {command} hf:owner/repository:QUANT");

        return lines;
    }
}
