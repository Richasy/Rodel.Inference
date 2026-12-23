// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.LlamaCpp;

using Spectre.Console;

namespace Rodel.Inference.Server;

internal static partial class BackendCommand
{
    /// <summary>Pins a build or a variant, points at a local one, or clears them.</summary>
    /// <param name="build">A build tag to pin, or null.</param>
    /// <param name="variant">A variant to pin, or null.</param>
    /// <param name="localPath">A directory holding a local build, or null.</param>
    /// <param name="latest">Whether to clear the settings.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// A build and a variant are independent because they have different lifetimes: a build pin is
    /// held until an upstream regression is fixed, while "this machine needs the older CUDA
    /// archive" stays true across every build. Stating both is therefore ordinary, and only
    /// <c>--path</c> and <c>--latest</c> conflict with them.
    /// </remarks>
    public static async Task<int> UseAsync(
        string? build,
        string? variant,
        string? localPath,
        bool latest,
        CancellationToken cancellationToken)
    {
        var pinning = build is { Length: > 0 } || variant is { Length: > 0 };
        var stated = new[] { pinning, localPath is { Length: > 0 }, latest }.Count(given => given);

        // Refused rather than ranked. A precedence between two things stated in one command would
        // be a rule that exists only to disambiguate a command nobody needs to write.
        if (stated > 1)
        {
            Console.WriteLine("  x A build or variant, --path and --latest each select a different backend.");
            Console.WriteLine("    State one.");
            return 2;
        }

        if (stated == 0)
        {
            return await ChooseAsync(cancellationToken).ConfigureAwait(false);
        }

        var existing = await StorePaths.LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false) ?? new StoreConfiguration();

        if (latest)
        {
            await SaveAsync(
                existing with { LlamaCppBuild = null, LlamaCppPath = null, LlamaCppVariant = null },
                cancellationToken).ConfigureAwait(false);

            Console.WriteLine("Cleared. The newest installed backend is used, and the newest upstream");
            Console.WriteLine("build is fetched when nothing is installed.");
            Console.WriteLine();
            Console.WriteLine($"Saved to {StorePaths.DefaultConfigurationPath}");
            return 0;
        }

        if (localPath is { Length: > 0 })
        {
            // Validated here, where it can still be corrected, rather than at the next model load.
            // A custom build that is silently ignored is the failure LM Studio's drop-in backends
            // have, and it presents as the default backend running with nothing said.
            LlamaCppPayload local;
            try
            {
                local = await LocalBackendBuild.ReadAsync(localPath, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is DirectoryNotFoundException
                or FileNotFoundException or InvalidOperationException)
            {
                Console.WriteLine($"  x {failure.Message}");
                Console.WriteLine("    the setting was not saved");
                return 1;
            }

            await SaveAsync(
                existing with { LlamaCppBuild = null, LlamaCppPath = local.Directory, LlamaCppVariant = null },
                cancellationToken).ConfigureAwait(false);

            Console.WriteLine($"Using your build at {local.Directory}");
            Console.WriteLine($"  it reports {local.Build}");
            Console.WriteLine($"  {local.ServerPath}");
            Console.WriteLine();
            Console.WriteLine("  This build is not verified and cannot be: it has no digest published");
            Console.WriteLine("  by a release API to compare against. rin doctor reports it as local.");
            Console.WriteLine();
            Console.WriteLine($"Saved to {StorePaths.DefaultConfigurationPath}");
            return 0;
        }

        string? tag = null;
        if (build is { Length: > 0 })
        {
            tag = Normalize(build);
            if (tag is null)
            {
                Console.WriteLine($"  x '{build}' is not a llama.cpp build tag.");
                Console.WriteLine("    expected something like b10176 — see rin backend ls");
                return 2;
            }
        }

        var token = variant?.Trim();
        if (token is { Length: > 0 } && !IsVariantToken(token))
        {
            Console.WriteLine($"  x '{variant}' is not a variant token.");
            Console.WriteLine("    see what this release publishes: rin backend ls --available");
            return 2;
        }

        return await ApplyAsync(
            existing,
            tag ?? CommandContext.Trimmed(existing.LlamaCppBuild),
            token is { Length: > 0 } ? token : CommandContext.Trimmed(existing.LlamaCppVariant),
            cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Reclaims an installed build.</summary>
    /// <param name="build">The build tag to remove.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> RemoveAsync(string build, CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var tag = Normalize(build);
        var matching = context.Payloads.ListInstalled()
            .Where(entry => string.Equals(entry.Payload.Build, tag, StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (matching.Count == 0)
        {
            Console.WriteLine($"  x {build} is not installed.");
            Console.WriteLine("    see what is: rin backend ls");
            return 1;
        }

        // The one guard, and it is derived rather than invented: removing the build that is pinned
        // leaves a configuration naming something absent, which is the state every "selected runtime
        // is missing" report upstream describes.
        if (string.Equals(context.Backend.Build, tag, StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine($"  x {tag} is pinned, so removing it would leave nothing to run.");
            Console.WriteLine("    pin another build first, or: rin backend use --latest");
            return 1;
        }

        var freed = 0L;
        foreach (var entry in matching)
        {
            if (context.Payloads.Remove(entry.Payload.Directory))
            {
                freed += entry.SizeBytes;
                Console.WriteLine($"Removed {entry.Payload.Build} {entry.Payload.Id}");
            }
        }

        Console.WriteLine($"{ConsoleReporter.Format(freed)} reclaimed.");
        return 0;
    }

    /// <summary>
    /// Asks which variant to use, when a person is there to answer.
    /// </summary>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// The non-interactive path is the refusal, not the question: the list is printed and the
    /// command exits non-zero naming the flag that would have done it. That is winget's shape,
    /// which <c>ShortNameRefusal</c> already follows, and it is what podman's prompt lacked.
    /// </remarks>
    private static async Task<int> ChooseAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        Release release;
        try
        {
            release = await context.Payloads.GetLatestReleaseAsync(cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is HttpRequestException or InvalidOperationException)
        {
            reporter.Blank();
            reporter.Rich($"[red]{reporter.Glyphs.Bad}[/] could not read the upstream release list");
            reporter.Note(failure.Message);
            reporter.Blank();
            return 1;
        }

        var offers = OffersFor(context, release);
        if (offers.Count == 0)
        {
            reporter.Blank();
            reporter.Rich("[yellow]this release publishes nothing for this platform[/]");
            reporter.Blank();
            return 1;
        }

        if (!BackendPicker.CanPrompt(reporter.Console))
        {
            reporter.Blank();
            reporter.Section($"Published by {release.Tag}", $"{offers.Count} for this platform");
            reporter.Columns(BackendPicker.Rows(offers, reporter.Glyphs));
            reporter.Blank();
            reporter.Rich("[yellow]this terminal cannot show a chooser[/]");
            reporter.Rich("state one instead  [blue]rin backend use --variant <variant>[/]");
            reporter.Blank();
            return 2;
        }

        var chosen = BackendPicker.Ask(reporter.Console, offers);

        var existing = await StorePaths.LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false) ?? new StoreConfiguration();

        return await ApplyAsync(existing, CommandContext.Trimmed(existing.LlamaCppBuild), chosen.Variant, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Saves a pin and fetches what it names.
    /// </summary>
    /// <param name="existing">The configuration to update.</param>
    /// <param name="build">The build to pin, or null for the newest.</param>
    /// <param name="variant">The variant to pin, or null to resolve it.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// The payload is fetched now rather than at the next model load, so a build or variant that
    /// cannot be obtained fails while the person who asked for it is still looking. Reporting
    /// success and failing later is how a pin comes to name something absent.
    /// </remarks>
    private static async Task<int> ApplyAsync(
        StoreConfiguration existing,
        string? build,
        string? variant,
        CancellationToken cancellationToken)
    {
        await SaveAsync(
            existing with { LlamaCppBuild = build, LlamaCppPath = null, LlamaCppVariant = variant },
            cancellationToken).ConfigureAwait(false);

        Console.WriteLine(build is { Length: > 0 } ? $"Pinned to {build}." : "Build follows the newest.");
        Console.WriteLine(variant is { Length: > 0 }
            ? $"Variant {variant}."
            : "Variant is resolved from this machine's accelerators.");
        Console.WriteLine();
        Console.WriteLine($"Saved to {StorePaths.DefaultConfigurationPath}");
        Console.WriteLine();

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        using var context = await CommandContext
            .CreateAsync(payloadProgress: reporter.PayloadProgress(), cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var runtime = new LlamaCppRuntime(context.Payloads, context.Backend);
        var candidates = context.Backend.ResolveCandidates(AcceleratorProbe.Detect());

        try
        {
            var selection = await runtime.SelectBackendAsync(candidates, cancellationToken)
                .ConfigureAwait(false);

            reporter.EndProgress();
            reporter.Rich($"[green]{reporter.Glyphs.Ok}[/] {Markup.Escape(selection.Payload.Build)} "
                + $"{Markup.Escape(selection.Payload.Id.ToString())}");
            reporter.Path(selection.Payload.Directory);
            reporter.Blank();
            return 0;
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            reporter.EndProgress();
            reporter.Rich($"[red]{reporter.Glyphs.Bad}[/] the setting was saved, but that backend "
                + "could not be obtained");
            reporter.Note(failure.Message);
            reporter.Blank();
            reporter.Rich("see what is published  [blue]rin backend ls --available[/]");
            reporter.Rich("or undo this  [blue]rin backend use --latest[/]");
            reporter.Blank();
            return 1;
        }
    }

    private static async Task SaveAsync(StoreConfiguration configuration, CancellationToken cancellationToken)
        => await StorePaths.SaveConfigurationAsync(configuration, cancellationToken: cancellationToken)
            .ConfigureAwait(false);
}
