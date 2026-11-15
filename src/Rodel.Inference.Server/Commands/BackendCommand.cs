// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Payloads;
using Rodel.Inference.Runtime.LlamaCpp;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Lists, selects and reclaims llama.cpp builds.
/// </summary>
/// <remarks>
/// <para>
/// The reason this exists is that a backend update can break a machine that was working, and the
/// only recovery anywhere else is to downgrade the whole application: ollama
/// <see href="https://github.com/ollama/ollama/issues/13529">#13529</see> (a vendor sync renamed a
/// tensor and models stopped loading),
/// <see href="https://github.com/ollama/ollama/issues/11299">#11299</see> (startup time regression),
/// <see href="https://github.com/ollama/ollama/issues/16415">#16415</see> (34 to 5 tokens per second
/// because a new backend raised the driver floor) and
/// <see href="https://github.com/ollama/ollama/issues/16698">#16698</see> (a runner that stopped
/// releasing its cache). LM Studio
/// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/351">#351</see> is the same
/// shape with corrupted output rather than a crash.
/// </para>
/// <para>
/// Because payloads already coexist under <c>&lt;build&gt;-&lt;variant&gt;</c>, the machinery for
/// holding several builds was there; what was missing was any way to say which one to use.
/// </para>
/// </remarks>
internal static class BackendCommand
{
    /// <summary>Lists what is installed, and which build is in effect.</summary>
    /// <param name="available">Whether to list what upstream publishes instead.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> ListAsync(bool available, CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var glyphs = reporter.Glyphs;

        if (available)
        {
            return await ListAvailableAsync(context, reporter, cancellationToken).ConfigureAwait(false);
        }

        reporter.Blank();
        reporter.Section("Selected", null);
        reporter.Rich($"[grey]{Markup.Escape(DescribeSelection(context.Backend))}[/]");

        var installed = context.Payloads.ListInstalled();

        reporter.Blank();
        reporter.Section("Installed", installed.Count == 0
            ? null
            : $"{installed.Count} build(s) {glyphs.Separator} "
                + $"{ConsoleReporter.Format(installed.Sum(entry => entry.SizeBytes))}");

        if (installed.Count == 0)
        {
            reporter.Rich("[grey]nothing yet; a backend is fetched the first time a model runs[/]");
            reporter.Blank();
            return 0;
        }

        var active = context.Backend.LocalPath is null
            ? await ActiveDirectoryAsync(context, cancellationToken).ConfigureAwait(false)
            : null;

        var rows = new List<ConsoleRow>
        {
            ConsoleRow.Of(
                ConsoleCell.Left("[grey]BUILD[/]"),
                ConsoleCell.Left("[grey]VARIANT[/]"),
                ConsoleCell.Right("[grey]SIZE[/]"),
                ConsoleCell.Left("[grey]VERIFIED[/]")),
        };

        foreach (var entry in installed)
        {
            var isActive = string.Equals(
                entry.Payload.Directory,
                active,
                StringComparison.OrdinalIgnoreCase);

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(isActive
                    ? $"[green]{glyphs.Ok}[/] {Markup.Escape(entry.Payload.Build)}"
                    : $"  {Markup.Escape(entry.Payload.Build)}"),
                ConsoleCell.Left($"[grey]{Markup.Escape(entry.Payload.Id.ToString())}[/]"),
                ConsoleCell.Right(ConsoleReporter.Format(entry.SizeBytes)),
                ConsoleCell.Left(DescribeVerification(entry.Payload.Directory) == "verified"
                    ? "[grey]verified[/]"
                    : "[yellow]unknown[/]")));
        }

        reporter.Columns(rows);
        reporter.Path(context.Paths.LlamaCppPayloads);

        reporter.Blank();
        reporter.Rich("pin one with  [blue]rin backend use <build>[/]");
        reporter.Rich("reclaim one with  [blue]rin backend rm <build>[/]");
        reporter.Rich("see what upstream publishes  [blue]rin backend ls --available[/]");
        reporter.Blank();
        return 0;
    }

    /// <summary>
    /// Lists the variants upstream publishes for this machine.
    /// </summary>
    /// <param name="context">The command context.</param>
    /// <param name="reporter">Where to write.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// This is the answer to "what may I pass to <c>--variant</c>", and it is read from the release
    /// rather than from a list compiled in here, because upstream's own tokens move: at b10182 the
    /// OpenVINO archive is <c>openvino-2026.2.1</c>. ollama has the same setting and no such
    /// listing, which is <see href="https://github.com/ollama/ollama/issues/3891">#3891</see>.
    /// </remarks>
    private static async Task<int> ListAvailableAsync(
        CommandContext context,
        ConsoleReporter reporter,
        CancellationToken cancellationToken)
    {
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
            reporter.Rich("what is already installed  [blue]rin backend ls[/]");
            reporter.Blank();
            return 1;
        }

        var offers = OffersFor(context, release);

        reporter.Blank();
        reporter.Section($"Published by {release.Tag}", $"{offers.Count} for this platform");

        if (offers.Count == 0)
        {
            reporter.Rich("[yellow]this release publishes nothing for this platform[/]");
            reporter.Blank();
            return 1;
        }

        reporter.Columns(BackendPicker.Rows(offers, reporter.Glyphs));

        reporter.Blank();
        reporter.Rich("choose one with  [blue]rin backend use --variant <variant>[/]");
        reporter.Rich("or pick from a list  [blue]rin backend use[/]");
        reporter.Blank();
        return 0;
    }

    /// <summary>Builds the offer list for this machine from a release.</summary>
    /// <param name="context">The command context.</param>
    /// <param name="release">The release to read.</param>
    /// <returns>The offers, best first.</returns>
    private static IReadOnlyList<BackendOffer> OffersFor(CommandContext context, Release release)
    {
        var installed = new Dictionary<LlamaCppPayloadId, string>();
        foreach (var entry in context.Payloads.ListInstalled())
        {
            installed.TryAdd(entry.Payload.Id, entry.Payload.Directory);
        }

        // What this machine's hardware offers, which is what the "detected" mark means. Not the
        // options' candidate list: with a variant pinned that is one entry, and marking only the
        // pinned row as detected would answer a question about the hardware with the configuration.
        var candidates = LlamaCppPayloadResolver.Resolve(
            AcceleratorProbe.Detect(),
            architecture: AcceleratorProbe.ProcessArchitecture);

        var platform = LlamaCppPayloadResolver.Resolve(
            [],
            architecture: AcceleratorProbe.ProcessArchitecture)[0];

        return BackendCatalogue.Offers(
            release.Assets.Select(asset => asset.Name),
            candidates,
            name => release.Find(name)?.SizeBytes ?? 0,
            name => release.Find(name)?.Digest,
            installed,
            platform.Os,
            platform.Arch);
    }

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
            tag ?? Trimmed(existing.LlamaCppBuild),
            token is { Length: > 0 } ? token : Trimmed(existing.LlamaCppVariant),
            cancellationToken).ConfigureAwait(false);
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

        return await ApplyAsync(existing, Trimmed(existing.LlamaCppBuild), chosen.Variant, cancellationToken)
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

    private static string? Trimmed(string? value) =>
        string.IsNullOrWhiteSpace(value) ? null : value.Trim();

    /// <summary>
    /// Whether a string could be an upstream variant token.
    /// </summary>
    /// <param name="value">The value as written.</param>
    /// <returns>Whether it is shaped like one.</returns>
    /// <remarks>
    /// Shape only, never a list of known tokens: upstream's own carry versions that move, so a
    /// compiled-in set would start refusing archives that exist. What a release actually publishes
    /// is answered by <c>rin backend ls --available</c>, and a token naming nothing fails loudly at
    /// the fetch this command performs.
    /// </remarks>
    internal static bool IsVariantToken(string value) =>
        !string.IsNullOrWhiteSpace(value)
        && value.Length <= 40
        && value.All(character => char.IsAsciiLetterOrDigit(character) || character is '-' or '.');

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
    /// Describes what the settings select, without probing anything.
    /// </summary>
    /// <param name="options">The resolved backend settings.</param>
    /// <returns>A single line naming the selection and the setting behind it.</returns>
    /// <remarks>
    /// The variant is named whenever one is pinned, because it decides what runs just as much as
    /// the build does. A line that reported only the build would say "the newest installed build"
    /// on a machine pinned to <c>cuda-12.4</c> — true about half the selection and silent about the
    /// half somebody chose deliberately.
    /// </remarks>
    internal static string DescribeSelection(LlamaCppRuntimeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (options.LocalPath is { Length: > 0 } path)
        {
            return $"your own build at {path} (llamaCppPath)";
        }

        var build = options.Build is { Length: > 0 } pinned
            ? $"{pinned}, pinned (llamaCppBuild)"
            : "the newest installed build; the newest upstream one when none is installed";

        return options.Variant is { Length: > 0 } variant
            ? $"{build}, variant {variant} (llamaCppVariant)"
            : build;
    }

    /// <summary>
    /// Reads back what a payload was verified against.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <returns>A short description.</returns>
    /// <remarks>
    /// Read from the record written at install, never recomputed: re-hashing a CUDA payload costs
    /// well over a hundred megabytes of reading to restate a decision already made (ADR 0012 D6).
    /// </remarks>
    internal static string DescribeVerification(string directory)
    {
        var digest = PayloadRecord.Read(directory)?.Assets.FirstOrDefault()?.Digest;
        return digest is { Length: > 0 } ? "verified" : "unknown";
    }

    /// <summary>
    /// Reads a build tag as the user wrote it.
    /// </summary>
    /// <param name="value">The value.</param>
    /// <returns>The normalized tag, or null when it is not one.</returns>
    /// <remarks>
    /// The <c>b</c> prefix is optional on the way in, because <c>llama-server --version</c> prints
    /// the number without it and somebody reading that will type what they saw. It is always
    /// present on the way out, so one spelling reaches the release feed and the directory names.
    /// </remarks>
    internal static string? Normalize(string? value)
    {
        var trimmed = value?.Trim();
        if (string.IsNullOrEmpty(trimmed))
        {
            return null;
        }

        var digits = trimmed[0] is 'b' or 'B' ? trimmed[1..] : trimmed;

        return digits.Length is > 0 and <= 12 && digits.All(char.IsAsciiDigit)
            ? "b" + digits
            : null;
    }

    /// <summary>Finds which installed directory a load would currently use.</summary>
    private static async ValueTask<string?> ActiveDirectoryAsync(
        CommandContext context,
        CancellationToken cancellationToken)
    {
        var runtime = new LlamaCppRuntime(context.Payloads, context.Backend);

        // The options resolve the candidates, so a pinned variant is honoured. Asking the raw
        // resolver here reported the automatic first choice instead, which put the tick beside
        // cuda-13.3 on a machine whose configuration said `variant vulkan` two lines above it.
        var candidates = context.Backend.ResolveCandidates(AcceleratorProbe.Detect());

        try
        {
            var selection = await runtime.SelectBackendAsync(candidates, cancellationToken)
                .ConfigureAwait(false);

            return selection.Payload.Directory;
        }
        catch (Exception failure) when (failure is not OperationCanceledException)
        {
            // An inventory that cannot be printed because the selection is broken would hide the
            // list somebody needs in order to fix the selection.
            return null;
        }
    }
}
