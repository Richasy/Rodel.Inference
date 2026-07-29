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
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> ListAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var glyphs = reporter.Glyphs;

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
        reporter.Blank();
        return 0;
    }

    /// <summary>Pins a build, points at a local one, or clears both.</summary>
    /// <param name="build">A build tag to pin, or null.</param>
    /// <param name="localPath">A directory holding a local build, or null.</param>
    /// <param name="latest">Whether to clear both settings.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> UseAsync(
        string? build,
        string? localPath,
        bool latest,
        CancellationToken cancellationToken)
    {
        var stated = new[] { build is { Length: > 0 }, localPath is { Length: > 0 }, latest }
            .Count(given => given);

        if (stated == 0)
        {
            Console.WriteLine("Nothing to select. Pass a build tag, --path <directory>, or --latest.");
            return 2;
        }

        // Refused rather than ranked. A precedence between two things stated in one command would
        // be a rule that exists only to disambiguate a command nobody needs to write.
        if (stated > 1)
        {
            Console.WriteLine("  x A build tag, --path and --latest each select a different backend.");
            Console.WriteLine("    State one.");
            return 2;
        }

        var existing = await StorePaths.LoadConfigurationAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false) ?? new StoreConfiguration();

        StoreConfiguration updated;

        if (latest)
        {
            updated = existing with { LlamaCppBuild = null, LlamaCppPath = null };
            Console.WriteLine("Cleared. The newest installed backend is used, and the newest upstream");
            Console.WriteLine("build is fetched when nothing is installed.");
        }
        else if (localPath is { Length: > 0 })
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

            updated = existing with { LlamaCppBuild = null, LlamaCppPath = local.Directory };
            Console.WriteLine($"Using your build at {local.Directory}");
            Console.WriteLine($"  it reports {local.Build}");
            Console.WriteLine($"  {local.ServerPath}");
            Console.WriteLine();
            Console.WriteLine("  This build is not verified and cannot be: it has no digest published");
            Console.WriteLine("  by a release API to compare against. rin doctor reports it as local.");
        }
        else
        {
            var tag = Normalize(build!);
            if (tag is null)
            {
                Console.WriteLine($"  x '{build}' is not a llama.cpp build tag.");
                Console.WriteLine("    expected something like b10176 — see rin backend ls");
                return 2;
            }

            updated = existing with { LlamaCppBuild = tag, LlamaCppPath = null };
            Console.WriteLine($"Pinned to {tag}.");

            using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);

            // Not installed is not an error: the pin is honoured by fetching exactly that build on
            // the next load. Saying so is what stops it looking like nothing happened.
            var present = context.Payloads.ListInstalled()
                .Any(entry => string.Equals(entry.Payload.Build, tag, StringComparison.OrdinalIgnoreCase));

            Console.WriteLine(present
                ? "  it is already installed"
                : "  it is not installed yet and will be fetched on the next model load");
        }

        await StorePaths.SaveConfigurationAsync(updated, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        Console.WriteLine();
        Console.WriteLine($"Saved to {StorePaths.DefaultConfigurationPath}");
        return 0;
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
    /// Describes what the settings select, without probing anything.
    /// </summary>
    /// <param name="options">The resolved backend settings.</param>
    /// <returns>A single line naming the selection and the setting behind it.</returns>
    internal static string DescribeSelection(LlamaCppRuntimeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        return options switch
        {
            { LocalPath: { Length: > 0 } path } => $"your own build at {path} (llamaCppPath)",
            { Build: { Length: > 0 } build } => $"{build}, pinned (llamaCppBuild)",
            _ => "the newest installed build; the newest upstream one when none is installed",
        };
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
        var candidates = LlamaCppPayloadResolver.Resolve(
            AcceleratorProbe.Detect(),
            architecture: AcceleratorProbe.ProcessArchitecture);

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
