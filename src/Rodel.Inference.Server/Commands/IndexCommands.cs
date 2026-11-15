// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Spectre.Console;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>Builds the published index by crawling the registries.</summary>
/// <remarks>
/// Ships in the CLI rather than living in a private tool so that the published artifact can be
/// reproduced and diffed by anybody. An index nobody outside CI can rebuild is a curated list with
/// extra steps.
/// </remarks>
internal static class IndexBuildCommand
{
    public static async Task<int> ExecuteAsync(
        string outputPath,
        int top,
        CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        Console.WriteLine($"Crawling {context.Sources.Count} registries, top {top} of each.");

        var crawler = new ModelIndexCrawler(
            context.Sources,
            filter: null,
            new GgufHeaderReader(),
            context.Http);

        var progress = new Progress<string>(line => Console.WriteLine($"  {line}"));

        CrawlReport report;
        try
        {
            report = await crawler
                .BuildAsync(top, DateTimeOffset.UtcNow, progress, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (HttpRequestException failure)
        {
            Console.Error.WriteLine($"Crawl failed: {failure.Message}");
            return 1;
        }

        Console.WriteLine($"Considered {report.Considered}, admitted {report.Index.Models.Count}.");
        foreach (var (verdict, count) in report.Rejections.OrderByDescending(entry => entry.Value))
        {
            Console.WriteLine($"  rejected {count,5}  {verdict}");
        }

        if (report.Index.Models.Count == 0)
        {
            // Publishing an empty index would replace every client's working copy with nothing.
            Console.Error.WriteLine("Refusing to write an index with no models in it.");
            return 1;
        }

        var directory = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var json = JsonSerializer.Serialize(report.Index, ModelIndexJson.Write); await File.WriteAllTextAsync(outputPath, json, cancellationToken).ConfigureAwait(false);

        Console.WriteLine($"Wrote {outputPath}.");
        return 0;
    }
}

/// <summary>Refreshes the cached index now, rather than waiting for it to expire.</summary>
internal static class IndexRefreshCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var before = context.Index.GetOffline();
        Console.WriteLine($"Endpoint {context.ModelIndexEndpoint}");

        var after = await context.Index
            .GetAsync(force: true, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        if (after.Failure is { } failure)
        {
            // Reported, not thrown. The previous answer is still usable, and saying so is the
            // difference between a degraded feature and a broken tool.
            Console.WriteLine($"Refresh failed: {failure}");
            Console.WriteLine($"Still using: {after}");
            return 1;
        }

        Console.WriteLine($"Now: {after}");

        var added = after.Index.Models.Count - before.Index.Models.Count;
        if (added != 0)
        {
            Console.WriteLine($"{(added > 0 ? "+" : string.Empty)}{added} model(s) since the last copy.");
        }

        return 0;
    }
}

/// <summary>Finds models by short name, without going near the network.</summary>
/// <remarks>
/// Answered from the cached index or the built-in snapshot. LM Studio
/// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1315">#1315</see> is a
/// discovery pane that passes every keystroke to a live registry query and shows "0 models" when
/// that query returns nothing, which is indistinguishable from there being nothing to find.
/// </remarks>
internal static class SearchCommand
{
    public static async Task<int> ExecuteAsync(string query, CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var glyphs = reporter.Glyphs;
        var state = await context.Index.GetAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        var matches = state.Index.Search(query);

        reporter.Blank();
        if (matches.Count == 0)
        {
            reporter.Section($"Nothing matches '{query}'", Markup.Escape(state.ToString()));
            reporter.Blank();
            reporter.Note("Any repository can still be named directly: rin run hf:owner/repository:Q4_K_M");
            reporter.Blank();
            return 0;
        }

        reporter.Section($"{matches.Count} match(es) for '{query}'", Markup.Escape(state.ToString()));

        // The qualified reference, not the short name. A short name is not executable, so printing
        // one alone would answer "which model" while withholding the only form that runs.
        foreach (var model in matches)
        {
            var smallest = model.Quantizations.Min(q => q.SizeBytes);
            var tags = string.Join(", ", model.Quantizations.Select(q => q.Tag).Take(6));

            reporter.Blank();
            reporter.Section(model.Alias, $"from {ConsoleReporter.Format(smallest)}");
            reporter.Rich($"[blue]rin run {Markup.Escape($"{model.Source}:{model.Repository}")}[/]");
            reporter.Rich($"[grey]{Markup.Escape(tags)}[/]");
        }

        reporter.Blank();
        return 0;
    }
}
