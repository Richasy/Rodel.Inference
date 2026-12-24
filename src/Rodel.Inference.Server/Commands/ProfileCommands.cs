// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>
/// Lists, shows and scaffolds profiles.
/// </summary>
/// <remarks>
/// <c>show</c> is the load-bearing one. The document format separates messages with an ordinary
/// Markdown heading, so a prompt that contains the text <c>## user</c> outside a code fence is
/// split by it — rare, escapable, and only harmless because printing the parsed structure makes it
/// visible at once. A format whose parse result could not be inspected would not have been worth
/// the risk.
/// </remarks>
internal static class ProfileCommands
{
    public static async Task<int> ListAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        var (profiles, broken) = await context.Profiles.ListAsync(cancellationToken).ConfigureAwait(false);

        if (profiles.Count == 0 && broken.Count == 0)
        {
            reporter.Blank();
            reporter.Rich("[grey]No profiles yet.[/]");
            reporter.Blank();
            reporter.Rich("Create one with  [blue]rin profile new coder --model <reference>[/]");
            reporter.Blank();
            return 0;
        }

        if (profiles.Count > 0)
        {
            var rows = new List<ConsoleRow>
            {
                ConsoleRow.Of(
                    ConsoleCell.Left("[grey]PROFILE[/]"),
                    ConsoleCell.Left("[grey]MODEL[/]"),
                    ConsoleCell.Left("[grey]DESCRIPTION[/]")),
            };

            foreach (var profile in profiles)
            {
                rows.Add(ConsoleRow.Of(
                    ConsoleCell.Left(Markup.Escape(profile.Name)),
                    ConsoleCell.Left($"[grey]{Markup.Escape(profile.Model)}[/]"),
                    ConsoleCell.Left(profile.Description is { Length: > 0 } note
                        ? Markup.Escape(note)
                        : "[grey]—[/]")));
            }

            reporter.Blank();
            reporter.Columns(rows);
        }

        // Reported rather than skipped. A document the tool silently ignores is one the author can
        // see in their editor and cannot find any trace of here.
        foreach (var failure in broken)
        {
            reporter.Blank();
            reporter.Failure($"{failure.Name} could not be read");
            reporter.Detail(failure.Describe());
        }

        reporter.Blank();
        reporter.Rich($"[grey]{profiles.Count} profile(s) in {Markup.Escape(context.Profiles.Root)}[/]");
        reporter.Blank();
        return broken.Count > 0 ? 1 : 0;
    }

    public static async Task<int> ShowAsync(string name, CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ProfileStore.IsValidName(name))
        {
            reporter.Failure($"'{name}' is not a valid profile name.");
            reporter.Detail("Letters, digits, dot, dash and underscore only.");
            return 2;
        }

        ProfileParseError? parse = null;
        var profile = await context.Profiles
            .ReadAsync(name, error => parse = error, cancellationToken)
            .ConfigureAwait(false);

        if (parse is { } problem)
        {
            reporter.Failure("the profile could not be read");
            reporter.Detail(problem.Describe(context.Profiles.GetPath(name)));
            return 1;
        }

        if (profile is null)
        {
            reporter.Failure($"there is no profile called '{name}'.");
            reporter.Detail($"Looked in {context.Profiles.Root}");
            return 1;
        }

        var glyphs = reporter.Glyphs;

        reporter.Blank();
        reporter.Section(profile.Name, profile.Description is { Length: > 0 } note ? note : null);
        reporter.Columns(
        [
            Row("model", profile.Model),
            Row("file", ConsoleLayout.Ellipsis(context.Profiles.GetPath(name), reporter.Width - 18)),
        ]);

        var load = new List<ConsoleRow>();
        Add(load, "context", profile.Load.ContextLength?.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Add(load, "gpu layers", profile.Load.GpuLayers?.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Add(load, "kv cache", profile.Load.KvCacheType is KvCacheType.F16 ? null : profile.Load.KvCacheType.ToString());
        Add(load, "speculation", profile.Load.Speculation is { } spec ? $"{spec.Mode}, up to {spec.MaxDraftTokens} tokens" : null);
        Add(load, "draft model", profile.Load.Speculation?.DraftModel?.Name);
        Add(load, "MoE cache", profile.Load.MoeExpertCache is { } moe ? DescribeMoe(moe) : null);
        Add(load, "projector", profile.Load.ProjectorMode is ProjectorMode.Default ? null : profile.Load.ProjectorMode.ToString());
        Add(load, "parallel", profile.Load.ParallelSequences is 1 ? null : profile.Load.ParallelSequences.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Add(load, "keep alive", DescribeKeepAlive(profile.Load.KeepAlive));

        if (load.Count > 0)
        {
            reporter.Blank();
            reporter.Section("Load", "applied when the worker starts");
            reporter.Columns(load);
        }

        if (profile.Sampling is { } sampling)
        {
            var rows = new List<ConsoleRow>();
            Add(rows, "temperature", sampling.Temperature?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "top p", sampling.TopP?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "top k", sampling.TopK?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "max tokens", sampling.MaxTokens?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "repeat penalty", sampling.RepeatPenalty?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "seed", sampling.Seed?.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Add(rows, "stop", sampling.StopSequences.Count > 0 ? string.Join(", ", sampling.StopSequences) : null);
            Add(rows, "reasoning effort", sampling.ReasoningEffort);
            Add(rows, "reasoning budget", sampling.ReasoningBudgetTokens?.ToString(System.Globalization.CultureInfo.InvariantCulture));

            if (rows.Count > 0)
            {
                reporter.Blank();
                reporter.Section("Sampling", "used where a request leaves the field unset");
                reporter.Columns(rows);
            }
        }

        reporter.Blank();
        reporter.Section("System prompt", profile.System is null ? "none" : null);
        if (profile.System is { Length: > 0 } prompt)
        {
            Verbatim(reporter, prompt);
        }

        // Printed as the conversation it becomes, because that is what the model receives and it is
        // the only way to see that a heading was, or was not, read as a separator.
        reporter.Blank();
        reporter.Section(
            "Message prefix",
            profile.Messages.Count == 0
                ? "none"
                : $"{profile.Messages.Count} message(s), inserted before every request");

        foreach (var message in profile.Messages)
        {
            reporter.Blank();
            reporter.Rich($"[blue]{glyphs.Separator} {message.Role.ToString().ToLowerInvariant()}[/]");
            Verbatim(reporter, Text(message));
        }

        reporter.Blank();
        return 0;

        static ConsoleRow Row(string label, string value) =>
            ConsoleRow.Of(ConsoleCell.Left(label), ConsoleCell.Left($"[grey]{Markup.Escape(value)}[/]"));

        static void Add(List<ConsoleRow> rows, string label, string? value)
        {
            if (value is { Length: > 0 })
            {
                rows.Add(Row(label, value));
            }
        }
    }

    public static async Task<int> NewAsync(string name, string model, CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ProfileStore.IsValidName(name))
        {
            reporter.Failure($"'{name}' is not a valid profile name.");
            reporter.Detail("Letters, digits, dot, dash and underscore, up to 64 characters.");
            return 2;
        }

        // Refused here rather than resolved at run time. A profile shadows a model of the same
        // name, so the ambiguity is real — and it is cheapest to remove at the moment the name is
        // chosen, when the author can still pick another one.
        if (await ModelLocator.LocateAsync(context.Store, name, cancellationToken).ConfigureAwait(false) is not null)
        {
            reporter.Failure($"'{name}' is already a model in the store.");
            reporter.Detail("A profile of that name would shadow it. Choose another name.");
            return 2;
        }

        var path = context.Profiles.GetPath(name);
        if (File.Exists(path))
        {
            reporter.Failure($"'{name}' already exists.");
            reporter.Detail(path);
            return 1;
        }

        Directory.CreateDirectory(context.Profiles.Root);
        await File.WriteAllTextAsync(path, Template(model), cancellationToken).ConfigureAwait(false);

        reporter.Blank();
        reporter.Success($"created {name}");
        reporter.Detail(path);
        reporter.Blank();
        reporter.Rich($"Edit it, then run  [blue]rin run {Markup.Escape(name)}[/]");
        reporter.Blank();
        return 0;
    }

    private static string Template(string model) =>
        $"""
        ---
        model: {model}
        # description: what this profile is for
        # ctx: 32768
        # temperature: 0.2
        ---

        Replace this paragraph with the system prompt.

        Everything above the first '## user' heading is the system prompt, and it is joined with
        whatever system message the caller sends rather than replacing it.

        ## user

        An example question, teaching the model the shape of an answer.

        ## assistant

        An example answer in exactly the shape you want.

        """;

    /// <summary>
    /// Prints text keeping the author's own line breaks.
    /// </summary>
    /// <remarks>
    /// Not <see cref="ConsoleReporter.Note"/>, which re-flows a sentence to the console width. A
    /// prompt is not a sentence: its bullet lists and fenced blocks carry meaning in their line
    /// breaks, and re-wrapping showed the author something other than what the model is sent —
    /// which defeats the only reason this command exists.
    /// </remarks>
    private static void Verbatim(ConsoleReporter reporter, string text)
    {
        foreach (var line in text.Split('\n'))
        {
            var trimmed = line.TrimEnd('\r');
            if (trimmed.Length == 0)
            {
                reporter.Blank();
                continue;
            }

            reporter.Rich($"[grey]{Markup.Escape(trimmed)}[/]");
        }
    }

    private static string Text(ChatMessage message) =>
        string.Join("\n\n", message.Content.OfType<ContentPart.Text>().Select(part => part.Value));

    private static string DescribeMoe(MoeExpertCacheOptions moe)
    {
        var budget = moe.AutoFit
            ? (moe.CacheMiB is { } fitMiB ? $"auto-fit ({fitMiB} MiB)" : "auto-fit")
            : $"{moe.CacheMiB} MiB";
        var layers = moe.CpuExpertLayers?.ToString(System.Globalization.CultureInfo.InvariantCulture)
            ?? (moe.AllCpuExpertLayers || !moe.AutoFit ? "all" : "auto");
        var share = moe.CpuShare?.ToString(System.Globalization.CultureInfo.InvariantCulture)
            ?? (moe.AutoFit ? "auto" : "0");
        return $"{budget}; CPU experts {layers}; CPU miss share {share}";
    }

    private static string? DescribeKeepAlive(TimeSpan keepAlive)
    {
        if (keepAlive == new ModelLoadOptions().KeepAlive)
        {
            return null;
        }

        return keepAlive < TimeSpan.Zero
            ? "forever"
            : keepAlive == TimeSpan.Zero
                ? "unload at once"
                : DescribeSpan(keepAlive);
    }

    /// <summary>Renders a duration the way the document writes it, so the two can be compared.</summary>
    private static string DescribeSpan(TimeSpan value) =>
        value.TotalHours >= 1 && value.Minutes == 0 && value.Seconds == 0
            ? $"{value.TotalHours:0.##}h"
            : value.TotalMinutes >= 1 && value.Seconds == 0
                ? $"{value.TotalMinutes:0.##}m"
                : $"{value.TotalSeconds:0.##}s";
}
