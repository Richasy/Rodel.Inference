// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>Lists what the store holds.</summary>
/// <remarks>
/// The listing is a table whose columns are measured from the rows, not from a constant. The width
/// it used to assume was 44 characters of model name, and a real reference —
/// <c>hf:unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF:Q4_K_M</c> is 51 — pushed every later column out
/// of alignment on the one row that had the most to say.
/// </remarks>
internal static class ListCommand
{
    public static async Task<int> ExecuteAsync(CancellationToken cancellationToken)
    {
        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        var references = context.Store.List();
        if (references.Count == 0)
        {
            reporter.Blank();
            reporter.Rich("[grey]No models stored yet.[/]");
            reporter.Blank();
            reporter.Rich("Pull one with  [blue]rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0[/]");
            reporter.Blank();
            return 0;
        }

        var rows = new List<ConsoleRow>
        {
            ConsoleRow.Of(
                ConsoleCell.Left("[grey]MODEL[/]"),
                ConsoleCell.Right("[grey]SIZE[/]"),
                ConsoleCell.Left("[grey]BACKEND[/]"),
                ConsoleCell.Left("[grey]REVISION[/]"),
                ConsoleCell.Left("[grey]LICENCE[/]")),
        };

        var total = 0L;
        foreach (var reference in references.OrderBy(r => r.ToString(), StringComparer.Ordinal))
        {
            var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
            if (manifest is null)
            {
                continue;
            }

            total += manifest.TotalSizeBytes;
            var revision = manifest.Revision.Length > 8 ? manifest.Revision[..8] : manifest.Revision;

            // An undeclared licence is dimmed rather than spelled out in the same weight as a real
            // one: it is the absence of a fact, and it should not read as the name of a licence.
            var licence = manifest.License is { Length: > 0 } declared
                ? Markup.Escape(declared)
                : "[grey]not declared[/]";

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(reference.ToString())),
                ConsoleCell.Right(ConsoleReporter.Format(manifest.TotalSizeBytes)),
                ConsoleCell.Left($"[grey]{manifest.Format switch
                {
                    ModelArtifactFormat.OnnxGenAiDirectory => "onnx",
                    ModelArtifactFormat.AudioCppDirectory => "audio.cpp",
                    _ => "gguf",
                }}[/]"),
                ConsoleCell.Left($"[grey]{Markup.Escape(revision)}[/]"),
                ConsoleCell.Left(licence)));
        }

        reporter.Blank();
        reporter.Columns(rows);
        reporter.Blank();
        reporter.Rich($"[grey]{rows.Count - 1} model(s) · {ConsoleReporter.Format(total)} on disk[/]");
        reporter.Blank();

        return 0;
    }
}

/// <summary>Removes a model, and any content no other name still needs.</summary>
internal static class RemoveCommand
{
    public static async Task<int> ExecuteAsync(string modelReference, CancellationToken cancellationToken)
    {
        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            Console.WriteLine($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        using var context = await CommandContext.CreateAsync(cancellationToken: cancellationToken).ConfigureAwait(false);

        var removed = await context.Store.RemoveAsync(reference, cancellationToken).ConfigureAwait(false);
        if (removed.Count == 0)
        {
            // Zero removed blobs is ambiguous on its own: either the name was unknown, or its
            // content is still reachable from another name.
            var stillKnown = context.Store.List().Any(r => r.ToString() == reference.ToString());
            Console.WriteLine(stillKnown
                ? $"Removed '{reference}'. Its content is shared and was kept."
                : $"'{reference}' is not stored.");

            return 0;
        }

        Console.WriteLine($"Removed '{reference}' and {removed.Count} blob(s).");
        return 0;
    }
}
