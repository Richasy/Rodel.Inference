// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Runtime.LlamaCpp;
using Spectre.Console;
using System.Globalization;

namespace Rodel.Inference.Server;

/// <summary>
/// Reports what a stored model is.
/// </summary>
/// <remarks>
/// <para>
/// Distinct from <c>rin fit</c>, which answers "does this fit on this machine" and mentions the
/// architecture on the way past. This answers "what is this", and every section of it exists
/// because a recorded failure needed it and nothing on screen could have diagnosed it.
/// </para>
/// <para>
/// Nothing here needs a running worker. <c>llama-server</c> does publish the active template and
/// the trained context over HTTP, but not the named templates, the token ids or any identity field
/// — and a model that has never been loaded has no server to ask.
/// </para>
/// </remarks>
internal static class ShowCommand
{
    /// <summary>Reports a model's own account of itself.</summary>
    /// <param name="modelReference">The model to describe.</param>
    /// <param name="templateName">Print this template's source instead of the summary.</param>
    /// <param name="modelsDirectory">Store override.</param>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The process exit code.</returns>
    public static async Task<int> ExecuteAsync(
        string modelReference,
        string? templateName,
        string? modelsDirectory,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ModelReference.TryParse(modelReference, out var reference))
        {
            reporter.Failure($"'{modelReference}' is not a valid model reference.");
            return 2;
        }

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // Refused rather than reported absent, for the reason `rin fit` gives: it is absent, but
        // saying so would advise a pull that refuses in turn.
        if (!reference.IsQualified)
        {
            var state = await context.Index
                .GetAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);

            reporter.Refusal(ShortNameRefusal.Compose(reference, state, "pull"));
            return 1;
        }

        var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null || !manifest.Layers.All(layer => context.Store.Blobs.Contains(layer.Digest)))
        {
            reporter.Failure($"'{reference}' is not in the store.");
            reporter.Detail($"fetch it first with: rin pull {reference}");
            return 1;
        }

        if (manifest.IsOnnxDirectory)
        {
            if (templateName is not null)
            {
                reporter.Failure(
                    "ONNX Runtime GenAI templates are carried in tokenizer_config.json and are not "
                    + "exposed by rin show --template; that option reads GGUF templates only.");
                return 1;
            }

            return await ShowOnnxAsync(context, reporter, reference, manifest, cancellationToken)
                .ConfigureAwait(false);
        }

        if (manifest.IsAudioCppDirectory)
        {
            if (templateName is not null)
            {
                reporter.Failure("audio.cpp speech models do not expose chat templates.");
                return 1;
            }

            return await ShowAudioCppAsync(context, reporter, reference, manifest, cancellationToken)
                .ConfigureAwait(false);
        }

        var artifacts = new ModelArtifacts(
            context.Store.Blobs.GetPath(manifest.GetModelLayer().Digest),
            manifest.ProjectorLayer is { } projector
                ? context.Store.Blobs.GetPath(projector.Digest)
                : null);

        GgufDescription description;
        try
        {
            description = GgufModelInspector.ReadDescription(artifacts);
        }
        catch (GgufFormatException failure)
        {
            reporter.Failure($"'{reference}' could not be read.");
            reporter.Detail(failure.Message);
            return 1;
        }

        return templateName is not null
            ? WriteTemplate(reporter, description, templateName)
            : Write(reporter, reference, manifest, description);
    }

    /// <summary>
    /// Reports an ONNX Runtime GenAI model's facts, read from <c>genai_config.json</c> without the
    /// GGUF parser.
    /// </summary>
    private static async Task<int> ShowOnnxAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        ModelManifest manifest,
        CancellationToken cancellationToken)
    {
        var artifacts = ModelAcquisition.Artifacts(context, manifest);
        var runtime = context.CreateOnnxRuntime();

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or InvalidDataException or FileNotFoundException or DirectoryNotFoundException)
        {
            reporter.Failure($"'{reference}' could not be read.");
            reporter.Detail(failure.Message);
            return 1;
        }

        var glyphs = reporter.Glyphs;
        var variant = manifest.OnnxRoot is { Length: > 0 } root ? root.Split('/', '\\')[^1] : "(repository root)";

        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)info.FileSizeBytes));
        reporter.Rich($"[grey]onnx runtime genai {glyphs.Separator} variant {Markup.Escape(variant)} "
            + $"{glyphs.Separator} {Markup.Escape(info.Architecture)}[/]");

        reporter.Blank();
        reporter.Section("Model", null);
        reporter.Detail($"blocks {info.BlockCount} {glyphs.Separator} hidden {info.EmbeddingLength} "
            + $"{glyphs.Separator} kv heads {info.HeadCountKv} {glyphs.Separator} head size {info.KeyLength}");
        reporter.Detail($"trained context {info.TrainedContextLength.ToString(CultureInfo.InvariantCulture)}");
        reporter.Detail($"capabilities: {FitCommand.Describe(info.Capabilities, glyphs)}");

        reporter.Blank();
        reporter.Section("Provenance", null);
        reporter.Detail($"{manifest.Repository} @ {Short(manifest.Revision)}");
        reporter.Detail($"{manifest.Layers.Count} files {glyphs.Separator} "
            + $"{manifest.License ?? "licence not declared"} {glyphs.Separator} "
            + $"base {manifest.BaseModel ?? "none declared"}");
        reporter.Blank();
        return 0;
    }

    private static async Task<int> ShowAudioCppAsync(
        CommandContext context,
        ConsoleReporter reporter,
        ModelReference reference,
        ModelManifest manifest,
        CancellationToken cancellationToken)
    {
        var artifacts = ModelAcquisition.Artifacts(context, manifest);
        var runtime = context.CreateAudioCppRuntime();

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException
            or InvalidDataException
            or FileNotFoundException
            or DirectoryNotFoundException)
        {
            reporter.Failure($"'{reference}' could not be read.");
            reporter.Detail(failure.Message);
            return 1;
        }

        var glyphs = reporter.Glyphs;
        reporter.Blank();
        reporter.Section(reference.ToString(), ConsoleReporter.Format((long)info.FileSizeBytes));
        reporter.Rich($"[grey]audio.cpp {glyphs.Separator} {Markup.Escape(info.Architecture)}[/]");
        reporter.Rich($"[grey]{Markup.Escape(FitCommand.Describe(info.Capabilities, glyphs))}[/]");

        reporter.Blank();
        reporter.Section("Provenance", null);
        reporter.Detail($"{manifest.Repository} @ {Short(manifest.Revision)}");
        reporter.Detail($"{manifest.Layers.Count} files {glyphs.Separator} "
            + $"{manifest.License ?? "licence not declared"} {glyphs.Separator} "
            + $"family {manifest.RuntimeFamily ?? "unknown"}"
            + (manifest.Quantization is { Length: > 0 } precision
                ? $" {glyphs.Separator} {precision}"
                : string.Empty));
        if (manifest.LicenseAcceptance is { } acceptance)
        {
            reporter.Detail(
                $"{acceptance.License} accepted {acceptance.AcceptedAt:O} {glyphs.Separator} "
                + acceptance.Terms);
        }

        if (manifest.Conversion is { } conversion)
        {
            reporter.Detail(
                $"source {conversion.SourceRepository} @ {Short(conversion.SourceRevision)}");
            reporter.Detail(
                $"converter {conversion.ConverterRepository} @ {Short(conversion.ConverterRevision)}");
        }

        reporter.Blank();
        return 0;
    }

    private static string Short(string revision) => revision.Length > 8 ? revision[..8] : revision;

    /// <summary>
    /// Prints one template's source, unabridged.
    /// </summary>
    /// <param name="reporter">Where to write.</param>
    /// <param name="description">The model's account of itself.</param>
    /// <param name="name">The template asked for, or empty for the one that is applied.</param>
    /// <returns>The process exit code.</returns>
    /// <remarks>
    /// Written to standard output with no framing, so it can be redirected into a file and diffed
    /// against another model's. A template is the thing people compare when a prompt comes out
    /// wrong, and a rendering of one is not comparable.
    /// </remarks>
    private static int WriteTemplate(
        ConsoleReporter reporter,
        GgufDescription description,
        string name)
    {
        var wanted = name.Length > 0 ? name : GgufDescription.DefaultTemplateName;
        var template = description.Templates.FirstOrDefault(
            candidate => string.Equals(candidate.Name, wanted, StringComparison.Ordinal));

        if (template is null)
        {
            reporter.Failure($"this model carries no '{wanted}' template.");

            if (description.Templates.Count > 0)
            {
                reporter.Detail("it carries: "
                    + string.Join(", ", description.Templates.Select(candidate => candidate.Name)));
            }

            return 1;
        }

        Console.WriteLine(template.Body);
        return 0;
    }

    /// <summary>Prints the summary.</summary>
    /// <param name="reporter">Where to write.</param>
    /// <param name="reference">The model as the user named it.</param>
    /// <param name="manifest">Where the bytes came from.</param>
    /// <param name="description">The model's account of itself.</param>
    /// <returns>The process exit code.</returns>
    private static int Write(
        ConsoleReporter reporter,
        ModelReference reference,
        ModelManifest manifest,
        GgufDescription description)
    {
        var glyphs = reporter.Glyphs;

        reporter.Blank();
        reporter.Section(
            Markup.Escape(description.Name ?? reference.ToString()),
            Markup.Escape(Summarise(description, glyphs)));

        WriteIdentity(reporter, manifest, description);
        WriteContext(reporter, description);
        WriteTemplates(reporter, description);
        WriteTokenizer(reporter, description);

        reporter.Blank();
        reporter.Rich($"what it costs to load  [blue]rin fit {Markup.Escape(reference.ToString())}[/]");
        reporter.Blank();
        return 0;
    }

    private static string Summarise(GgufDescription description, ConsoleGlyphs glyphs)
    {
        var parts = new List<string> { description.Architecture };

        if (description.SizeLabel is { Length: > 0 } size)
        {
            parts.Add(size);
        }
        else if (description.ParameterCount is { } count and > 0)
        {
            parts.Add(FormatParameters(count));
        }

        if (description.Quantization is { Length: > 0 } quantization)
        {
            parts.Add(quantization);
        }

        return string.Join($" {glyphs.Separator} ", parts);
    }

    /// <summary>
    /// Prints where the bytes came from and what the file claims to be.
    /// </summary>
    /// <remarks>
    /// The provenance half is what a model file cannot tell you and this store can: the registry,
    /// the immutable revision, the digest and the declared base model. It is the same material
    /// <c>rin run</c> prints before loading, and the reason it is worth repeating here is that this
    /// is the command somebody runs when they are asking what they actually have.
    /// </remarks>
    private static void WriteIdentity(
        ConsoleReporter reporter,
        ModelManifest manifest,
        GgufDescription description)
    {
        reporter.Blank();
        reporter.Section("Identity", null);

        var rows = new List<ConsoleRow>();
        Add(rows, "source", $"{manifest.Source} {reporter.Glyphs.Separator} {manifest.Repository}");
        Add(rows, "revision", manifest.Revision);

        // Shortened through the middle. A digest is 71 characters and unbreakable, so printed whole
        // it wraps to a line of its own with the indent left dangling above it — and both ends are
        // what anybody actually compares.
        Add(rows, "digest", ConsoleLayout.Ellipsis(manifest.ModelDigest, 32));
        Add(rows, "base model", manifest.BaseModel);
        Add(rows, "licence", manifest.License);
        Add(rows, "fine-tune", description.Finetune);
        Add(rows, "capabilities", FitCommand.Describe(description.Capabilities, reporter.Glyphs));

        reporter.Columns(rows);
    }

    /// <summary>
    /// Prints the context length, and how it was reached.
    /// </summary>
    /// <remarks>
    /// The most-reacted context complaint upstream is ollama
    /// <see href="https://github.com/ollama/ollama/issues/1005">#1005</see> (87 reactions), where a
    /// model trained at 128K silently ran at 2048. Knowing what it was trained for is the half of
    /// that question a stored file can answer; what it was loaded at is <c>rin ps</c>.
    /// </remarks>
    private static void WriteContext(ConsoleReporter reporter, GgufDescription description)
    {
        reporter.Blank();
        reporter.Section("Context", $"{description.TrainedContextLength:N0} tokens as trained");

        if (description.Rope is not { } rope)
        {
            return;
        }

        var extended = rope.OriginalContextLength is { } original and > 0
            ? $"extended from {original:N0} by {rope.Type}"
            : $"extended by {rope.Type}";

        reporter.Rich($"[grey]{Markup.Escape(extended)}"
            + (rope.Factor is { } factor ? Markup.Escape($", factor {factor:0.##}") : string.Empty)
            + "[/]");
    }

    /// <summary>
    /// Prints which templates the file carries and which of them are ever applied.
    /// </summary>
    /// <remarks>
    /// The section this command was written for. A model may publish its tool-call syntax in
    /// <c>tokenizer.chat_template.tool_use</c>, which upstream selects only when a request carries
    /// tools; a control plane that reads the plain template alone concludes the model has no tools
    /// and the caller gets prose. That is ollama
    /// <see href="https://github.com/ollama/ollama/issues/11621">#11621</see>, 79 reactions, and
    /// nothing in any tool's output would have shown it.
    /// </remarks>
    private static void WriteTemplates(ConsoleReporter reporter, GgufDescription description)
    {
        reporter.Blank();

        if (description.Templates.Count == 0)
        {
            reporter.Section("Templates", "none");
            reporter.Rich("[grey]a model with no chat template is a completion model: it is served "
                + "raw prompts, and a chat request has nothing to format it with[/]");
            return;
        }

        reporter.Section("Templates", $"{description.Templates.Count} carried");

        var rows = new List<ConsoleRow>();
        foreach (var template in description.Templates)
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(template.Name)),
                ConsoleCell.Right($"{template.Body.Length:N0} chars"),
                ConsoleCell.Left(template.IsUsed
                    ? template.Name == GgufDescription.ToolUseTemplateName
                        ? "[grey]applied when a request carries tools[/]"
                        : "[grey]applied[/]"
                    : "[yellow]carried, never applied[/]")));
        }

        reporter.Columns(rows);
        reporter.Blank();
        reporter.Rich("read one  [blue]rin show <model> --template[/] [grey][[name]][/]");
    }

    /// <summary>
    /// Prints the tokens that frame a turn.
    /// </summary>
    /// <remarks>
    /// The first diagnostic step for generation that never stops: a model whose declared
    /// end-of-sequence token is not the one its template emits runs until the token budget does
    /// (ollama <see href="https://github.com/ollama/ollama/issues/16892">#16892</see>), and nothing
    /// else distinguishes that from a model being verbose.
    /// </remarks>
    private static void WriteTokenizer(ConsoleReporter reporter, GgufDescription description)
    {
        var tokenizer = description.Tokenizer;

        reporter.Blank();
        reporter.Section(
            "Tokenizer",
            tokenizer.VocabularySize is { } vocabulary and > 0 ? $"{vocabulary:N0} tokens" : null);

        var rows = new List<ConsoleRow>();
        Add(rows, "family", tokenizer.Model);
        Add(rows, "bos", Token(tokenizer.BosTokenId));
        Add(rows, "eos", Token(tokenizer.EosTokenId));
        Add(rows, "eot", Token(tokenizer.EotTokenId));
        Add(rows, "adds bos", tokenizer.AddBos is { } addBos ? addBos ? "yes" : "no" : null);

        reporter.Columns(rows);
    }

    /// <summary>
    /// Renders a token id.
    /// </summary>
    /// <param name="id">The id, or null when the model declares none.</param>
    /// <returns>The digits, or null.</returns>
    /// <remarks>
    /// No thousands separator. A token id is a name, not a quantity, and <c>151,645</c> is not a
    /// string anybody can paste back into a tokenizer.
    /// </remarks>
    private static string? Token(long? id) => id?.ToString(CultureInfo.InvariantCulture);

    private static void Add(List<ConsoleRow> rows, string label, string? value)
    {
        if (value is { Length: > 0 })
        {
            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left($"[grey]{label}[/]"),
                ConsoleCell.Left(Markup.Escape(value))));
        }
    }

    private static string FormatParameters(long count) => count switch
    {
        >= 1_000_000_000 => $"{count / 1_000_000_000d:0.#}B",
        >= 1_000_000 => $"{count / 1_000_000d:0.#}M",
        _ => count.ToString("N0", null),
    };
}
