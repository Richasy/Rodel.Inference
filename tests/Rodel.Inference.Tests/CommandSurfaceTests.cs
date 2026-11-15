// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;
using System.CommandLine;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the command-line surface: every command, option, alias and default value.
/// </summary>
/// <remarks>
/// <para>
/// Nothing else in this repository notices a renamed option, a dropped alias or a changed default.
/// Those are exactly what a user types and what a script depends on, so they are a contract, and a
/// refactor of the command tree is precisely the change that breaks one silently.
/// </para>
/// <para>
/// The expected surface is written out in full rather than computed, so a diff of this file is a
/// readable statement of what the release's command line is. Descriptions are not pinned: the help
/// prose can be improved without breaking anybody.
/// </para>
/// </remarks>
[TestClass]
public sealed class CommandSurfaceTests
{
    private const string Expected = """
        rin
          backend
            ls
              --available
            rm <build>
            use <build>
              --variant <variant>
              --path <path>
              --latest
          config
            set
              --models-dir <models-dir>
              --runtimes-dir <runtimes-dir>
              --home <home>
              --hf-endpoint <hf-endpoint>
              --index <index>
          doctor
          fit <model>
            --ctx <ctx>
            --parallel <parallel>
            --models-dir <models-dir>
          index
            build
              --out <out> = model-index.json
              --top <top> = 500
            refresh
          list, ls
          probe
            --json
            --install
          profile
            ls
            new <name>
              --model <model> (required)
            show <name>
          ps
            --host <host>
            --port <port> = 11922
            --api-key <api-key>
          pull <model>
            --draft-file <draft-file>
            --models-dir <models-dir>
            --accept-license
          rm <model>
          run <model>
            --ctx <ctx>
            --gpu-layers <gpu-layers>
            --prompt, -p <prompt>
            --local
            --thinking <thinking> = Auto
            --models-dir <models-dir>
          search <query>
          serve
            --host <host>
            --port <port> = 11922
            --api-key <api-key>
            --models-dir <models-dir>
            --runtimes-dir <runtimes-dir>
          service
            install
              --host <host>
              --port <port> = 11922
              --api-key <api-key>
            uninstall
          show <model>
            --template <template>
            --models-dir <models-dir>
          speak <model> <text>
            --voice, --speaker <voice>
            --language <language>
            --instructions, --instruct <instructions>
            --reference-audio, --voice-ref <reference-audio>
            --reference-text <reference-text>
            --output, -o <output> = speech.wav
            --local
            --play
            --accept-license
            --seed <seed>
            --temperature <temperature>
            --top-p <top-p>
            --top-k <top-k>
            --max-tokens <max-tokens>
            --repetition-penalty <repetition-penalty>
        """;

    [TestMethod]
    public void TheCommandSurfaceIsWhatWasReleased()
    {
        var actual = Describe(Program.BuildRootCommand(CancellationToken.None));

        Assert.AreEqual(
            Expected.ReplaceLineEndings("\n").TrimEnd(),
            actual.ReplaceLineEndings("\n").TrimEnd(),
            "The command-line surface changed. Every line here is something a user types or a "
            + "script depends on, so update it deliberately and say so in the pull request.\n\n"
            + actual);
    }

    [TestMethod]
    public void EveryCommandHasADescription()
    {
        // An undescribed command is invisible in `--help`, which is the only discovery mechanism
        // a command-line tool has.
        var missing = new List<string>();
        Walk(Program.BuildRootCommand(CancellationToken.None), string.Empty, missing);

        CollectionAssert.AreEqual(Array.Empty<string>(), missing, string.Join(", ", missing));

        static void Walk(Command command, string path, List<string> missing)
        {
            var here = string.IsNullOrEmpty(path) ? command.Name : path + " " + command.Name;
            if (string.IsNullOrWhiteSpace(command.Description))
            {
                missing.Add(here);
            }

            foreach (var child in command.Subcommands)
            {
                Walk(child, here, missing);
            }
        }
    }

    private static string Describe(Command root)
    {
        var text = new StringBuilder();
        Write(root, 0, text);
        return text.ToString();

        static void Write(Command command, int depth, StringBuilder text)
        {
            var indent = new string(' ', depth * 2);

            // A RootCommand takes its name from the executable, which is the test host here.
            var self = depth == 0 ? "rin" : command.Name;
            var names = string.Join(", ", new[] { self }.Concat(command.Aliases.Order(StringComparer.Ordinal)));
            var arguments = string.Concat(command.Arguments.Select(a => " <" + a.Name + ">"));

            text.Append(indent).Append(names).Append(arguments).Append('\n');

            foreach (var option in command.Options)
            {
                // The help option is added by the parser to every command; pinning it would say
                // nothing about this repository.
                if (option.Name is "--help" or "--version")
                {
                    continue;
                }

                text.Append(indent).Append("  ").Append(option.Name);

                foreach (var alias in option.Aliases.Order(StringComparer.Ordinal))
                {
                    text.Append(", ").Append(alias);
                }

                // A bool option is a flag and takes no value; rendering a placeholder for it would
                // claim a shape the parser does not accept.
                if (option.ValueType != typeof(bool))
                {
                    text.Append(" <").Append(option.Name.TrimStart('-')).Append('>');
                }

                // Whether an option may be omitted is part of the surface: making one required
                // breaks every script that left it out, and making one optional changes what a
                // missing value means. The pin could not see either until it said so.
                if (option.Required)
                {
                    text.Append(" (required)");
                }

                if (Default(option) is { } value)
                {
                    text.Append(" = ").Append(value);
                }

                text.Append('\n');
            }

            foreach (var child in command.Subcommands.OrderBy(c => c.Name, StringComparer.Ordinal))
            {
                Write(child, depth + 1, text);
            }
        }
    }

    /// <summary>Renders an option's default, or null when it has none.</summary>
    /// <remarks>
    /// A default is part of the contract: <c>--port</c> deciding on 11922 is what makes a client
    /// and a daemon find each other without either being told.
    /// </remarks>
    /// <param name="option">The option to inspect.</param>
    /// <returns>The rendered default, or <see langword="null"/>.</returns>
    private static string? Default(Option option)
    {
        if (!option.HasDefaultValue)
        {
            return null;
        }

        var value = option.GetDefaultValue();

        return value switch
        {
            null => null,
            bool => null,
            TimeSpan span => span.TotalSeconds.ToString(CultureInfo.InvariantCulture),
            IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
            _ => value.ToString(),
        };
    }
}
