// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.CommandLine;

namespace Rodel.Inference.Server;

/// <summary>Entry point for the combined daemon and CLI executable.</summary>
internal static class Program
{
    /// <summary>The product name shown in help output; the command itself is <c>rin</c>.</summary>
    private const string ProductName = "Rodel.Inference";

    private static async Task<int> Main(string[] args)
    {
        // Handled before anything else is built, and deliberately not a subcommand. These are the
        // processes that load native inference libraries, which ADR 0001 D2 forbids anywhere that
        // has to stay up; making either an ordinary command would put it one typo away from being
        // run inside a session that matters, and both take positional arguments no person is meant
        // to type.
        if (args.Length > 0 && args[0] == ProbeCommand.WorkerArgument)
        {
            return ProbeCommand.RunWorker(args);
        }

        if (args.Length > 0 && args[0] == Rodel.Inference.Runtime.Onnx.OnnxGenAiWorkerHost.WorkerArgument)
        {
            return Rodel.Inference.Runtime.Onnx.OnnxGenAiWorkerHost.Run(args);
        }

        using var cancellation = new CancellationTokenSource();

        // Ctrl+C must stop generation and reap the worker, not abandon a process holding VRAM.
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cancellation.Cancel();
        };

        // A hidden, opt-in manual validation entry for the ONNX Runtime GenAI backend. Routed here
        // rather than as a command so it never appears in help; PR B adds the product surfaces.
        if (args.Length > 0 && args[0] == OnnxGenAiManualRun.Argument)
        {
            return await OnnxGenAiManualRun.ExecuteAsync(args, cancellation.Token).ConfigureAwait(false);
        }

        var root = BuildRootCommand(cancellation.Token);

        try
        {
            return await root.Parse(args).InvokeAsync().ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return 130;
        }
    }

    /// <summary>
    /// Builds the whole command surface.
    /// </summary>
    /// <remarks>
    /// Separate from <see cref="Main"/> so a test can read the surface back without running
    /// anything. Command names, option names, aliases and defaults are what a user types and what
    /// a script depends on, and nothing else in this repository would notice one of them changing.
    /// </remarks>
    /// <param name="cancellationToken">Cancels whatever the invoked command does.</param>
    /// <returns>The root command, with every subcommand registered.</returns>
    internal static RootCommand BuildRootCommand(CancellationToken cancellationToken)
    {
        var root = new RootCommand($"{ProductName} — local model inference service and CLI.");

        root.Subcommands.Add(CommandLineBuilder.BuildRunCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildSpeakCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildPullCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildFitCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildShowCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildListCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildSearchCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildIndexCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildRemoveCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildDoctorCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildBackendCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildProbeCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildConfigCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildProfileCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildServeCommand(cancellationToken));
        root.Subcommands.Add(CommandLineBuilder.BuildPsCommand(cancellationToken));

        if (OperatingSystem.IsWindows())
        {
            root.Subcommands.Add(CommandLineBuilder.BuildServiceCommand(cancellationToken));
        }

        return root;
    }
}
