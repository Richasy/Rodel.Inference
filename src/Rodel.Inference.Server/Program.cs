using System.CommandLine;

namespace Rodel.Inference.Server;

/// <summary>Entry point for the combined daemon and CLI executable.</summary>
internal static class Program
{
    /// <summary>The product name shown in help output; the command itself is <c>rin</c>.</summary>
    private const string ProductName = "Rodel.Inference";

    private static async Task<int> Main(string[] args)
    {
        using var cancellation = new CancellationTokenSource();

        // Ctrl+C must stop generation and reap the worker, not abandon a process holding VRAM.
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cancellation.Cancel();
        };

        var root = new RootCommand($"{ProductName} — local model inference service and CLI.");

        root.Subcommands.Add(BuildRunCommand(cancellation.Token));
        root.Subcommands.Add(BuildListCommand(cancellation.Token));
        root.Subcommands.Add(BuildRemoveCommand(cancellation.Token));
        root.Subcommands.Add(BuildDoctorCommand(cancellation.Token));
        root.Subcommands.Add(BuildServeCommand());

        try
        {
            return await root.Parse(args).InvokeAsync().ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return 130;
        }
    }

    private static Command BuildRunCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model")
        {
            Description = "Model reference, for example hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0.",
        };

        var context = new Option<int?>("--ctx")
        {
            Description = "Context length in tokens. Omit to let the backend decide.",
        };

        var gpuLayers = new Option<int?>("--gpu-layers")
        {
            Description = "Layers to offload. Omit to auto-detect; 0 forces CPU.",
        };

        var prompt = new Option<string?>("--prompt", "-p")
        {
            Description = "Run one prompt and exit instead of starting a session.",
        };

        var command = new Command("run", "Prepare a model and talk to it.")
        {
            model,
            context,
            gpuLayers,
            prompt,
        };

        command.SetAction((result, _) => RunCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetValue(context),
            result.GetValue(gpuLayers),
            result.GetValue(prompt),
            cancellationToken));

        return command;
    }

    private static Command BuildListCommand(CancellationToken cancellationToken)
    {
        var command = new Command("list", "List stored models.");
        command.Aliases.Add("ls");
        command.SetAction((_, _) => ListCommand.ExecuteAsync(cancellationToken));
        return command;
    }

    private static Command BuildRemoveCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model") { Description = "Model reference to remove." };
        var command = new Command("rm", "Remove a stored model.") { model };

        command.SetAction((result, _) =>
            RemoveCommand.ExecuteAsync(result.GetValue(model)!, cancellationToken));

        return command;
    }

    private static Command BuildDoctorCommand(CancellationToken cancellationToken)
    {
        var command = new Command("doctor", "Report machine, store, registry and backend status.");
        command.SetAction((_, _) => DoctorCommand.ExecuteAsync(cancellationToken));
        return command;
    }

    private static Command BuildServeCommand()
    {
        var command = new Command("serve", "Run the inference control plane in the foreground.");
        command.SetAction(_ =>
        {
            Console.WriteLine("serve: the control plane lands with the scheduler (M2).");
            return 0;
        });

        return command;
    }
}
