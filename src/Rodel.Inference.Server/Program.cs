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
        root.Subcommands.Add(BuildFitCommand(cancellation.Token));
        root.Subcommands.Add(BuildListCommand(cancellation.Token));
        root.Subcommands.Add(BuildRemoveCommand(cancellation.Token));
        root.Subcommands.Add(BuildDoctorCommand(cancellation.Token));
        root.Subcommands.Add(BuildConfigCommand(cancellation.Token));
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

        var modelsDirectory = new Option<string?>("--models-dir")
        {
            Description = "Where models are stored, overriding the environment and config file.",
        };

        var command = new Command("run", "Prepare a model and talk to it.")
        {
            model,
            context,
            gpuLayers,
            prompt,
            modelsDirectory,
        };

        command.SetAction((result, _) => RunCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetValue(context),
            result.GetValue(gpuLayers),
            result.GetValue(prompt),
            result.GetValue(modelsDirectory),
            cancellationToken));

        return command;
    }

    private static Command BuildFitCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model")
        {
            Description = "A stored model reference.",
        };

        var context = new Option<int?>("--ctx")
        {
            Description = "Context length to price. Omit to use the model's trained length.",
        };

        var parallel = new Option<int?>("--parallel")
        {
            Description = "Concurrent sequences to price. Each one holds its own KV cache.",
        };

        var modelsDirectory = new Option<string?>("--models-dir")
        {
            Description = "Where models are stored, overriding the environment and config file.",
        };

        var command = new Command("fit", "Predict what loading a model costs, without loading it.")
        {
            model,
            context,
            parallel,
            modelsDirectory,
        };

        command.SetAction((result, _) => FitCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetValue(context),
            result.GetValue(parallel),
            result.GetValue(modelsDirectory),
            cancellationToken));

        return command;
    }

    private static Command BuildConfigCommand(CancellationToken cancellationToken)
    {
        var command = new Command("config", "Show or change where models and runtimes are stored.");
        command.SetAction((_, _) => ConfigCommand.ShowAsync(cancellationToken));

        var models = new Option<string?>("--models-dir") { Description = "Where models are stored." };
        var runtimes = new Option<string?>("--runtimes-dir") { Description = "Where llama.cpp payloads are installed." };
        var home = new Option<string?>("--home")
        {
            Description = "Place both under one root. Expanded to two paths when saved.",
        };

        var set = new Command("set", "Persist a storage location to the config file.")
        {
            models,
            runtimes,
            home,
        };

        set.SetAction((result, _) => ConfigCommand.SetAsync(
            result.GetValue(models),
            result.GetValue(runtimes),
            result.GetValue(home),
            cancellationToken));

        command.Subcommands.Add(set);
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
