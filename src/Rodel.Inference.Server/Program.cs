// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.CommandLine;

namespace Rodel.Inference.Server;

/// <summary>Entry point for the combined daemon and CLI executable.</summary>
internal static class Program
{
    /// <summary>The product name shown in help output; the command itself is <c>rin</c>.</summary>
    private const string ProductName = "Rodel.Inference";

    /// <summary>The port the daemon listens on and the CLI looks for.</summary>
    /// <remarks>
    /// Taken from <see cref="DaemonEndpoint"/> rather than repeated here, because the SDK looks for
    /// the same number and two constants that must agree eventually will not.
    /// </remarks>
    private const int DefaultPort = DaemonEndpoint.DefaultPort;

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

        root.Subcommands.Add(BuildRunCommand(cancellationToken));
        root.Subcommands.Add(BuildSpeakCommand(cancellationToken));
        root.Subcommands.Add(BuildPullCommand(cancellationToken));
        root.Subcommands.Add(BuildFitCommand(cancellationToken));
        root.Subcommands.Add(BuildShowCommand(cancellationToken));
        root.Subcommands.Add(BuildListCommand(cancellationToken));
        root.Subcommands.Add(BuildSearchCommand(cancellationToken));
        root.Subcommands.Add(BuildIndexCommand(cancellationToken));
        root.Subcommands.Add(BuildRemoveCommand(cancellationToken));
        root.Subcommands.Add(BuildDoctorCommand(cancellationToken));
        root.Subcommands.Add(BuildBackendCommand(cancellationToken));
        root.Subcommands.Add(BuildProbeCommand(cancellationToken));
        root.Subcommands.Add(BuildConfigCommand(cancellationToken));
        root.Subcommands.Add(BuildProfileCommand(cancellationToken));
        root.Subcommands.Add(BuildServeCommand(cancellationToken));
        root.Subcommands.Add(BuildPsCommand(cancellationToken));

        if (OperatingSystem.IsWindows())
        {
            root.Subcommands.Add(BuildServiceCommand(cancellationToken));
        }

        return root;
    }

    /// <summary>
    /// Builds the command that asks this machine what it can run ONNX models on.
    /// </summary>
    /// <remarks>
    /// Separate from <c>doctor</c>, which reports the machine a user is on. This one exists to be
    /// run on a machine the developer does not have and to hand its answer back as a document, so
    /// it is shaped around producing that artifact rather than around reading a summary.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The command.</returns>
    private static Command BuildProbeCommand(CancellationToken cancellationToken)
    {
        var asJson = new Option<bool>("--json")
        {
            Description = "Print the capture as JSON, for use as a test fixture.",
        };

        var install = new Option<bool>("--install")
        {
            Description = "Fetch an ONNX Runtime payload when none is installed.",
        };

        var command = new Command("probe", "Report what this machine can run ONNX models on.")
        {
            asJson,
            install,
        };

        command.SetAction((result, _) => ProbeCommand.ExecuteAsync(
            result.GetValue(asJson),
            result.GetValue(install),
            cancellationToken));

        return command;
    }

    private static Command BuildPullCommand(CancellationToken cancellationToken)
    {
        var draftFile = new Option<string?>("--draft-file")
        {
            Description = "Exact GGUF draft file to acquire under a separate explicit stored tag.",
        };
        var model = new Argument<string>("model")
        {
            Description = "Model reference, for example qwen3.6-27b or hf:owner/repository:Q4_K_M.",
        };

        var modelsDirectory = new Option<string?>("--models-dir")
        {
            Description = "Where models are stored, overriding the environment and config file.",
        };

        var acceptLicense = new Option<bool>("--accept-license")
        {
            Description = "Accept the model's declared license before downloading it.",
        };

        var command = new Command("pull", "Download a model into the store without running it.")
        {
            draftFile,
            model,
            modelsDirectory,
            acceptLicense,
        };

        command.SetAction((result, _) => PullCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetValue(modelsDirectory),
            result.GetValue(acceptLicense),
            cancellationToken,
            result.GetValue(draftFile)));

        return command;
    }

    private static Command BuildRunCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model")
        {
            Description = "A profile name, or a model reference such as hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0.",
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

        var local = new Option<bool>("--local")
        {
            Description = "Run in a private worker even when a service is available.",
        };

        var thinking = new Option<ThinkingDisplay>("--thinking")
        {
            Description = "Show the model's reasoning: auto shows it on a terminal only, "
                + "always includes it in redirected output, never hides it.",
            DefaultValueFactory = _ => ThinkingDisplay.Auto,
        };

        var command = new Command("run", "Prepare a model and talk to it.")
        {
            model,
            context,
            gpuLayers,
            prompt,
            local,
            thinking,
            modelsDirectory,
        };

        command.SetAction((result, _) => RunCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetValue(context),
            result.GetValue(gpuLayers),
            result.GetValue(prompt),
            result.GetValue(local),
            result.GetValue(thinking),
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

    private static Command BuildSpeakCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model")
        {
            Description = "A speech-synthesis model reference.",
        };

        var text = new Argument<string>("text")
        {
            Description = "Text to synthesize.",
        };

        var voice = new Option<string?>("--voice", "--speaker")
        {
            Description = "Packaged voice id for a CustomVoice model.",
        };

        var language = new Option<string?>("--language")
        {
            Description = "Language hint understood by the model.",
        };

        var instructions = new Option<string?>("--instructions", "--instruct")
        {
            Description = "Voice-design or delivery-style instructions.",
        };

        var referenceAudio = new Option<string?>("--reference-audio", "--voice-ref")
        {
            Description = "Reference WAV for a voice-cloning model.",
        };

        var referenceText = new Option<string?>("--reference-text")
        {
            Description = "Transcript of the reference WAV.",
        };

        var output = new Option<string>("--output", "-o")
        {
            Description = "WAV file to write atomically.",
            DefaultValueFactory = _ => "speech.wav",
        };

        var local = new Option<bool>("--local")
        {
            Description = "Use a private worker even when a service is available.",
        };

        var play = new Option<bool>("--play")
        {
            Description = "Open the completed WAV in the default player.",
        };

        var acceptLicense = new Option<bool>("--accept-license")
        {
            Description = "Accept the model's declared license before downloading it.",
        };

        var seed = new Option<ulong?>("--seed") { Description = "Sampling seed." };
        var temperature = new Option<float?>("--temperature") { Description = "Sampling temperature." };
        var topP = new Option<float?>("--top-p") { Description = "Nucleus sampling threshold." };
        var topK = new Option<int?>("--top-k") { Description = "Top-k sampling cutoff." };
        var maxTokens = new Option<int?>("--max-tokens") { Description = "Maximum speech tokens." };
        var repetitionPenalty = new Option<float?>("--repetition-penalty")
        {
            Description = "Penalty applied to generated speech tokens.",
        };

        var command = new Command("speak", "Synthesize text to a WAV file.")
        {
            model,
            text,
            voice,
            language,
            instructions,
            referenceAudio,
            referenceText,
            output,
            local,
            play,
            acceptLicense,
            seed,
            temperature,
            topP,
            topK,
            maxTokens,
            repetitionPenalty,
        };

        command.SetAction((result, _) => SpeakCommand.ExecuteAsync(
            new SpeakCommandOptions
            {
                Model = result.GetValue(model)!,
                Text = result.GetValue(text)!,
                Voice = result.GetValue(voice),
                Language = result.GetValue(language),
                Instructions = result.GetValue(instructions),
                ReferenceAudio = result.GetValue(referenceAudio),
                ReferenceText = result.GetValue(referenceText),
                Output = result.GetValue(output)!,
                Local = result.GetValue(local),
                Play = result.GetValue(play),
                AcceptLicense = result.GetValue(acceptLicense),
                Seed = result.GetValue(seed),
                Temperature = result.GetValue(temperature),
                TopP = result.GetValue(topP),
                TopK = result.GetValue(topK),
                MaxTokens = result.GetValue(maxTokens),
                RepetitionPenalty = result.GetValue(repetitionPenalty),
            },
            cancellationToken));

        return command;
    }

    /// <summary>
    /// Builds the command that reports what a stored model is.
    /// </summary>
    /// <remarks>
    /// A sibling of <c>fit</c> rather than a flag on it. "Does this fit on this machine" and "what
    /// is this" are different questions with different answers, and one command answering both
    /// would have to be told which was being asked.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The command.</returns>
    private static Command BuildShowCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model")
        {
            Description = "A stored model reference.",
        };

        // Zero-or-one, so `--template` alone reads the one that is applied. Naming a template you
        // have not seen listed is the harder half, and the summary lists them.
        var template = new Option<string?>("--template")
        {
            Description = "Print a chat template's source instead of the summary.",
            Arity = ArgumentArity.ZeroOrOne,
        };

        var modelsDirectory = new Option<string?>("--models-dir")
        {
            Description = "Where models are stored, overriding the environment and config file.",
        };

        var command = new Command("show", "Report what a stored model is.")
        {
            model,
            template,
            modelsDirectory,
        };

        command.SetAction((result, _) => ShowCommand.ExecuteAsync(
            result.GetValue(model)!,
            result.GetResult(template) is null ? null : result.GetValue(template) ?? string.Empty,
            result.GetValue(modelsDirectory),
            cancellationToken));

        return command;
    }

    /// <summary>
    /// Builds the profile commands.
    /// </summary>
    /// <remarks>
    /// A profile is the only way to say how a model is loaded over the API, because no wire
    /// protocol has a field for context length or layer offload. <c>show</c> is what makes the
    /// document format safe to use: it prints what the parse produced, so a heading that was read
    /// as a message separator is visible rather than merely surprising.
    /// </remarks>
    /// <param name="cancellationToken">Cancels whatever the invoked command does.</param>
    /// <returns>The command.</returns>
    private static Command BuildProfileCommand(CancellationToken cancellationToken)
    {
        var command = new Command("profile", "Named bindings of a model to how it is loaded and prompted.");
        command.SetAction((_, _) => ProfileCommands.ListAsync(cancellationToken));

        var list = new Command("ls", "List the profiles on this machine.");
        list.SetAction((_, _) => ProfileCommands.ListAsync(cancellationToken));
        command.Subcommands.Add(list);

        var showName = new Argument<string>("name") { Description = "The profile to show." };
        var show = new Command("show", "Print what a profile parses to, including its prompt and prefix.")
        {
            showName,
        };

        show.SetAction((result, _) =>
            ProfileCommands.ShowAsync(result.GetValue(showName)!, cancellationToken));
        command.Subcommands.Add(show);

        var newName = new Argument<string>("name") { Description = "The profile to create." };
        var newModel = new Option<string>("--model")
        {
            Description = "The model the profile runs.",
            Required = true,
        };

        var scaffold = new Command("new", "Write a profile document to edit.") { newName, newModel };
        scaffold.SetAction((result, _) => ProfileCommands.NewAsync(
            result.GetValue(newName)!,
            result.GetValue(newModel)!,
            cancellationToken));

        command.Subcommands.Add(scaffold);

        return command;
    }

    private static Command BuildConfigCommand(CancellationToken cancellationToken)
    {
        var command = new Command("config", "Show or change where models and runtimes are stored.");
        command.SetAction((_, _) => ConfigCommand.ShowAsync(cancellationToken));

        var models = new Option<string?>("--models-dir") { Description = "Where models are stored." };
        var runtimes = new Option<string?>("--runtimes-dir") { Description = "Where backend payloads are installed." };
        var home = new Option<string?>("--home")
        {
            Description = "Place both under one root. Expanded to two paths when saved.",
        };

        var huggingFace = new Option<string?>("--hf-endpoint")
        {
            Description = "Reach Hugging Face through a mirror. Pass an empty value to clear it.",
        };

        var index = new Option<string?>("--index")
        {
            Description = "Fetch the model index from elsewhere. Pass an empty value to clear it.",
        };

        var set = new Command("set", "Persist a storage location to the config file.")
        {
            models,
            runtimes,
            home,
            huggingFace,
            index,
        };

        set.SetAction((result, _) => ConfigCommand.SetAsync(
            result.GetValue(models),
            result.GetValue(runtimes),
            result.GetValue(home),
            result.GetValue(huggingFace),
            result.GetValue(index),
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

    private static Command BuildSearchCommand(CancellationToken cancellationToken)
    {
        var query = new Argument<string>("query") { Description = "Text to look for in the index." };
        var command = new Command("search", "Find models by short name.") { query };

        command.SetAction((result, _) =>
            SearchCommand.ExecuteAsync(result.GetValue(query)!, cancellationToken));

        return command;
    }

    /// <summary>
    /// Builds the <c>index</c> command.
    /// </summary>
    /// <remarks>
    /// There is no <c>index status</c>: the state of the index on this machine is part of the state
    /// of this machine, which is what <c>doctor</c> reports. That is the same reason there is no
    /// <c>service status</c>.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The command.</returns>
    private static Command BuildIndexCommand(CancellationToken cancellationToken)
    {
        var command = new Command("index", "Refresh or rebuild the model index.");

        var refresh = new Command("refresh", "Fetch the published index now.");
        refresh.SetAction((_, _) => IndexRefreshCommand.ExecuteAsync(cancellationToken));

        var output = new Option<string>("--out")
        {
            Description = "Where to write the index.",
            DefaultValueFactory = _ => "model-index.json",
        };

        var top = new Option<int>("--top")
        {
            Description = "How many of each registry's most downloaded repositories to consider.",
            DefaultValueFactory = _ => 500,
        };

        var build = new Command("build", "Crawl the registries and write an index.") { output, top };
        build.SetAction((result, _) => IndexBuildCommand.ExecuteAsync(
            result.GetValue(output)!,
            result.GetValue(top),
            cancellationToken));

        command.Subcommands.Add(refresh);
        command.Subcommands.Add(build);
        return command;
    }

    /// <summary>
    /// Builds the command that lists, selects and reclaims llama.cpp builds.
    /// </summary>
    /// <remarks>
    /// Three verbs and no bare action. "Which backend is in effect and why" is already answered by
    /// <c>rin doctor</c>, and a second answer to one question is what this repository spends its
    /// effort avoiding.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the command.</param>
    /// <returns>The command.</returns>
    private static Command BuildBackendCommand(CancellationToken cancellationToken)
    {
        var command = new Command("backend", "List, select and reclaim llama.cpp builds.");

        var list = new Command("ls", "Show installed builds and which one is in effect.");
        var available = new Option<bool>("--available")
        {
            Description = "Show the variants upstream publishes for this machine instead.",
        };

        list.Options.Add(available);
        list.SetAction((result, _) => BackendCommand.ListAsync(
            result.GetValue(available),
            cancellationToken));

        var build = new Argument<string?>("build")
        {
            Description = "Build to pin, for example b10176.",
            Arity = ArgumentArity.ZeroOrOne,
        };

        var variant = new Option<string?>("--variant")
        {
            Description = "Accelerator variant to use, for example cuda-12.4, vulkan or cpu.",
        };

        var path = new Option<string?>("--path")
        {
            Description = "Directory holding your own compiled llama-server.",
        };

        var latest = new Option<bool>("--latest")
        {
            Description = "Clear the pinned build, the variant and the local build path.",
        };

        var use = new Command("use", "Pin a build or variant, use your own, or choose one.")
        {
            build,
            variant,
            path,
            latest,
        };

        use.SetAction((result, _) => BackendCommand.UseAsync(
            result.GetValue(build),
            result.GetValue(variant),
            result.GetValue(path),
            result.GetValue(latest),
            cancellationToken));

        var target = new Argument<string>("build") { Description = "Build to remove, for example b10145." };
        var remove = new Command("rm", "Remove an installed build.") { target };
        remove.SetAction((result, _) => BackendCommand.RemoveAsync(
            result.GetValue(target)!,
            cancellationToken));

        command.Subcommands.Add(list);
        command.Subcommands.Add(use);
        command.Subcommands.Add(remove);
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

    /// <summary>
    /// Builds the <c>service</c> command.
    /// </summary>
    /// <remarks>
    /// Install and uninstall only. <c>Start-Service</c> and <c>Stop-Service</c> already exist and
    /// already work on this service, so wrapping them would add two commands to maintain in
    /// exchange for one line of typing; installation prints them instead. Service state is reported
    /// by <c>rin doctor</c>, which already answers "what is the state of this machine".
    /// </remarks>
    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static Command BuildServiceCommand(CancellationToken cancellationToken)
    {
        var host = new Option<string?>("--host")
        {
            Description = "Interface the service binds. Defaults to 127.0.0.1, this machine only.",
        };

        var port = new Option<int>("--port")
        {
            Description = "TCP port the service listens on.",
            DefaultValueFactory = _ => DefaultPort,
        };

        var apiKey = new Option<string?>("--api-key")
        {
            Description = "Token callers must present. Required when binding beyond loopback.",
        };

        var install = new Command("install", "Register the control plane as a Windows service.")
        {
            host,
            port,
            apiKey,
        };

        install.SetAction((result, _) => ServiceCommand.InstallAsync(
            result.GetValue(host),
            result.GetValue(port),
            result.GetValue(apiKey),
            cancellationToken));

        var uninstall = new Command("uninstall", "Stop and remove the Windows service.");
        uninstall.SetAction((_, _) => ServiceCommand.UninstallAsync(cancellationToken));

        return new Command("service", "Install or remove the daemon as a Windows service.")
        {
            install,
            uninstall,
        };
    }

    private static Command BuildServeCommand(CancellationToken cancellationToken)
    {
        var host = new Option<string?>("--host")
        {
            Description = "Interface to bind. Defaults to 127.0.0.1, this machine only.",
        };

        var port = new Option<int>("--port")
        {
            Description = "TCP port to listen on.",
            DefaultValueFactory = _ => DefaultPort,
        };

        var apiKey = new Option<string?>("--api-key")
        {
            Description = "Bearer token callers must present. Required when binding beyond loopback.",
        };

        var modelsDirectory = new Option<string?>("--models-dir")
        {
            Description = "Where models are stored, overriding the environment and config file.",
        };

        var runtimesDirectory = new Option<string?>("--runtimes-dir")
        {
            Description = "Where backend payloads are installed, overriding the environment and config file.",
        };

        var command = new Command("serve", "Run the OpenAI-compatible control plane in the foreground.")
        {
            host,
            port,
            apiKey,
            modelsDirectory,
            runtimesDirectory,
        };

        command.SetAction((result, _) => ServeCommand.ExecuteAsync(
            result.GetValue(host),
            result.GetValue(port),
            result.GetValue(apiKey),
            result.GetValue(modelsDirectory),
            result.GetValue(runtimesDirectory),
            cancellationToken));

        return command;
    }

    private static Command BuildPsCommand(CancellationToken cancellationToken)
    {
        var host = new Option<string?>("--host")
        {
            Description = "Where the daemon is listening. Defaults to 127.0.0.1.",
        };

        var port = new Option<int>("--port")
        {
            Description = "The daemon's port.",
            DefaultValueFactory = _ => DefaultPort,
        };

        var apiKey = new Option<string?>("--api-key")
        {
            Description = "Bearer token, if the daemon requires one.",
        };

        var command = new Command("ps", "Show what the running daemon has loaded.")
        {
            host,
            port,
            apiKey,
        };

        command.SetAction((result, _) => PsCommand.ExecuteAsync(
            result.GetValue(host),
            result.GetValue(port),
            result.GetValue(apiKey),
            cancellationToken));

        return command;
    }
}
