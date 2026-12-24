// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.CommandLine;
using System.Runtime.Versioning;

namespace Rodel.Inference.Server;

/// <summary>Daemon, backend, store and diagnostic subcommand definitions for the <c>rin</c> CLI.</summary>
internal static partial class CommandLineBuilder
{
    private const int DefaultPort = DaemonEndpoint.DefaultPort;

    internal static Command BuildProbeCommand(CancellationToken cancellationToken)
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

    internal static Command BuildProfileCommand(CancellationToken cancellationToken)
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

    internal static Command BuildConfigCommand(CancellationToken cancellationToken)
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

    internal static Command BuildIndexCommand(CancellationToken cancellationToken)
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

    internal static Command BuildBackendCommand(CancellationToken cancellationToken)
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

    internal static Command BuildDoctorCommand(CancellationToken cancellationToken)
    {
        var command = new Command("doctor", "Report machine, store, registry and backend status.");
        command.SetAction((_, _) => DoctorCommand.ExecuteAsync(cancellationToken));
        return command;
    }

    [SupportedOSPlatform("windows")]
    internal static Command BuildServiceCommand(CancellationToken cancellationToken)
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

    internal static Command BuildServeCommand(CancellationToken cancellationToken)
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

    internal static Command BuildPsCommand(CancellationToken cancellationToken)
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
            ReadExplicitPort(result, port),
            result.GetValue(apiKey),
            cancellationToken));

        return command;
    }

    internal static int? ReadExplicitPort(ParseResult result, Option<int> portOption) =>
        result.GetResult(portOption) is { Implicit: false }
            ? result.GetValue(portOption)
            : null;
}
