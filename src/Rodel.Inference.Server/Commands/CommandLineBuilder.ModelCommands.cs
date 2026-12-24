// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.CommandLine;

namespace Rodel.Inference.Server;

/// <summary>Model-oriented subcommand definitions for the <c>rin</c> CLI.</summary>
internal static partial class CommandLineBuilder
{
    internal static Command BuildPullCommand(CancellationToken cancellationToken)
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

    internal static Command BuildRunCommand(CancellationToken cancellationToken)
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

    internal static Command BuildFitCommand(CancellationToken cancellationToken)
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

    internal static Command BuildSpeakCommand(CancellationToken cancellationToken)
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

    internal static Command BuildShowCommand(CancellationToken cancellationToken)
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

    internal static Command BuildListCommand(CancellationToken cancellationToken)
    {
        var command = new Command("list", "List stored models.");
        command.Aliases.Add("ls");
        command.SetAction((_, _) => ListCommand.ExecuteAsync(cancellationToken));
        return command;
    }

    internal static Command BuildSearchCommand(CancellationToken cancellationToken)
    {
        var query = new Argument<string>("query") { Description = "Text to look for in the index." };
        var command = new Command("search", "Find models by short name.") { query };

        command.SetAction((result, _) =>
            SearchCommand.ExecuteAsync(result.GetValue(query)!, cancellationToken));

        return command;
    }

    internal static Command BuildRemoveCommand(CancellationToken cancellationToken)
    {
        var model = new Argument<string>("model") { Description = "Model reference to remove." };
        var command = new Command("rm", "Remove a stored model.") { model };

        command.SetAction((result, _) =>
            RemoveCommand.ExecuteAsync(result.GetValue(model)!, cancellationToken));

        return command;
    }
}
