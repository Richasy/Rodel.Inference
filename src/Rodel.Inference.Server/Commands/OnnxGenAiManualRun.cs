// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Globalization;

namespace Rodel.Inference.Server;

/// <summary>
/// A hidden, opt-in seam for validating the ONNX Runtime GenAI backend against a real model.
/// </summary>
/// <remarks>
/// <para>
/// <b>Not a product command.</b> PR A is the internal worker and runtime foundation; the product
/// surfaces — pulling ONNX models, a scheduler registry, protocol routing — arrive in PR B. This
/// entry exists only so the whole path can be exercised by hand on a machine that has the hardware,
/// and it is routed before the command tree so it never appears in help.
/// </para>
/// <para>
/// <b>No machine paths are baked in.</b> The model directory and prompt are supplied on the command
/// line, so a validator points it at whatever local model they have. The runtime relaunches this
/// same executable as the worker, which is the launch target PR A ships.
/// </para>
/// </remarks>
internal static class OnnxGenAiManualRun
{
    /// <summary>The hidden switch that runs a one-shot ONNX Runtime GenAI generation.</summary>
    internal const string Argument = "--onnx-genai-run";

    /// <summary>
    /// Loads a model directory, runs one generation, and prints it.
    /// </summary>
    /// <param name="args">The process arguments: the switch, a model directory, and an optional prompt.</param>
    /// <param name="cancellationToken">Cancels the run.</param>
    /// <returns>The exit code.</returns>
    public static async Task<int> ExecuteAsync(string[] args, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(args);

        if (args.Length < 2)
        {
            Console.Error.WriteLine($"usage: {Argument} <model-directory> [prompt]");
            return 2;
        }

        var modelDirectory = args[1];
        var prompt = args.Length > 2 ? args[2] : "Reply with exactly: ONNX works";

        var reporter = new ConsoleReporter(Console.Error, interactive: false);
        using var context = await CommandContext
            .CreateAsync(payloadProgress: reporter.PayloadProgress(), cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var runtime = new OnnxGenAiRuntime(
            context.OnnxGenAiPayloads,
            new OnnxGenAiRuntimeOptions
            {
                Launch = OnnxGenAiWorkerLaunch.ForCurrentExecutable(),
                PayloadProgress = context.PayloadProgress,
            });

        var artifacts = ModelArtifacts.OnnxGenAiDirectory(modelDirectory);

        ModelInfo info;
        try
        {
            info = await runtime.InspectModelAsync(artifacts, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is IOException or InvalidDataException or FileNotFoundException or DirectoryNotFoundException)
        {
            Console.Error.WriteLine($"Could not inspect the model: {failure.Message}");
            return 1;
        }

        Console.Error.WriteLine(string.Format(
            CultureInfo.InvariantCulture,
            "model: {0}, context {1}, {2} blocks, hidden {3}",
            info.Architecture,
            info.TrainedContextLength,
            info.BlockCount,
            info.EmbeddingLength));

        var model = new ModelId { Name = Path.GetFileName(Path.TrimEndingDirectorySeparator(modelDirectory)) };
        var options = new ModelLoadOptions();

        IInferenceWorker worker;
        try
        {
            worker = await runtime.StartWorkerAsync(model, artifacts, options, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is InvalidOperationException or IOException)
        {
            Console.Error.WriteLine($"Could not start a worker: {failure.Message}");
            return 1;
        }

        await using (worker.ConfigureAwait(false))
        {
            var request = new InferenceRequest(
            [
                ChatMessage.FromText(ChatRole.System, "You are a concise assistant."),
                ChatMessage.FromText(ChatRole.User, prompt),
            ],
            new SamplingOptions { MaxTokens = 64 });

            await foreach (var evt in worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                switch (evt)
                {
                    case InferenceEvent.TextDelta delta:
                        Console.Write(delta.Text);
                        break;
                    case InferenceEvent.Completed completed:
                        Console.WriteLine();
                        Console.Error.WriteLine(string.Format(
                            CultureInfo.InvariantCulture,
                            "finished: {0}, prompt {1}, completion {2}",
                            completed.Reason,
                            completed.Usage?.PromptTokens,
                            completed.Usage?.CompletionTokens));
                        break;
                    case InferenceEvent.Failed failed:
                        Console.WriteLine();
                        Console.Error.WriteLine($"failed: {failed.Error.Message} {failed.Error.Detail}");
                        return 1;
                }
            }
        }

        return 0;
    }
}
