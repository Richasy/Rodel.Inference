// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>
/// Runs the control plane in the foreground.
/// </summary>
/// <remarks>
/// One daemon holds one scheduler, which is what makes a model loaded by one client still loaded
/// for the next. Running the same models through <c>rin run</c> instead gives each invocation its
/// own scheduler and its own worker, so nothing is shared.
/// </remarks>
internal static class ServeCommand
{
    internal static readonly string[] EndpointDescriptions =
    [
        "POST /v1/chat/completions   OpenAI chat, streaming and complete",
        "POST /v1/responses          OpenAI responses, streaming and complete",
        "POST /v1/messages           Anthropic messages, streaming and complete",
        "POST /v1/embeddings         OpenAI embeddings, float or base64",
        "POST /v1/audio/speech       OpenAI text-to-speech, complete WAV",
        "POST /v1/rerank             cross-encoder reranking, Jina or TEI",
        "GET  /v1/models             models in the store",
        "GET  /v1/models/{id}        one model",
        "POST /models/load           load a model before it is asked for",
        "POST /models/unload         give its memory back now",
        "GET  /ps                    what is loaded right now",
        "GET  /health                who is listening, and readiness",
    ];

    public static Task<int> ExecuteAsync(
        string? host,
        int port,
        string? apiKey,
        string? modelsDirectory,
        string? runtimesDirectory,
        CancellationToken cancellationToken) =>
        ExecuteCoreAsync(
            host,
            port,
            apiKey,
            modelsDirectory,
            runtimesDirectory,
            new ConsoleReporter(Console.Out, !Console.IsOutputRedirected),
            cancellationToken);

    internal static async Task<int> ExecuteCoreAsync(
        string? host,
        int port,
        string? apiKey,
        string? modelsDirectory,
        string? runtimesDirectory,
        ConsoleReporter reporter,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(reporter);

        if (!ControlPlane.TryValidateBinding(
            host,
            port,
            apiKey,
            allowDynamicPort: true,
            out var options,
            out var bindingFailure))
        {
            reporter.Failure(bindingFailure.Summary);
            foreach (var detail in bindingFailure.Details)
            {
                reporter.Detail(detail);
            }

            return 2;
        }

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, runtimesDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // Readable, not writable. The daemon serves what is already in the store and never pulls
        // into it, so writability is a different question — and demanding it breaks exactly the
        // least-privilege service account that was deliberately granted read and nothing more.
        if (StorePaths.CheckReadable(context.Paths.Models.Path) is { } problem)
        {
            reporter.Failure($"models directory is not usable: {problem}");
            reporter.Detail(context.Paths.Models.ToString());
            return 1;
        }

        // Printed the same way whether this is a terminal or a service. Behaviour that differs by
        // host is behaviour nobody can reproduce from the other side, and the banner costs a
        // service nothing but a few lines nothing reads.
        reporter.Section("Control plane");
        reporter.Detail($"listening on {options.Url}");
        reporter.Detail(options.ApiKey is { Length: > 0 } ? "api key required" : "no api key: this machine only");
        reporter.Detail($"models {context.Paths.Models}");

        Console.WriteLine();
        reporter.Section("Endpoints");
        foreach (var endpoint in EndpointDescriptions)
        {
            reporter.Detail(endpoint);
        }

        Console.WriteLine();

        try
        {
            return await ControlPlane.RunAsync(options, context, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Ctrl+C. The scheduler is disposed on the way out, which reaps every worker process
            // tree rather than leaving them holding device memory.
            Console.WriteLine();
            reporter.Detail("stopped");
            return 0;
        }
        catch (IOException failure)
        {
            reporter.Failure($"could not listen on {options.Url}: {failure.Message}");
            return 1;
        }
    }
}
