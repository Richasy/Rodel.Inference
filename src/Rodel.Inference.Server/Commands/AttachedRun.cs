// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Text;
using MeaiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using MeaiChatRole = Microsoft.Extensions.AI.ChatRole;

namespace Rodel.Inference.Server;

/// <summary>
/// The half of <c>rin run</c> that talks to a service instead of owning a worker.
/// </summary>
/// <remarks>
/// <para>
/// Built on the published package rather than on a second copy of its wire handling. The executable
/// referencing its own NuGet package costs nothing measurable — the trimmer removes what is unused,
/// and the published binary is the same size to two decimal places — and it means the command line
/// and an application using the package cannot disagree about what talking to a service means.
/// </para>
/// <para>
/// What the run shows does not shrink when it attaches. The hardware probe and the fit plan are
/// computed from the model file and this machine, neither of which requires owning the worker, and
/// the allocation is read back from the service's own residency. Only the last of those was ever in
/// doubt, and the service reports it.
/// </para>
/// </remarks>
internal static class AttachedRun
{
    /// <summary>
    /// Looks for a service that can serve this model.
    /// </summary>
    /// <param name="model">The model reference as the caller wrote it.</param>
    /// <param name="cancellationToken">Cancels the handshake.</param>
    /// <returns>An engine attached to a service that has the model, or null.</returns>
    /// <remarks>
    /// Discovery is the package's, not a second implementation of it: the ordered endpoint list,
    /// the identifying handshake and the loopback rewriting all live there and are tested there.
    /// An engine that resolved to hosting instead is disposed and discarded — the cost is a few
    /// objects and one configuration file read, which is cheaper than a parallel implementation
    /// that can drift.
    /// </remarks>
    public static async Task<InferenceEngine?> FindServiceAsync(
        string model,
        CancellationToken cancellationToken)
    {
        InferenceEngine engine;
        try
        {
            engine = await InferenceEngine.CreateAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);
        }
        catch (InvalidOperationException)
        {
            // A configured endpoint that does not answer. The run does not fail for it: this is a
            // conversation the user asked for, and a private worker still delivers it.
            return null;
        }

        if (engine.Mode is not InferenceMode.Client)
        {
            await engine.DisposeAsync().ConfigureAwait(false);
            return null;
        }

        var served = await engine.GetModelsAsync(cancellationToken).ConfigureAwait(false);
        if (served.Contains(model, StringComparer.Ordinal))
        {
            return engine;
        }

        await engine.DisposeAsync().ConfigureAwait(false);
        return null;
    }

    /// <summary>
    /// Reports what the service currently holds for this model.
    /// </summary>
    /// <param name="reporter">Where to write.</param>
    /// <param name="endpoint">The service to ask.</param>
    /// <param name="model">The model reference.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <remarks>
    /// Read from the service rather than predicted here. A run that printed a local
    /// prediction-versus-measurement comparison for a model it did not load would be describing a
    /// state its runtime is not in, which is the shape of Jan
    /// <see href="https://github.com/janhq/jan/issues/8517">#8517</see> — a model shown as loaded
    /// while device memory was empty. When the service has not loaded it yet, that is said plainly
    /// instead.
    /// </remarks>
    public static async Task ShowResidencyAsync(
        ConsoleReporter reporter,
        Uri endpoint,
        string model,
        CancellationToken cancellationToken)
    {
        try
        {
            using var client = LoopbackHttp.For(endpoint, TimeSpan.FromSeconds(10));
            var stream = await client
                .GetStreamAsync(new Uri(endpoint, "ps"), cancellationToken)
                .ConfigureAwait(false);

            DaemonResidency? residency;
            await using (stream.ConfigureAwait(false))
            {
                residency = await System.Text.Json.JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Residency, cancellationToken)
                    .ConfigureAwait(false);
            }

            var resident = residency?.Models
                .Find(entry => string.Equals(entry.Model, model, StringComparison.Ordinal));

            if (resident is null)
            {
                reporter.Detail("not loaded yet; the service loads it on the first message");
                return;
            }

            foreach (var (device, bytes) in resident.DeviceMemoryBytes.OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                reporter.Detail($"{device} holds {ConsoleReporter.Format((long)bytes)} in the service");
            }
        }
        catch (Exception failure) when (failure is HttpRequestException
            or System.Text.Json.JsonException
            or IOException
            or TaskCanceledException)
        {
            reporter.Detail("the service did not report its residency");
        }
    }

    /// <summary>
    /// Builds the exchange that sends one turn to a service.
    /// </summary>
    /// <param name="chat">The client the engine handed out.</param>
    /// <param name="thinking">What to do with the model's reasoning.</param>
    /// <param name="spinnerLabel">What the spinner says while nothing has arrived.</param>
    /// <returns>An exchange the shared chat loop can drive.</returns>
    /// <remarks>
    /// The display settings are threaded through here rather than defaulted, because a run that
    /// attached to a service and a run that owns its worker are the same conversation to the person
    /// having it. Letting this path fall back to its own defaults is how the two placements grow
    /// different behaviour, which is the reason the chat loop is shared in the first place.
    /// </remarks>
    public static ChatExchange Exchange(
        IChatClient chat,
        ThinkingDisplay thinking,
        string spinnerLabel) => async (history, capture, cancellationToken) =>
    {
        using var writer = AnswerWriter.ForConsole(thinking, spinnerLabel);
        writer.Begin();

        InferenceUsage? usage = null;

        try
        {
            await foreach (var update in chat
                .GetStreamingResponseAsync(Translate(history), cancellationToken: cancellationToken)
                .ConfigureAwait(false))
            {
                foreach (var content in update.Contents)
                {
                    switch (content)
                    {
                        case TextReasoningContent reasoning:
                            writer.Reasoning(reasoning.Text ?? string.Empty);
                            break;

                        case TextContent text when text.Text.Length > 0:
                            writer.Text(text.Text);
                            capture?.Append(text.Text);
                            break;

                        case FunctionCallContent call:
                            writer.Tool(call.Name);
                            break;

                        // The library has no usage property on an update, so the counts arrive as
                        // content or not at all — and the durations behind a throughput figure ride
                        // in AdditionalCounts, which is the only channel it offers for a
                        // measurement that is not one of its three token counts.
                        case UsageContent counted:
                            usage = counted.Details.ToInferenceUsage();
                            break;
                    }
                }
            }

            writer.Complete();
            return TurnOutcome.Answered(usage);
        }
        catch (ModelLoadException failure)
        {
            writer.Complete();
            Console.WriteLine($"  x {failure.Error.Kind}: {failure.Error.Message}");

            // Same rule as the private path in RunCommand: the service's reason for refusing a
            // load is the whole diagnostic, and it is the only one an attached run ever gets.
            if (failure.Error.Detail is { Length: > 0 } detail)
            {
                Console.WriteLine($"    {detail}");
            }

            return TurnOutcome.Broken;
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            // The service went away between turns. Attaching makes this reachable in a way a
            // private worker never was — the engine is a separate process that can be stopped,
            // upgraded or uninstalled mid-conversation — so it ends the turn rather than the
            // session, and the history stays consistent with what the model actually saw.
            writer.Complete();
            Console.WriteLine($"  x the service stopped answering: {failure.Message}");
            return TurnOutcome.Broken;
        }
    };

    private static List<MeaiChatMessage> Translate(IReadOnlyList<ChatMessage> history)
    {
        var translated = new List<MeaiChatMessage>(history.Count);
        foreach (var message in history)
        {
            var text = new StringBuilder();
            foreach (var part in message.Content)
            {
                if (part is ContentPart.Text piece)
                {
                    text.Append(piece.Value);
                }
            }

            translated.Add(new MeaiChatMessage(
                message.Role switch
                {
                    ChatRole.System => MeaiChatRole.System,
                    ChatRole.Assistant => MeaiChatRole.Assistant,
                    ChatRole.Tool => MeaiChatRole.Tool,
                    _ => MeaiChatRole.User,
                },
                text.ToString()));
        }

        return translated;
    }
}
