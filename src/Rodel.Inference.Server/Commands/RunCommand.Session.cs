// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Spectre.Console;

namespace Rodel.Inference.Server;

/// <summary>Streams one turn, printing it, and reports how it ended.</summary>
/// <param name="history">The conversation so far, ending with the user's turn.</param>
/// <param name="capture">Collects the answer text so it can be added to the history.</param>
/// <param name="cancellationToken">Cancels generation.</param>
/// <returns>What the turn cost, and whether it should be dropped from the history.</returns>
internal delegate Task<TurnOutcome> ChatExchange(
    IReadOnlyList<ChatMessage> history,
    System.Text.StringBuilder? capture,
    CancellationToken cancellationToken);

/// <summary>How one turn ended, and what it cost.</summary>
/// <param name="Failed">True when the turn should be dropped from the history.</param>
/// <param name="Usage">
/// What the backend reported, or null when the turn ended before saying. A turn that failed
/// mid-stream and a turn stopped with Ctrl+C are the same statement here — both may have produced
/// tokens nobody can now count — which is why they are one case rather than two.
/// </param>
internal readonly record struct TurnOutcome(bool Failed, InferenceUsage? Usage)
{
    /// <summary>A turn that ended without an answer and without counts.</summary>
    public static TurnOutcome Broken => new(Failed: true, Usage: null);

    /// <summary>A turn that answered.</summary>
    /// <param name="usage">What it reported, if anything.</param>
    /// <returns>The outcome.</returns>
    public static TurnOutcome Answered(InferenceUsage? usage) => new(Failed: false, Usage: usage);
}

internal static partial class RunCommand
{
    /// <summary>
    /// Answers one prompt and leaves.
    /// </summary>
    /// <remarks>
    /// No session summary here. This is not a conversation — there is nothing to accumulate over —
    /// and the answer is routinely the input to something else, where a summary appended to it is
    /// decoration in a file being read as content.
    /// </remarks>
    private static async Task<int> SinglePromptAsync(
        ChatExchange exchange,
        string prompt,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        var outcome = await exchange(
            [ChatMessage.FromText(ChatRole.User, prompt)],
            null,
            cancellationToken).ConfigureAwait(false);

        output.WriteLine();
        return outcome.Failed ? 1 : 0;
    }

    /// <summary>
    /// Reads, sends and prints turns until the user leaves.
    /// </summary>
    private static async Task<int> ChatLoopAsync(
        ChatExchange exchange,
        TextWriter output,
        bool interactive,
        CancellationToken cancellationToken)
    {
        var history = new List<ChatMessage>();
        var console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Out = new AnsiConsoleOutput(output),
            Ansi = interactive ? AnsiSupport.Detect : AnsiSupport.No,
            ColorSystem = ColorSystemSupport.Detect,
        });

        var glyphs = ConsoleLayout.GlyphsFor(console);

        // Colour is emphasis, never meaning: a terminal that shows none still gets three marks.
        var prompt = ConsoleLayout.PromptMarkup(
            glyphs,
            colour: interactive && console.Profile.Capabilities.ColorSystem != ColorSystem.NoColors);

        var session = SessionUsage.Empty;

        while (!cancellationToken.IsCancellationRequested)
        {
            console.Markup(interactive ? prompt + " " : prompt);
            var line = Console.ReadLine();

            if (line is null)
            {
                // Ctrl+C or a closed standard input while the prompt was on screen, so the cursor
                // is sitting after it. Without this the summary is printed onto the prompt line —
                // found by running the command through a real terminal, where it read
                // "❯❯❯   Session".
                output.WriteLine();
                break;
            }

            if (line is "/exit" or "/quit")
            {
                break;
            }

            if (line.Length == 0)
            {
                continue;
            }

            output.WriteLine();

            history.Add(ChatMessage.FromText(ChatRole.User, line));

            var reply = new System.Text.StringBuilder();

            TurnOutcome outcome;
            try
            {
                outcome = await exchange(history, reply, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // The turn really happened and really cost something; what it cost arrives on a
                // trailing frame that a cancelled stream never delivers. Recorded as a turn with no
                // counts so the summary can say the total is short, rather than silently omitted.
                outcome = TurnOutcome.Broken;
            }

            session = session.Add(outcome.Usage);

            output.WriteLine();

            if (outcome.Failed)
            {
                // Dropping the failed turn keeps the history consistent with what the model saw.
                history.RemoveAt(history.Count - 1);
                continue;
            }

            history.Add(ChatMessage.FromText(ChatRole.Assistant, reply.ToString()));
        }

        SessionUsageView.Write(new ConsoleReporter(output, interactive), session, interactive);

        return 0;
    }

    /// <summary>
    /// Streams one turn from a worker this process owns.
    /// </summary>
    /// <param name="worker">The worker holding the model.</param>
    /// <param name="request">The turn to send.</param>
    /// <param name="thinking">What to do with the model's reasoning.</param>
    /// <param name="spinnerLabel">What the spinner says while nothing has arrived.</param>
    /// <param name="cancellationToken">Cancels generation.</param>
    /// <param name="capture">Collects the answer text for the history.</param>
    /// <returns>What the turn cost, and whether it should be dropped.</returns>
    internal static Task<TurnOutcome> StreamAsync(
        IInferenceWorker worker,
        InferenceRequest request,
        ThinkingDisplay thinking,
        string spinnerLabel,
        CancellationToken cancellationToken,
        System.Text.StringBuilder? capture = null) =>
        StreamCoreAsync(
            worker,
            request,
            thinking,
            spinnerLabel,
            Console.Out,
            !Console.IsOutputRedirected,
            capture,
            cancellationToken);

    private static async Task<TurnOutcome> StreamCoreAsync(
        IInferenceWorker worker,
        InferenceRequest request,
        ThinkingDisplay thinking,
        string spinnerLabel,
        TextWriter output,
        bool interactive,
        System.Text.StringBuilder? capture,
        CancellationToken cancellationToken)
    {
        using var writer = new AnswerWriter(
            output,
            interactive,
            ThinkingDisplayPolicy.ShouldShow(thinking, interactive),
            spinnerLabel);
        writer.Begin();

        InferenceUsage? usage = null;

        try
        {
            await foreach (var evt in worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                switch (evt)
                {
                    case InferenceEvent.ReasoningDelta reasoning:
                        writer.Reasoning(reasoning.Text);
                        break;

                    case InferenceEvent.TextDelta delta:
                        writer.Text(delta.Text);

                        // The capture is always the raw Markdown, never the rendering: it becomes
                        // the assistant's turn in the history, and the model has to be shown what
                        // it wrote.
                        capture?.Append(delta.Text);
                        break;

                    case InferenceEvent.ToolCallStarted started:
                        writer.Tool(started.ToolName);
                        break;

                    // Both carry the same counts — the standalone event is emitted first and the
                    // terminal one repeats it — so the last of them to arrive wins rather than
                    // being added twice.
                    case InferenceEvent.UsageReported reported:
                        usage = reported.Usage;
                        break;

                    case InferenceEvent.Completed completed:
                        usage = completed.Usage ?? usage;
                        break;

                    case InferenceEvent.Failed failure:
                        writer.Complete();
                        output.WriteLine($"  x {failure.Error.Kind}: {failure.Error.Message}");

                        if (failure.Error.Detail is { Length: > 0 } detail)
                        {
                            output.WriteLine($"    {detail}");
                        }

                        return TurnOutcome.Broken;
                }
            }
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            // The worker died part-way through its answer, so the connection carrying the stream is
            // severed rather than closed. Ending the turn rather than the session keeps parity with
            // the attached path.
            writer.Complete();
            output.WriteLine($"  x the worker stopped answering: {failure.Message}");
            return TurnOutcome.Broken;
        }

        writer.Complete();

        return TurnOutcome.Answered(usage);
    }
}
