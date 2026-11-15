// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.ML.OnnxRuntimeGenAI;
using System.Diagnostics;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Serves sequential inference on one loaded ONNX Runtime GenAI model.
/// </summary>
/// <remarks>
/// <para>
/// The reader stays on the calling thread and each request generates on its own task, so a
/// <see cref="OnnxGenAiFrames.Cancel"/> can reach the active generator while it is producing tokens.
/// Single-flight is the parent's guarantee, but the session still never runs two generations at once.
/// </para>
/// <para>
/// <b>Cancellation is <c>terminate_session</c>, set from the reader on the active generator under a
/// lock — never a concurrent <c>Dispose</c>.</b> The generation task clears the active reference
/// under the same lock before disposing, so a cancel can only ever touch a live generator. This
/// matches upstream's <c>test/c_api_tests.cpp:936</c>.
/// </para>
/// </remarks>
internal sealed class OnnxGenAiWorkerSession(Model model, Tokenizer tokenizer)
{
    private readonly Lock _gate = new();
    private readonly Model _model = model;
    private readonly Tokenizer _tokenizer = tokenizer;
    private Generator? _active;
    private bool _cancelRequested;

    /// <summary>Reads commands until the input closes, serving one request at a time.</summary>
    /// <returns>Zero — a worker that reached its serve loop shuts down cleanly.</returns>
    public int Serve()
    {
        Task? generation = null;
        string? line;

        while ((line = Console.In.ReadLine()) is not null)
        {
            OnnxGenAiCommandFrame frame;
            try
            {
                frame = OnnxGenAiProtocol.ReadCommand(line);
            }
            catch (OnnxGenAiProtocolException failure)
            {
                EmitFailed(InferenceErrorKind.InvalidRequest, "A worker command frame was malformed.", failure.Message);
                continue;
            }

            switch (frame.Type)
            {
                case OnnxGenAiFrames.Infer:
                    // Single-flight: the parent serialises, but if a previous generation has not
                    // finished draining, wait for it rather than overlap.
                    generation?.Wait();
                    generation = Task.Run(() => RunInference(frame));
                    break;

                case OnnxGenAiFrames.Cancel:
                    Terminate();
                    break;

                case OnnxGenAiFrames.Shutdown:
                    Terminate();
                    generation?.Wait();
                    return 0;

                default:
                    EmitFailed(
                        InferenceErrorKind.InvalidRequest,
                        $"Unknown worker command '{frame.Type}'.",
                        null);
                    break;
            }
        }

        // EOF: the parent closed our input. Stop any generation in flight and exit.
        Terminate();
        generation?.Wait();
        return 0;
    }

    private void RunInference(OnnxGenAiCommandFrame frame)
    {
        lock (_gate)
        {
            _cancelRequested = false;
        }

        try
        {
            var messages = frame.Messages ?? [];
            var prompt = BuildPrompt(messages);

            using var input = _tokenizer.Encode(prompt);
            var promptTokens = input.NumSequences > 0 ? input[0].Length : 0;

            using var generatorParams = new GeneratorParams(_model);
            ApplySampling(generatorParams, frame.Sampling, promptTokens);

            var generator = new Generator(_model, generatorParams);
            lock (_gate)
            {
                _active = generator;
            }

            try
            {
                Generate(generator, input, frame.Sampling, promptTokens);
            }
            finally
            {
                lock (_gate)
                {
                    _active = null;
                }

                // Dispose only after the reference is cleared under the lock, so a concurrent cancel
                // can never reach a generator that is being disposed.
                generator.Dispose();
            }
        }
        catch (OnnxRuntimeGenAIException failure)
        {
            EmitFailed(InferenceErrorKind.Internal, "The ONNX Runtime GenAI worker failed to generate.", failure.Message.ReplaceLineEndings(" "));
        }
        catch (Exception failure) when (failure is InvalidOperationException or ArgumentException)
        {
            EmitFailed(InferenceErrorKind.Internal, "The ONNX Runtime GenAI worker failed to generate.", $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}");
        }
    }

    private void Generate(
        Generator generator,
        Sequences input,
        OnnxGenAiSamplingDto? sampling,
        int promptTokens)
    {
        generator.AppendTokenSequences(input);
        using var stream = _tokenizer.CreateStream();

        var scanner = new StopSequenceScanner(sampling?.Stop);
        var maxTokens = sampling?.MaxTokens;
        var completionTokens = 0;
        var reason = InferenceFinishReason.Stop;
        var stopped = false;
        var watch = Stopwatch.StartNew();

        while (!generator.IsDone())
        {
            try
            {
                generator.GenerateNextToken();
            }
            catch (OnnxRuntimeGenAIException) when (IsCancelled())
            {
                // A terminate_session set mid-token surfaces as the generator refusing to continue.
                // With a cancel outstanding, that is the expected stop, not a failure.
                break;
            }

            if (IsCancelled())
            {
                break;
            }

            var sequence = generator.GetSequence(0);
            if (sequence.Length == 0)
            {
                continue;
            }

            var piece = stream.Decode(sequence[^1]);
            completionTokens++;

            var (emit, hitStop) = scanner.Add(piece);
            if (emit.Length > 0)
            {
                EmitTextDelta(emit);
            }

            if (hitStop)
            {
                stopped = true;
                break;
            }

            if (maxTokens is int limit && completionTokens >= limit)
            {
                reason = InferenceFinishReason.Length;
                break;
            }
        }

        watch.Stop();

        // Generation ended without a full stop match: whatever was withheld as a possible stop prefix
        // turned out to be ordinary output and must be emitted. A matched stop discards its remainder.
        if (!stopped)
        {
            var tail = scanner.Flush();
            if (tail.Length > 0)
            {
                EmitTextDelta(tail);
            }
        }

        if (IsCancelled())
        {
            reason = InferenceFinishReason.Cancelled;
        }

        var usage = new OnnxGenAiUsageDto
        {
            PromptTokens = promptTokens,
            CompletionTokens = completionTokens,
            CompletionMilliseconds = watch.Elapsed.TotalMilliseconds,
        };

        Emit(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.Usage, Usage = usage });
        Emit(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.Completed,
            FinishReason = reason.ToString(),
            Usage = usage,
        });
    }

    private string BuildPrompt(IReadOnlyList<OnnxGenAiChatMessageDto> messages)
    {
        var messagesJson = OnnxGenAiProtocol.WriteMessages(messages);

        // Tools empty and add_generation_prompt true, matching the agreed worker contract. The
        // template string is null so the tokenizer uses the model's own chat template. A model with
        // no chat template cannot template a conversation, and that is an explicit request failure —
        // silently concatenating the raw message text would send the model a prompt in a shape it
        // was never trained on and pass off the plausible-but-wrong result as an answer.
        return _tokenizer.ApplyChatTemplate(null, messagesJson, string.Empty, add_generation_prompt: true);
    }

    private static void ApplySampling(GeneratorParams generatorParams, OnnxGenAiSamplingDto? sampling, int promptTokens)
    {
        if (sampling is null)
        {
            return;
        }

        var doSample = false;

        if (sampling.Temperature is { } temperature)
        {
            generatorParams.SetSearchOption("temperature", temperature);
            doSample = doSample || temperature > 0;
        }

        if (sampling.TopP is { } topP)
        {
            generatorParams.SetSearchOption("top_p", topP);
            doSample = true;
        }

        if (sampling.TopK is { } topK)
        {
            generatorParams.SetSearchOption("top_k", topK);
            doSample = true;
        }

        if (sampling.RepeatPenalty is { } penalty)
        {
            generatorParams.SetSearchOption("repetition_penalty", penalty);
        }

        if (sampling.Seed is { } seed)
        {
            generatorParams.SetSearchOption("random_seed", seed);
        }

        if (sampling.MaxTokens is > 0)
        {
            // GenAI's max_length is the total sequence length, prompt included.
            generatorParams.SetSearchOption("max_length", promptTokens + sampling.MaxTokens.Value);
        }

        if (doSample)
        {
            generatorParams.SetSearchOption("do_sample", true);
        }
    }

    private void Terminate()
    {
        lock (_gate)
        {
            if (_active is { } generator)
            {
                _cancelRequested = true;

                // Set on the live generator under the lock. The generation task clears _active under
                // the same lock before disposing, so this can never race a Dispose.
                generator.SetRuntimeOption("terminate_session", "1");
            }
        }
    }

    private bool IsCancelled()
    {
        lock (_gate)
        {
            return _cancelRequested;
        }
    }

    private static void EmitTextDelta(string text) =>
        Emit(new OnnxGenAiResponseFrame { Type = OnnxGenAiFrames.TextDelta, Text = text });

    private static void EmitFailed(InferenceErrorKind kind, string message, string? detail) =>
        Emit(new OnnxGenAiResponseFrame
        {
            Type = OnnxGenAiFrames.Failed,
            Error = new OnnxGenAiErrorDto { Kind = kind.ToString(), Message = message, Detail = detail },
        });

    private static void Emit(OnnxGenAiResponseFrame frame) =>
        OnnxGenAiWorkerHost.WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(frame));
}
