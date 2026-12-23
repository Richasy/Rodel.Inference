// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.ML.OnnxRuntimeGenAI;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Minimal abstraction over a loaded ONNX Runtime GenAI model/tokenizer so the session loop,
/// pre-generator cancellation, correlation IDs, and token coalescing can be tested headlessly
/// without loading native binaries.
/// </summary>
internal interface IOnnxGenAiSessionEngine
{
    IOnnxGenAiPreparedPrompt Prepare(
        IReadOnlyList<OnnxGenAiChatMessageDto> messages,
        OnnxGenAiSamplingDto? sampling);
}

internal interface IOnnxGenAiPreparedPrompt : IDisposable
{
    int PromptTokens { get; }

    IOnnxGenAiActiveGenerator CreateGenerator();
}

internal interface IOnnxGenAiActiveGenerator : IDisposable
{
    bool IsDone { get; }

    /// <summary>Appends the encoded prompt tokens after the generator is attached for cancellation.</summary>
    void AppendPrompt();

    /// <summary>Advances one token and returns its decoded piece, or null if no token was decoded.</summary>
    string? NextPiece();

    /// <summary>Signals native cancellation on a live generator (never called concurrently with Dispose).</summary>
    void TerminateSession();
}

/// <summary>
/// Serves sequential inference on one loaded ONNX Runtime GenAI model.
/// </summary>
/// <remarks>
/// <para>
/// The reader stays on the calling thread and each request generates on its own task, so a
/// <see cref="OnnxGenAiFrames.Cancel"/> carrying that request's <c>request_id</c> can reach the
/// active operation — both before the native <see cref="Generator"/> is constructed (during
/// templating/tokenization) and while it is producing tokens — without ever cancelling a different
/// subsequent request.
/// </para>
/// <para>
/// <b>Cancellation is <c>terminate_session</c>, set from the reader on the active generator under a
/// per-operation lock — never a concurrent <c>Dispose</c>.</b> The generation task detaches the
/// generator under the same lock before disposing, matching upstream's
/// <c>test/c_api_tests.cpp:936</c>.
/// </para>
/// </remarks>
internal sealed class OnnxGenAiWorkerSession
{
    private readonly Lock _gate = new();
    private readonly IOnnxGenAiSessionEngine _engine;
    private readonly TextReader _input;
    private readonly TextWriter _output;
    private readonly TimeProvider _time;
    private readonly TimeSpan _coalesceWindow;
    private readonly int _maxFrameChars;
    private ActiveInference? _active;

    internal OnnxGenAiWorkerSession(Model model, Tokenizer tokenizer)
        : this(
            new NativeGenAiSessionEngine(model, tokenizer),
            Console.In,
            Console.Out,
            TimeProvider.System,
            OnnxGenAiTokenCoalescer.DefaultWindow,
            OnnxGenAiFrames.MaxFrameLength)
    {
    }

    internal OnnxGenAiWorkerSession(
        IOnnxGenAiSessionEngine engine,
        TextReader input,
        TextWriter output,
        TimeProvider timeProvider,
        TimeSpan coalesceWindow,
        int maxFrameChars)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(timeProvider);

        _engine = engine;
        _input = input;
        _output = output;
        _time = timeProvider;
        _coalesceWindow = coalesceWindow;
        _maxFrameChars = maxFrameChars;
    }

    /// <summary>Reads commands until the input closes, serving one request at a time.</summary>
    /// <returns>Zero — a worker that reached its serve loop shuts down cleanly.</returns>
    public int Serve()
    {
        var reader = new BoundedLineReader(_input, _maxFrameChars);
        Task? generation = null;

        while (true)
        {
            string? line;
            try
            {
                line = reader.ReadLine();
            }
            catch (OnnxGenAiProtocolException failure)
            {
                // Frame boundary exceeded limit: fail loudly and exit cleanly rather than
                // desynchronising the stream.
                EmitFailed(
                    requestId: null,
                    InferenceErrorKind.InvalidRequest,
                    "A worker command frame exceeded the protocol frame limit.",
                    failure.Message);
                CancelAnyActive();
                generation?.Wait();
                return 0;
            }

            if (line is null)
            {
                break;
            }

            OnnxGenAiCommandFrame frame;
            try
            {
                frame = OnnxGenAiProtocol.ReadCommand(line);
            }
            catch (OnnxGenAiProtocolException failure)
            {
                EmitFailed(
                    requestId: null,
                    InferenceErrorKind.InvalidRequest,
                    "A worker command frame was malformed.",
                    failure.Message);
                continue;
            }

            if (OnnxGenAiProtocol.DescribeProtocolMismatch(frame.ProtocolVersion) is { } mismatch)
            {
                EmitFailed(frame.RequestId, InferenceErrorKind.InvalidRequest, mismatch, detail: null);
                continue;
            }

            switch (frame.Type)
            {
                case OnnxGenAiFrames.Infer:
                    // Single-flight: wait for any prior generation to finish draining before
                    // creating the new correlated operation.
                    generation?.Wait();
                    var operation = new ActiveInference(frame.RequestId!);
                    lock (_gate)
                    {
                        _active = operation;
                    }

                    generation = Task.Run(() => RunInference(operation, frame));
                    break;

                case OnnxGenAiFrames.Cancel:
                    CancelById(frame.RequestId!);
                    break;

                case OnnxGenAiFrames.Shutdown:
                    CancelAnyActive();
                    generation?.Wait();
                    return 0;
            }
        }

        // EOF: the parent closed our input. Stop any generation in flight and exit.
        CancelAnyActive();
        generation?.Wait();
        return 0;
    }

    private void RunInference(ActiveInference operation, OnnxGenAiCommandFrame frame)
    {
        try
        {
            if (operation.IsCancelled)
            {
                EmitTerminalCancelled(operation.RequestId, promptTokens: 0, completionTokens: 0, elapsedMs: 0);
                return;
            }

            var messages = frame.Messages ?? [];
            using var prepared = _engine.Prepare(messages, frame.Sampling);
            var promptTokens = prepared.PromptTokens;

            if (operation.IsCancelled)
            {
                EmitTerminalCancelled(operation.RequestId, promptTokens, completionTokens: 0, elapsedMs: 0);
                return;
            }

            var generator = prepared.CreateGenerator();
            if (!operation.TryAttachGenerator(generator))
            {
                // Cancelled before or during generator construction: dispose immediately without
                // starting generation.
                generator.Dispose();
                EmitTerminalCancelled(operation.RequestId, promptTokens, completionTokens: 0, elapsedMs: 0);
                return;
            }

            try
            {
                Generate(operation, generator, frame.Sampling, promptTokens);
            }
            finally
            {
                // Detach under the operation lock BEFORE disposing so a concurrent cancel can never
                // touch a generator that is being disposed.
                operation.DetachGenerator();
                generator.Dispose();
            }
        }
        catch (OnnxRuntimeGenAIException) when (operation.IsCancelled)
        {
            EmitTerminalCancelled(operation.RequestId, promptTokens: 0, completionTokens: 0, elapsedMs: 0);
        }
        catch (OnnxRuntimeGenAIException failure)
        {
            EmitFailed(
                operation.RequestId,
                InferenceErrorKind.Internal,
                "The ONNX Runtime GenAI worker failed to generate.",
                failure.Message.ReplaceLineEndings(" "));
        }
        catch (Exception failure) when (failure is InvalidOperationException or ArgumentException)
        {
            EmitFailed(
                operation.RequestId,
                InferenceErrorKind.Internal,
                "The ONNX Runtime GenAI worker failed to generate.",
                $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}");
        }
        finally
        {
            lock (_gate)
            {
                if (ReferenceEquals(_active, operation))
                {
                    _active = null;
                }
            }
        }
    }

    private void Generate(
        ActiveInference operation,
        IOnnxGenAiActiveGenerator generator,
        OnnxGenAiSamplingDto? sampling,
        int promptTokens)
    {
        var scanner = new StopSequenceScanner(sampling?.Stop);
        var coalescer = new OnnxGenAiTokenCoalescer(
            _time,
            _coalesceWindow,
            OnnxGenAiTokenCoalescer.DefaultMaxBufferedChars,
            text => EmitTextDelta(operation.RequestId, text));

        var maxTokens = sampling?.MaxTokens;
        var completionTokens = 0;
        var reason = InferenceFinishReason.Stop;
        var stopped = false;
        var startedAt = _time.GetTimestamp();

        try
        {
            generator.AppendPrompt();
        }
        catch (OnnxRuntimeGenAIException) when (operation.IsCancelled)
        {
        }

        while (!operation.IsCancelled && !generator.IsDone)
        {
            string? piece;
            try
            {
                piece = generator.NextPiece();
            }
            catch (OnnxRuntimeGenAIException) when (operation.IsCancelled)
            {
                // A terminate_session set mid-token surfaces as the generator refusing to continue.
                // With a cancel outstanding, that is the expected stop, not a failure.
                break;
            }

            if (operation.IsCancelled)
            {
                break;
            }

            if (piece is null)
            {
                continue;
            }

            completionTokens++;

            var (emit, hitStop) = scanner.Add(piece);
            if (emit.Length > 0)
            {
                coalescer.Add(emit);
            }

            if (hitStop)
            {
                stopped = true;
                coalescer.Flush();
                break;
            }

            if (maxTokens is int limit && completionTokens >= limit)
            {
                reason = InferenceFinishReason.Length;
                break;
            }
        }

        var elapsedMs = _time.GetElapsedTime(startedAt).TotalMilliseconds;

        // Generation ended without a full stop match: flush any withheld stop-prefix tail, then
        // flush any coalesced delta burst BEFORE usage/cancel/terminal frames.
        if (!stopped)
        {
            var tail = scanner.Flush();
            if (tail.Length > 0)
            {
                coalescer.Add(tail);
            }
        }

        coalescer.Flush();

        if (operation.IsCancelled)
        {
            reason = InferenceFinishReason.Cancelled;
        }

        var usage = new OnnxGenAiUsageDto
        {
            PromptTokens = promptTokens,
            CompletionTokens = completionTokens,
            CompletionMilliseconds = elapsedMs,
        };

        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Usage,
            RequestId = operation.RequestId,
            Usage = usage,
        });
        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Completed,
            RequestId = operation.RequestId,
            FinishReason = reason.ToString(),
            Usage = usage,
        });
    }

    private void CancelById(string requestId)
    {
        ActiveInference? target;
        lock (_gate)
        {
            target = _active is { } current
                && string.Equals(current.RequestId, requestId, StringComparison.Ordinal)
                ? current
                : null;
        }

        target?.RequestCancel();
    }

    private void CancelAnyActive()
    {
        ActiveInference? target;
        lock (_gate)
        {
            target = _active;
        }

        target?.RequestCancel();
    }

    private void EmitTerminalCancelled(string requestId, int promptTokens, int completionTokens, double elapsedMs)
    {
        var usage = new OnnxGenAiUsageDto
        {
            PromptTokens = promptTokens,
            CompletionTokens = completionTokens,
            CompletionMilliseconds = elapsedMs,
        };

        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Usage,
            RequestId = requestId,
            Usage = usage,
        });
        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Completed,
            RequestId = requestId,
            FinishReason = InferenceFinishReason.Cancelled.ToString(),
            Usage = usage,
        });
    }

    private void EmitTextDelta(string requestId, string text) =>
        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.TextDelta,
            RequestId = requestId,
            Text = text,
        });

    private void EmitFailed(string? requestId, InferenceErrorKind kind, string message, string? detail) =>
        Emit(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Failed,
            RequestId = requestId,
            Error = new OnnxGenAiErrorDto { Kind = kind.ToString(), Message = message, Detail = detail },
        });

    private void Emit(OnnxGenAiResponseFrame frame)
    {
        string serialized;
        try
        {
            serialized = OnnxGenAiProtocol.WriteResponse(frame, _maxFrameChars);
        }
        catch (OnnxGenAiProtocolException)
        {
            serialized = OnnxGenAiProtocol.WriteResponse(
                new OnnxGenAiResponseFrame
                {
                    ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                    Type = OnnxGenAiFrames.Failed,
                    RequestId = frame.RequestId,
                    Error = new OnnxGenAiErrorDto
                    {
                        Kind = InferenceErrorKind.Internal.ToString(),
                        Message = "The ONNX Runtime GenAI worker response exceeded the protocol frame limit.",
                    },
                },
                _maxFrameChars);
        }

        OnnxGenAiWorkerHost.WriteLine(_output, serialized);
    }

    private sealed class ActiveInference(string requestId)
    {
        private readonly Lock _lock = new();
        private IOnnxGenAiActiveGenerator? _generator;
        private bool _cancelled;

        internal string RequestId { get; } = requestId;

        internal bool IsCancelled
        {
            get
            {
                lock (_lock)
                {
                    return _cancelled;
                }
            }
        }

        internal void RequestCancel()
        {
            lock (_lock)
            {
                if (_cancelled)
                {
                    return;
                }

                _cancelled = true;
                _generator?.TerminateSession();
            }
        }

        internal bool TryAttachGenerator(IOnnxGenAiActiveGenerator generator)
        {
            lock (_lock)
            {
                if (_cancelled)
                {
                    return false;
                }

                _generator = generator;
                return true;
            }
        }

        internal void DetachGenerator()
        {
            lock (_lock)
            {
                _generator = null;
            }
        }
    }

    private sealed class NativeGenAiSessionEngine(Model model, Tokenizer tokenizer) : IOnnxGenAiSessionEngine
    {
        private readonly Model _model = model;
        private readonly Tokenizer _tokenizer = tokenizer;

        public IOnnxGenAiPreparedPrompt Prepare(
            IReadOnlyList<OnnxGenAiChatMessageDto> messages,
            OnnxGenAiSamplingDto? sampling)
        {
            var messagesJson = OnnxGenAiProtocol.WriteMessages(messages);

            // Tools empty and add_generation_prompt true, matching the agreed worker contract. The
            // template string is null so the tokenizer uses the model's own chat template.
            var prompt = _tokenizer.ApplyChatTemplate(null, messagesJson, string.Empty, add_generation_prompt: true);
            var input = _tokenizer.Encode(prompt);
            var promptTokens = input.NumSequences > 0 ? input[0].Length : 0;

            try
            {
                var generatorParams = new GeneratorParams(_model);
                try
                {
                    ApplySampling(generatorParams, sampling, promptTokens);
                    return new NativePreparedPrompt(_model, _tokenizer, input, generatorParams, promptTokens);
                }
                catch
                {
                    generatorParams.Dispose();
                    throw;
                }
            }
            catch
            {
                input.Dispose();
                throw;
            }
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
    }

    private sealed class NativePreparedPrompt(
        Model model,
        Tokenizer tokenizer,
        Sequences input,
        GeneratorParams generatorParams,
        int promptTokens) : IOnnxGenAiPreparedPrompt
    {
        private readonly Model _model = model;
        private readonly Tokenizer _tokenizer = tokenizer;
        private readonly Sequences _input = input;
        private readonly GeneratorParams _generatorParams = generatorParams;

        public int PromptTokens { get; } = promptTokens;

        public IOnnxGenAiActiveGenerator CreateGenerator()
        {
            var generator = new Generator(_model, _generatorParams);
            try
            {
                var stream = _tokenizer.CreateStream();
                return new NativeActiveGenerator(generator, stream, _input);
            }
            catch
            {
                generator.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            _generatorParams.Dispose();
            _input.Dispose();
        }
    }

    private sealed class NativeActiveGenerator(
        Generator generator,
        TokenizerStream stream,
        Sequences input) : IOnnxGenAiActiveGenerator
    {
        private readonly Generator _generator = generator;
        private readonly TokenizerStream _stream = stream;
        private readonly Sequences _input = input;

        public bool IsDone => _generator.IsDone();

        public void AppendPrompt() => _generator.AppendTokenSequences(_input);

        public string? NextPiece()
        {
            _generator.GenerateNextToken();
            var sequence = _generator.GetSequence(0);
            return sequence.Length == 0 ? null : _stream.Decode(sequence[^1]);
        }

        public void TerminateSession() => _generator.SetRuntimeOption("terminate_session", "1");

        public void Dispose()
        {
            _stream.Dispose();
            _generator.Dispose();
        }
    }
}
