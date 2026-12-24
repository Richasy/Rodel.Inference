// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The parent side of the ONNX Runtime GenAI worker: sends commands and reads frames over stdio.
/// </summary>
/// <remarks>
/// Abstracted so the whole control path can be tested with a scripted double rather than a real
/// process — a worker that streams tokens, one that ends mid-answer, one that ignores a cancel — none
/// of which needs CUDA or a model.
/// </remarks>
internal interface IOnnxGenAiWorkerChannel : IAsyncDisposable
{
    /// <summary>Whether the worker process is still running.</summary>
    bool HasExited { get; }

    /// <summary>Host memory the worker occupies, or zero when it cannot be read.</summary>
    ulong ResidentBytes { get; }

    /// <summary>Sends one command frame, terminated by a newline.</summary>
    ValueTask SendAsync(string line, CancellationToken cancellationToken);

    /// <summary>Reads one response frame, or null at end of stream.</summary>
    ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken);

    /// <summary>Terminates the worker process tree and awaits exit (idempotent and non-cancellable).</summary>
    Task TerminateAndWaitAsync();
}

/// <summary>An <see cref="IOnnxGenAiWorkerChannel"/> over a <see cref="SupervisedChildProcess"/>.</summary>
internal sealed class OnnxGenAiProcessChannel(
    SupervisedChildProcess process,
    BoundedLineReader stdoutReader) : IOnnxGenAiWorkerChannel
{
    private readonly SupervisedChildProcess _process = process;
    private readonly BoundedLineReader _stdoutReader = stdoutReader;

    public bool HasExited => _process.HasExited;

    public ulong ResidentBytes => _process.ResidentBytes;

    public async ValueTask SendAsync(string line, CancellationToken cancellationToken)
    {
        var stdin = _process.StandardInput
            ?? throw new InvalidOperationException("Worker standard input stream is not available.");
        await stdin.WriteLineAsync(line.AsMemory(), cancellationToken).ConfigureAwait(false);
        await stdin.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    public ValueTask<string?> ReadFrameAsync(CancellationToken cancellationToken) =>
        _stdoutReader.ReadLineAsync(cancellationToken);

    public Task TerminateAndWaitAsync() => _process.TerminateAndWaitAsync();

    public ValueTask DisposeAsync() => _process.DisposeAsync();
}
