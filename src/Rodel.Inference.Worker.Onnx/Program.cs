// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Worker.Onnx;

/// <summary>
/// The standalone ONNX Runtime GenAI worker. It does exactly one thing — run
/// <see cref="OnnxGenAiWorkerHost.Run"/> when handed the hidden worker switch — and nothing else.
/// </summary>
/// <remarks>
/// No command line, no help, no product surface. The native generation library is loaded only
/// inside <see cref="OnnxGenAiWorkerHost.Run"/>, and only when the worker switch is the first
/// argument, so starting this executable with anything else loads no native code and refuses.
/// </remarks>
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args is [var first, ..] && first == OnnxGenAiWorkerHost.WorkerArgument)
        {
            return OnnxGenAiWorkerHost.Run(args);
        }

        // Not a user-facing tool: it is the child process the ONNX backend supervises. Anything but
        // the worker switch is a mistake, and it loads nothing rather than doing something.
        Console.Error.WriteLine(
            "rin-onnx-worker is an internal worker process for the Rodel.Inference ONNX backend and "
            + "takes no commands.");
        return 64;
    }
}
