// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// How the ONNX Runtime GenAI backend launches its worker process.
/// </summary>
/// <remarks>
/// <para>
/// <b>Explicit, because there is more than one shape and there will be more.</b> In PR A the Server
/// self-hosts the worker — the same executable relaunched with a hidden switch — which is enough for
/// manual validation. A later packaged Embedded worker (a separate distributable) would be a
/// different launch target supplied here, without the runtime hard-coding "relaunch myself". So the
/// runtime never composes a launch line itself; it is given one.
/// </para>
/// <para>
/// A launch is a <see cref="FileName"/> and an <see cref="ArgumentPrefix"/> that comes before the
/// worker's own arguments. For a framework-dependent run the file is the shared <c>dotnet</c> host
/// and the prefix is the managed assembly; published as NativeAOT the file is the application binary
/// and the prefix is empty. Getting this wrong fails only outside the published layout, which is
/// exactly where nobody looks — the same trap <c>ProbeCommand</c> documents.
/// </para>
/// </remarks>
/// <param name="FileName">The executable to start.</param>
/// <param name="ArgumentPrefix">Arguments prepended before the worker's own arguments.</param>
public sealed record OnnxGenAiWorkerLaunch(string FileName, IReadOnlyList<string> ArgumentPrefix)
{
    /// <summary>
    /// Resolves a launch that relaunches the current executable as the worker.
    /// </summary>
    /// <returns>The launch target.</returns>
    /// <exception cref="InvalidOperationException">This process could not locate its own executable.</exception>
    public static OnnxGenAiWorkerLaunch ForCurrentExecutable() =>
        Resolve(Environment.ProcessPath, Environment.GetCommandLineArgs());

    /// <summary>
    /// Resolves a launch from a process path and command line, so the framework-dependent versus
    /// NativeAOT decision can be asserted without a real process.
    /// </summary>
    /// <param name="processPath">The current process path.</param>
    /// <param name="commandLineArgs">The current process command line, argument zero first.</param>
    /// <returns>The launch target.</returns>
    /// <exception cref="InvalidOperationException"><paramref name="processPath"/> is null or empty.</exception>
    internal static OnnxGenAiWorkerLaunch Resolve(string? processPath, string[] commandLineArgs)
    {
        ArgumentNullException.ThrowIfNull(commandLineArgs);

        if (processPath is not { Length: > 0 })
        {
            throw new InvalidOperationException(
                "This process could not locate its own executable, so no worker could be launched.");
        }

        // Relaunching "this executable" is not always relaunching this file. Framework-dependent -
        // every development and test run - the process path is the shared dotnet host, and it must
        // be handed the managed assembly before the worker switch or it looks for a command named
        // "--onnx-genai-worker". Published as NativeAOT the process path is the application binary
        // and the assembly must not be passed.
        return IsSharedHost(processPath) && commandLineArgs is [{ Length: > 0 } assembly, ..]
            ? new OnnxGenAiWorkerLaunch(processPath, [assembly])
            : new OnnxGenAiWorkerLaunch(processPath, []);
    }

    private static bool IsSharedHost(string executable) =>
        Path.GetFileNameWithoutExtension(executable).Equals("dotnet", StringComparison.OrdinalIgnoreCase);
}
