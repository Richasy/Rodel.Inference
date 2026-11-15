// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Finds the standalone ONNX Runtime GenAI worker executable and turns it into a launch target.
/// </summary>
/// <remarks>
/// <para>
/// The worker has to be a separate executable, not a switch on <c>rin.exe</c>, because the process
/// that hosts an <em>Embedded</em> engine is an arbitrary NuGet consumer's application. Relaunching
/// "the current executable" there relaunches the consumer's own program with a hidden switch it
/// knows nothing about (the trap <c>ProbeCommand</c> documents for the framework-dependent case).
/// So the worker ships as <c>rin-onnx-worker</c>, published beside <c>rin.exe</c> and packed under a
/// consumer package's <c>runtimes/&lt;rid&gt;/native/</c>, and this resolves it from the assets on
/// disk rather than from <c>PATH</c> or an installed service.
/// </para>
/// <para>
/// A server that <em>can</em> host the worker itself — <c>rin.exe</c>, whose <c>Program</c> routes
/// the worker switch — may fall back to relaunching itself when the standalone executable is not
/// beside it. An Embedded consumer cannot, so it asks with <c>allowSelfHost</c> false and gets a
/// precise missing-worker error instead of a wrong process.
/// </para>
/// </remarks>
public static class OnnxGenAiWorkerLocator
{
    /// <summary>The base name of the standalone worker executable, without an extension.</summary>
    public const string ExecutableName = "rin-onnx-worker";

    /// <summary>
    /// Resolves a launch target for the standalone worker.
    /// </summary>
    /// <param name="allowSelfHost">
    /// Whether to fall back to relaunching the current executable when the standalone worker is not
    /// found. True only for a host that routes the worker switch itself (the <c>rin</c> executable).
    /// </param>
    /// <returns>The launch target.</returns>
    /// <exception cref="FileNotFoundException">
    /// The standalone worker was not found and self-hosting was not permitted.
    /// </exception>
    public static OnnxGenAiWorkerLaunch Resolve(bool allowSelfHost)
    {
        if (Find() is { } path)
        {
            return new OnnxGenAiWorkerLaunch(path, []);
        }

        if (allowSelfHost)
        {
            return OnnxGenAiWorkerLaunch.ForCurrentExecutable();
        }

        throw new FileNotFoundException(
            $"The ONNX Runtime GenAI worker '{FileName()}' was not found beside this application. "
            + "It ships in the Rodel.Inference package under runtimes/<rid>/native/ and must be "
            + "copied out with the application; it is not resolved from PATH or an installed service.");
    }

    /// <summary>
    /// A launch target for an Embedded consumer, which never self-hosts.
    /// </summary>
    /// <returns>
    /// The located worker when present, or the path it is expected at so that a missing worker fails
    /// at launch naming the file to look for — resolved from package assets, never from PATH.
    /// </returns>
    public static OnnxGenAiWorkerLaunch ResolveConsumerLaunch() =>
        new(Find() ?? Path.Combine(AppContext.BaseDirectory, FileName()), []);

    /// <summary>
    /// Finds the standalone worker executable among the deterministic locations it is deployed to.
    /// </summary>
    /// <returns>The full path, or null when it is not present.</returns>
    public static string? Find() => FindIn([.. CandidateDirectories()]);

    /// <summary>Finds the worker among a given set of directories, for testability.</summary>
    /// <param name="directories">The directories to search, in order.</param>
    /// <returns>The full path, or null when it is not present.</returns>
    internal static string? FindIn(IReadOnlyList<string> directories)
    {
        ArgumentNullException.ThrowIfNull(directories);

        foreach (var directory in directories)
        {
            var candidate = Path.Combine(directory, FileName());
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static IEnumerable<string> CandidateDirectories()
    {
        // Beside the application (a published server, or a consumer that copied the worker out of
        // the package), and under the standard per-RID native asset path a NuGet package lays down.
        var baseDirectory = AppContext.BaseDirectory;
        yield return baseDirectory;
        yield return Path.Combine(baseDirectory, "runtimes", RuntimeIdentifier(), "native");

        if (Path.GetDirectoryName(Environment.ProcessPath) is { Length: > 0 } processDirectory
            && !string.Equals(processDirectory, baseDirectory.TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase))
        {
            yield return processDirectory;
        }
    }

    private static string FileName() =>
        OperatingSystem.IsWindows() ? ExecutableName + ".exe" : ExecutableName;

    /// <summary>The platform executable file name, for testability.</summary>
    internal static string ExecutableFileName => FileName();

    private static string RuntimeIdentifier()
    {
        var os = OperatingSystem.IsWindows() ? "win"
            : OperatingSystem.IsMacOS() ? "osx"
            : "linux";

        var architecture = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            Architecture.X86 => "x86",
            _ => "x64",
        };

        return $"{os}-{architecture}";
    }
}
