// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics;
using System.Text;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>What decided which llama.cpp build a worker is launched from.</summary>
public enum BackendOrigin
{
    /// <summary>A directory the user pointed at, holding their own build.</summary>
    LocalBuild,

    /// <summary>A build the user pinned.</summary>
    Pinned,

    /// <summary>The best payload already installed on this machine.</summary>
    Installed,

    /// <summary>The newest upstream build, fetched because nothing was installed.</summary>
    Fetched,
}

/// <summary>A resolved backend, and what decided it.</summary>
/// <param name="Payload">Where the executable is.</param>
/// <param name="Origin">What decided it.</param>
/// <remarks>
/// There is deliberately no human-readable reason here. One existed, was asserted by tests and
/// rendered by nothing: <c>BackendCommand.DescribeSelection</c> already answers "why" for the
/// console, and it does it better, because it names the configuration key rather than paraphrasing
/// it — which is the whole point of ollama
/// <see href="https://github.com/ollama/ollama/issues/14347">#14347</see>, somebody who configured
/// everything correctly with no way to see why it had no effect. Two consistent sources of one fact
/// are worse than one.
/// </remarks>
public sealed record BackendSelection(LlamaCppPayload Payload, BackendOrigin Origin)
{
    /// <summary>Whether the user stated this rather than it being worked out for them.</summary>
    /// <remarks>
    /// A stated selection is never substituted, so this is what separates "could not get the build
    /// you asked for, here is a different one" from "could not get the build you asked for".
    /// </remarks>
    public bool IsExplicit => Origin is BackendOrigin.LocalBuild or BackendOrigin.Pinned;

    /// <inheritdoc />
    public override string ToString() => $"{Payload.Build} ({Origin})";
}

/// <summary>
/// Reads a locally compiled llama.cpp build.
/// </summary>
/// <remarks>
/// <para>
/// A local build is never copied into the payload store, never given a payload record and never
/// reclaimed. It belongs to whoever compiled it; this project only reads it.
/// </para>
/// <para>
/// <b>The build number comes from the executable, not from the directory name.</b> Measured on
/// <c>llama-server --version</c>: exit code 0, ~88 ms, and the two lines
/// <c>version: 10176 (f5b9bd39b)</c> and <c>built with Clang 20.1.8 for Windows x86_64</c> on
/// standard error. Reading it means a directory that was rebuilt reports its new number without
/// anything having to be re-saved, and it means "which build" always holds a build number rather
/// than a placeholder standing in for one.
/// </para>
/// </remarks>
public static class LocalBackendBuild
{
    /// <summary>How long the version probe may take before it is abandoned.</summary>
    private static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(15);

    /// <summary>
    /// Reads the build a local directory holds.
    /// </summary>
    /// <param name="directory">The directory the user pointed at.</param>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The payload, described as a local build.</returns>
    /// <exception cref="DirectoryNotFoundException">The directory does not exist.</exception>
    /// <exception cref="FileNotFoundException">It holds no server executable.</exception>
    /// <exception cref="InvalidOperationException">The executable did not report a version.</exception>
    public static async ValueTask<LlamaCppPayload> ReadAsync(
        string directory,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        var full = Path.GetFullPath(directory);

        // Three distinct findings, because three distinct remedies. Collapsing them into one
        // "failed to start" is the shape of ollama #14258: the answer was in hand and discarded.
        if (!Directory.Exists(full))
        {
            throw new DirectoryNotFoundException(
                $"The llama.cpp build directory '{full}' does not exist. "
                + "Point at the directory holding your compiled "
                + $"{LlamaCppPayloadStore.ServerFileName}, or clear it with: rin backend use --latest");
        }

        var server = LlamaCppPayloadStore.FindServerExecutable(full)
            ?? throw new FileNotFoundException(
                $"The llama.cpp build directory '{full}' holds no {LlamaCppPayloadStore.ServerFileName}. "
                + "A llama.cpp build puts it in the build directory's bin subdirectory.");

        var build = await ReadBuildAsync(server, cancellationToken).ConfigureAwait(false);
        return new LlamaCppPayload(LocalId, build, full, server);
    }

    /// <summary>The identifier a local build carries.</summary>
    /// <remarks>
    /// Not a payload name that could be composed into a release asset name: nothing about a local
    /// build is downloadable, and a value that looked like one would invite an attempt.
    /// </remarks>
    public static LlamaCppPayloadId LocalId { get; } = new("local", string.Empty, "build");

    /// <summary>
    /// Asks an executable which build it is.
    /// </summary>
    /// <param name="serverPath">The server executable.</param>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>The build tag, for example <c>b10176</c>.</returns>
    private static async ValueTask<string> ReadBuildAsync(
        string serverPath,
        CancellationToken cancellationToken)
    {
        const int MaxCapturedChars = 64 * 1024;

        var startInfo = new ProcessStartInfo(serverPath)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = Path.GetDirectoryName(serverPath) ?? string.Empty,
        };
        startInfo.ArgumentList.Add("--version");

        var outputGate = new Lock();
        var captured = new StringBuilder(256);

        void AppendLine(string line)
        {
            lock (outputGate)
            {
                if (captured.Length >= MaxCapturedChars)
                {
                    return;
                }

                var remaining = MaxCapturedChars - captured.Length;
                if (line.Length < remaining)
                {
                    captured.AppendLine(line);
                }
                else
                {
                    captured.Append(line.AsSpan(0, remaining));
                }
            }
        }

        SupervisedChildProcess process;
        try
        {
            process = SupervisedChildProcess.Start(
                startInfo,
                new SupervisedChildProcessOptions
                {
                    DrainStandardOutput = true,
                    DrainStandardError = true,
                    StdoutObserver = AppendLine,
                    StderrObserver = AppendLine,
                });
        }
        catch (Exception failure) when (failure is System.ComponentModel.Win32Exception or IOException)
        {
            throw new InvalidOperationException(
                $"'{serverPath}' could not be started: {failure.Message}", failure);
        }

        await using (process.ConfigureAwait(false))
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(ProbeTimeout);

            try
            {
                await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
                await Task.WhenAll(
                    process.StdoutDrain!.Completion,
                    process.StderrDrain!.Completion).WaitAsync(timeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                await process.DisposeAsync().ConfigureAwait(false);
                throw new InvalidOperationException(
                    $"'{serverPath}' did not report a version within {ProbeTimeout.TotalSeconds:N0}s.");
            }
            catch (OperationCanceledException)
            {
                await process.DisposeAsync().ConfigureAwait(false);
                throw;
            }
        }

        string text;
        lock (outputGate)
        {
            text = captured.ToString();
        }

        return ParseBuild(text)
            ?? throw new InvalidOperationException(
                $"'{serverPath}' did not report a llama.cpp version. "
                + $"It answered: {Summarize(text)}");
    }

    /// <summary>
    /// Reads the build number out of what <c>--version</c> printed.
    /// </summary>
    /// <param name="text">Everything the executable wrote.</param>
    /// <returns>The build tag, or null when the output is not llama.cpp's.</returns>
    /// <remarks>
    /// Upstream prints the number without the <c>b</c> its release tags carry, so the prefix is
    /// added here and the two are directly comparable afterwards.
    /// </remarks>
    public static string? ParseBuild(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        var match = System.Text.RegularExpressions.Regex.Match(
            text,
            @"version:\s*\d+\.\d+\.\d+[^\r\n]*?\(build\s+(?<build>\d{1,12})\b|version:\s*(?<build>\d{1,12})(?=\s|$)",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase,
            TimeSpan.FromSeconds(1));

        return match.Success ? "b" + match.Groups["build"].Value : null;
    }

    /// <summary>Shortens output for an error message, which a caller may log.</summary>
    private static string Summarize(string text)
    {
        var trimmed = text.Trim();
        if (trimmed.Length == 0)
        {
            return "nothing";
        }

        return trimmed.Length <= 200 ? trimmed : trimmed[..200] + "…";
    }
}
