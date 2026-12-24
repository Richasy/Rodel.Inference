// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.AudioCpp;

/// <summary>audio.cpp payload flavour.</summary>
public enum AudioCppVariant
{
    /// <summary>Portable CPU backend.</summary>
    Cpu = 0,

    /// <summary>NVIDIA CUDA backend.</summary>
    Cuda = 1,

    /// <summary>Vulkan GPU backend (AMD, Intel, and NVIDIA).</summary>
    Vulkan = 2,
}

/// <summary>An installed audio.cpp server payload.</summary>
/// <param name="Variant">Backend flavour.</param>
/// <param name="Release">Pinned upstream release.</param>
/// <param name="Directory">Extracted payload directory.</param>
/// <param name="ServerPath">Absolute path to <c>audiocpp_server.exe</c>.</param>
public sealed record AudioCppPayload(
    AudioCppVariant Variant,
    string Release,
    string Directory,
    string ServerPath);

/// <summary>Acquires and verifies audio.cpp Windows server payloads.</summary>
public sealed class AudioCppPayloadStore
{
    /// <summary>Upstream repository supplying the native worker.</summary>
    public const string Repository = "0xShug0/audio.cpp";

    /// <summary>
    /// Release whose HTTP and model-package contracts this runtime implements.
    /// </summary>
    /// <remarks>
    /// Pinned rather than asking for "latest" on a model load. A server protocol is executable
    /// code, not a catalogue fact; changing it requires the adapter and its byte snapshots to move
    /// together.
    /// </remarks>
    public const string ReleaseTag = "v0.9.9";

    private const string ServerFileName = "audiocpp_server.exe";
    private static readonly string[] CudaRuntimeFiles =
    [
        "ggml-cuda.dll",
        "cudart64_13.dll",
        "cublas64_13.dll",
        "cublasLt64_13.dll",
        "cufft64_12.dll",
    ];

    private readonly ReleaseCatalog _releases;
    private readonly PayloadFetcher _fetcher;
    private readonly string _rootPath;

    /// <summary>Creates a payload store.</summary>
    /// <param name="http">Client used for GitHub release metadata and assets.</param>
    /// <param name="rootPath">Directory where audio.cpp payloads are installed.</param>
    public AudioCppPayloadStore(HttpClient http, string rootPath)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        _releases = new ReleaseCatalog(http, Repository);
        _fetcher = new PayloadFetcher(http);
        _rootPath = Path.GetFullPath(rootPath);
    }

    /// <summary>Candidate payloads for this process, best first.</summary>
    /// <returns>CUDA when NVIDIA's driver is present, then Vulkan when <c>vulkan-1.dll</c> is present, then CPU.</returns>
    public static IReadOnlyList<AudioCppVariant> Candidates()
    {
        if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture is not Architecture.X64)
        {
            return [];
        }

        var candidates = new List<AudioCppVariant>(3);
        if (File.Exists(Path.Combine(Environment.SystemDirectory, "nvcuda.dll")))
        {
            candidates.Add(AudioCppVariant.Cuda);
        }

        if (File.Exists(Path.Combine(Environment.SystemDirectory, "vulkan-1.dll")))
        {
            candidates.Add(AudioCppVariant.Vulkan);
        }

        candidates.Add(AudioCppVariant.Cpu);
        return candidates;
    }

    /// <summary>Returns an installed payload, or null when it is absent or incomplete.</summary>
    /// <param name="variant">Payload flavour.</param>
    public AudioCppPayload? Find(AudioCppVariant variant) =>
        FindAtDirectory(variant, GetInstallDirectory(variant));

    private static AudioCppPayload? FindAtDirectory(AudioCppVariant variant, string directory)
    {
        var server = FindServer(directory);
        var serverDirectory = server is null ? null : Path.GetDirectoryName(server);
        if (server is null
            || variant is AudioCppVariant.Cuda
                && CudaRuntimeFiles.Any(file =>
                    serverDirectory is null || !File.Exists(Path.Combine(serverDirectory, file))))
        {
            return null;
        }

        return new AudioCppPayload(variant, ReleaseTag, directory, server);
    }

    /// <summary>Installs a payload unless it is already complete.</summary>
    /// <param name="variant">Payload flavour.</param>
    /// <param name="progress">Receives download progress.</param>
    /// <param name="cancellationToken">Cancels installation.</param>
    /// <returns>The complete installed payload.</returns>
    public ValueTask<AudioCppPayload> InstallAsync(
        AudioCppVariant variant,
        IProgress<PayloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var primaryAssetName = variant switch
        {
            AudioCppVariant.Cpu => $"audio-{ReleaseTag}-bin-windows-x64-cpu.zip",
            AudioCppVariant.Vulkan => $"audio-{ReleaseTag}-bin-windows-x64-vulkan.zip",
            AudioCppVariant.Cuda => $"audio-{ReleaseTag}-bin-windows-x64-cuda13.3.zip",
            _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, null),
        };
        var runtimeAssetName = variant is AudioCppVariant.Cuda
            ? $"audio-{ReleaseTag}-cudart-windows-x64-cuda13.3.zip"
            : null;

        var directory = GetInstallDirectory(variant);

        return PayloadInstallTransaction.ExecuteAsync(
            directory,
            destination => FindAtDirectory(variant, destination),
            async (context, token) =>
            {
                var release = await _releases.GetByTagAsync(ReleaseTag, token).ConfigureAwait(false);
                var assets = new List<ReleaseAsset>
                {
                    SelectSingle(
                        release,
                        asset => string.Equals(asset.Name, primaryAssetName, StringComparison.OrdinalIgnoreCase),
                        primaryAssetName),
                };
                if (runtimeAssetName is not null)
                {
                    assets.Add(SelectSingle(
                        release,
                        asset => string.Equals(asset.Name, runtimeAssetName, StringComparison.OrdinalIgnoreCase),
                        runtimeAssetName));
                }

                var installed = new List<PayloadAssetRecord>(assets.Count)
                {
                    await context.FetchAndVerifyAsync(_fetcher, assets[0], progress, token).ConfigureAwait(false),
                };

                if (assets.Count > 1)
                {
                    installed.Add(await context
                        .FetchAndVerifyAsync(_fetcher, assets[1], progress, token)
                        .ConfigureAwait(false));
                }

                var stagedServer = FindServer(context.StagingDirectory);
                if (stagedServer is null)
                {
                    throw new InvalidOperationException(
                        $"Payload '{string.Join(" + ", assets.Select(asset => asset.Name))}' verified and "
                        + $"extracted, but contains no {ServerFileName}. "
                        + "Anti-virus software quarantining the unsigned executable is the usual cause; "
                        + "check its quarantine before re-downloading.");
                }

                var stagedServerDirectory = Path.GetDirectoryName(stagedServer);
                if (variant is AudioCppVariant.Cuda
                    && CudaRuntimeFiles.FirstOrDefault(file =>
                        stagedServerDirectory is null
                        || !File.Exists(Path.Combine(stagedServerDirectory, file))) is { } missing)
                {
                    throw new InvalidOperationException(
                        $"The verified audio.cpp CUDA payload is incomplete: '{missing}' is missing.");
                }

                return installed;
            },
            destination => FindAtDirectory(variant, destination)
                ?? throw new InvalidOperationException(
                    $"audio.cpp payload '{variant}' was published but is no longer complete."),
            cancellationToken);
    }

    /// <summary>Directory one payload flavour installs into.</summary>
    public string GetInstallDirectory(AudioCppVariant variant) =>
        Path.Combine(_rootPath, $"audio.cpp-{ReleaseTag}-{variant.ToString().ToLowerInvariant()}");

    private static string? FindServer(string directory)
        => FindFile(directory, ServerFileName);

    private static string? FindFile(string directory, string fileName)
    {
        if (!Directory.Exists(directory))
        {
            return null;
        }

        return Directory
            .EnumerateFiles(directory, fileName, SearchOption.AllDirectories)
            .FirstOrDefault();
    }

    private static ReleaseAsset SelectSingle(
        Release release,
        Func<ReleaseAsset, bool> predicate,
        string description)
    {
        var matches = release.Assets.Where(predicate).ToList();
        return matches.Count switch
        {
            1 => matches[0],
            0 => throw new InvalidOperationException(
                $"audio.cpp {ReleaseTag} publishes no '{description}' asset. "
                + $"Available: {release.DescribeAssets()}"),
            _ => throw new InvalidOperationException(
                $"audio.cpp {ReleaseTag} publishes more than one '{description}' asset: "
                + string.Join(", ", matches.Select(candidate => candidate.Name))),
        };
    }
}
