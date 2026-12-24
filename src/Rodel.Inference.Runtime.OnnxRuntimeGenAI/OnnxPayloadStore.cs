// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Where a resolved ONNX Runtime payload lives on disk.</summary>
/// <param name="Id">Which payload this is.</param>
/// <param name="Version">The upstream version it came from.</param>
/// <param name="Directory">The directory it was extracted into.</param>
/// <param name="NativeDirectory">The directory holding the native libraries.</param>
public sealed record OnnxPayload(
    OnnxPayloadId Id,
    string Version,
    string Directory,
    string NativeDirectory);

/// <summary>
/// Acquires ONNX Runtime release payloads and finds the native libraries inside them.
/// </summary>
/// <remarks>
/// <para>
/// Payloads are installed under a directory named for the version and variant, so several can
/// coexist and a machine can move between them without re-downloading — the same arrangement the
/// llama.cpp backend uses, and for the same reason.
/// </para>
/// <para>
/// Fetching, verification and the installation record all come from the shared payload layer.
/// Nothing about integrity is decided here: a verification that differs between two backends is a
/// verification one of them gets wrong.
/// </para>
/// </remarks>
public sealed class OnnxPayloadStore
{
    private const string Repository = "microsoft/onnxruntime";

    /// <summary>The native library the payload exists to provide.</summary>
    public const string RuntimeLibraryName = "onnxruntime.dll";

    private readonly ReleaseCatalog _releases;
    private readonly PayloadFetcher _fetcher;
    private readonly string _rootPath;

    /// <summary>Creates a payload store.</summary>
    /// <param name="http">Client used for downloads. Must send a user agent; GitHub requires one.</param>
    /// <param name="rootPath">Directory payloads are installed under.</param>
    public OnnxPayloadStore(HttpClient http, string rootPath)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        _releases = new ReleaseCatalog(http, Repository);
        _fetcher = new PayloadFetcher(http);
        _rootPath = Path.GetFullPath(rootPath);
    }

    /// <summary>Resolves the directory a payload installs into.</summary>
    /// <param name="id">Which payload.</param>
    /// <param name="version">Upstream version.</param>
    /// <returns>The absolute directory path.</returns>
    public string GetInstallDirectory(OnnxPayloadId id, string version) =>
        Path.Combine(_rootPath, $"onnxruntime-{version}-{id}");

    /// <summary>
    /// Finds an already-installed payload.
    /// </summary>
    /// <param name="id">Which payload.</param>
    /// <param name="version">Upstream version.</param>
    /// <returns>The payload, or null when it is not installed.</returns>
    public OnnxPayload? Find(OnnxPayloadId id, string version) =>
        FindAtDirectory(id, version, GetInstallDirectory(id, version));

    private static OnnxPayload? FindAtDirectory(OnnxPayloadId id, string version, string directory)
    {
        var native = FindNativeDirectory(directory);
        return native is null ? null : new OnnxPayload(id, version, directory, native);
    }

    /// <summary>
    /// Finds the best installed payload, at any version when none is pinned.
    /// </summary>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="version">Upstream version, or null to accept whichever is installed.</param>
    /// <returns>The best installed payload, or null when none is.</returns>
    /// <remarks>
    /// Probing has to work before anything has been downloaded and without reaching the network to
    /// learn what the newest version is called, so an unpinned search accepts a payload already on
    /// disk. Versions are ordered by their components rather than as strings, because ONNX Runtime
    /// will reach 1.100.0 and a string comparison would then keep selecting 1.99.
    /// </remarks>
    public OnnxPayload? FindBestInstalled(IEnumerable<OnnxPayloadId> candidates, string? version)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        if (version is not null)
        {
            foreach (var candidate in candidates)
            {
                if (Find(candidate, version) is { } pinned)
                {
                    return pinned;
                }
            }

            return null;
        }

        if (!Directory.Exists(_rootPath))
        {
            return null;
        }

        var installed = Directory.EnumerateDirectories(_rootPath)
            .Select(path => Path.GetFileName(path) ?? string.Empty)
            .Select(name => (Name: name, Version: ParseVersion(name)))
            .Where(entry => entry.Version is not null)
            .OrderByDescending(entry => entry.Version)
            .ToList();

        foreach (var candidate in candidates)
        {
            var suffix = "-" + candidate.ToString();
            foreach (var (name, parsed) in installed)
            {
                if (name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                    && Find(candidate, parsed!.ToString()) is { } payload)
                {
                    return payload;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Reads the newest upstream version.
    /// </summary>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The version, for example <c>1.28.0</c>.</returns>
    /// <remarks>
    /// Upstream tags releases as <c>v1.28.0</c> while naming assets <c>…-1.28.0.zip</c>, so the
    /// leading <c>v</c> is stripped here rather than at every call site.
    /// </remarks>
    public async ValueTask<string> GetLatestVersionAsync(CancellationToken cancellationToken = default)
    {
        var release = await _releases.GetLatestAsync(cancellationToken).ConfigureAwait(false);
        return release.Tag.TrimStart('v', 'V');
    }

    /// <summary>
    /// Installs a payload, unless it is already present.
    /// </summary>
    /// <param name="id">Which payload.</param>
    /// <param name="version">Upstream version.</param>
    /// <param name="progress">Receives download progress.</param>
    /// <param name="cancellationToken">Cancels the installation.</param>
    /// <returns>The installed payload.</returns>
    /// <exception cref="InvalidOperationException">The release publishes no matching asset.</exception>
    /// <exception cref="InvalidDataException">The archive is not what the release published.</exception>
    public ValueTask<OnnxPayload> InstallAsync(
        OnnxPayloadId id,
        string version,
        IProgress<PayloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(version);

        var directory = GetInstallDirectory(id, version);
        var assetName = id.ToAssetName(version);

        return PayloadInstallTransaction.ExecuteAsync(
            directory,
            destination => FindAtDirectory(id, version, destination),
            async (context, token) =>
            {
                var release = await _releases.GetByTagAsync("v" + version, token).ConfigureAwait(false);
                var asset = release.Find(assetName)
                    ?? throw new InvalidOperationException(
                        $"ONNX Runtime {version} publishes no asset named '{assetName}'. "
                        + $"Available: {release.DescribeAssets()}");

                var installed = await context
                    .FetchAndVerifyAsync(_fetcher, asset, progress, token)
                    .ConfigureAwait(false);

                // Validate completeness inside staging before publishing so an archive missing its
                // runtime DLL is never committed or left behind at the install path.
                if (FindNativeDirectory(context.StagingDirectory) is null)
                {
                    throw new InvalidOperationException(
                        $"Payload '{assetName}' verified and extracted, but contains no {RuntimeLibraryName}. "
                        + "Anti-virus software quarantining the extracted library is the usual cause; "
                        + "check its quarantine before re-downloading.");
                }

                return [installed];
            },
            destination => FindAtDirectory(id, version, destination)
                ?? throw new InvalidOperationException(
                    $"Payload '{assetName}' was published but no longer contains {RuntimeLibraryName}, "
                    + "which indicates the library was removed between validation and publish."),
            cancellationToken);
    }

    /// <summary>
    /// Locates the directory holding the native libraries inside an installed payload.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <returns>The directory, or null when the library is absent.</returns>
    /// <remarks>
    /// Upstream's archive nests everything under a versioned folder and puts the libraries in
    /// <c>lib/</c>, so the whole tree is searched rather than a fixed relative path being assumed —
    /// a layout that has changed upstream before and would otherwise fail as "not installed".
    /// </remarks>
    public static string? FindNativeDirectory(string directory)
    {
        if (!Directory.Exists(directory))
        {
            return null;
        }

        var found = Directory
            .EnumerateFiles(directory, RuntimeLibraryName, SearchOption.AllDirectories)
            .FirstOrDefault();

        return found is null ? null : Path.GetDirectoryName(found);
    }

    /// <summary>
    /// Reads the version out of an install directory name such as <c>onnxruntime-1.28.0-win-x64</c>.
    /// </summary>
    /// <param name="directoryName">The directory name.</param>
    /// <returns>The version, or null when the name is not an install directory.</returns>
    private static Version? ParseVersion(string directoryName)
    {
        const string Prefix = "onnxruntime-";
        if (!directoryName.StartsWith(Prefix, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        var rest = directoryName.AsSpan(Prefix.Length);
        var end = rest.IndexOf("-win-", StringComparison.OrdinalIgnoreCase);

        return end > 0 && Version.TryParse(rest[..end], out var version) ? version : null;
    }
}
