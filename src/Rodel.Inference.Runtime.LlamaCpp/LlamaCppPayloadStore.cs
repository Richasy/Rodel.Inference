using Rodel.Inference.Payloads;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>Where a resolved llama.cpp payload lives on disk.</summary>
/// <param name="Id">Which payload this is.</param>
/// <param name="Build">The upstream build it came from.</param>
/// <param name="Directory">The directory it was extracted into.</param>
/// <param name="ServerPath">Absolute path to the <c>llama-server</c> executable.</param>
public sealed record LlamaCppPayload(
    LlamaCppPayloadId Id,
    string Build,
    string Directory,
    string ServerPath);

/// <summary>
/// Acquires llama.cpp release payloads and finds the server executable inside them.
/// </summary>
/// <remarks>
/// Payloads are installed under a directory named for the build and variant, so several can coexist
/// and a machine can fall back from an accelerated build to CPU without re-downloading.
/// </remarks>
public sealed class LlamaCppPayloadStore
{
    private const string Repository = "ggml-org/llama.cpp";

    private readonly ReleaseCatalog _releases;
    private readonly PayloadFetcher _fetcher;
    private readonly string _rootPath;

    /// <summary>Creates a payload store.</summary>
    /// <param name="http">Client used for downloads. Must send a user agent; GitHub requires one.</param>
    /// <param name="rootPath">Directory payloads are installed under.</param>
    public LlamaCppPayloadStore(HttpClient http, string rootPath)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        _releases = new ReleaseCatalog(http, Repository);
        _fetcher = new PayloadFetcher(http);
        _rootPath = Path.GetFullPath(rootPath);
    }

    /// <summary>The name of the server executable on this platform.</summary>
    public static string ServerFileName => OperatingSystem.IsWindows() ? "llama-server.exe" : "llama-server";

    /// <summary>Resolves the directory a payload installs into.</summary>
    /// <param name="id">Which payload.</param>
    /// <param name="build">Upstream build tag.</param>
    /// <returns>The absolute directory path.</returns>
    public string GetInstallDirectory(LlamaCppPayloadId id, string build) =>
        Path.Combine(_rootPath, $"{build}-{id}");

    /// <summary>
    /// Finds an already-installed payload.
    /// </summary>
    /// <param name="id">Which payload.</param>
    /// <param name="build">Upstream build tag.</param>
    /// <returns>The payload, or null when it is not installed.</returns>
    public LlamaCppPayload? Find(LlamaCppPayloadId id, string build)
    {
        var directory = GetInstallDirectory(id, build);
        var server = FindServerExecutable(directory);
        return server is null ? null : new LlamaCppPayload(id, build, directory, server);
    }

    /// <summary>
    /// Finds the first payload from a preference list that is already installed.
    /// </summary>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="build">Upstream build tag.</param>
    /// <returns>The best installed payload, or null when none is.</returns>
    public LlamaCppPayload? FindBest(IEnumerable<LlamaCppPayloadId> candidates, string build)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        foreach (var candidate in candidates)
        {
            if (Find(candidate, build) is { } payload)
            {
                return payload;
            }
        }

        return null;
    }

    /// <summary>
    /// Finds every installed payload matching the candidates, in preference order.
    /// </summary>
    /// <remarks>
    /// A single best answer is not enough once a payload can be installed and still be blind. A
    /// CUDA payload loads on any machine with an NVIDIA driver and enumerates nothing when that
    /// driver is older than the CUDA version it was built for, so the caller has to be able to try
    /// the next one. See <see cref="LlamaCppRuntime.ProbeHardwareAsync"/>.
    /// </remarks>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="build">Upstream build tag, or null to accept whichever build is installed.</param>
    /// <returns>Installed payloads, best first. Empty when none is installed.</returns>
    public IReadOnlyList<LlamaCppPayload> FindAllInstalled(
        IEnumerable<LlamaCppPayloadId> candidates,
        string? build)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        var found = new List<LlamaCppPayload>();
        foreach (var candidate in candidates)
        {
            if (FindBestInstalled([candidate], build) is { } payload)
            {
                found.Add(payload);
            }
        }

        return found;
    }

    /// <summary>
    /// Finds the best installed payload, at any build when none is pinned.
    /// </summary>
    /// <param name="candidates">Candidate payloads, best first.</param>
    /// <param name="build">Upstream build tag, or null to accept whichever build is installed.</param>
    /// <returns>The best installed payload, or null when none is.</returns>
    /// <remarks>
    /// Hardware probing has to work before anything has been downloaded and without reaching the
    /// network to learn what the newest build is called, so an unpinned probe accepts a payload that
    /// is already on disk. Preference order still comes first: an installed CUDA payload beats an
    /// installed CPU one even if the CPU one is newer.
    /// </remarks>
    public LlamaCppPayload? FindBestInstalled(IEnumerable<LlamaCppPayloadId> candidates, string? build)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        if (build is not null)
        {
            return FindBest(candidates, build);
        }

        if (!Directory.Exists(_rootPath))
        {
            return null;
        }

        // Ordered by build number, not by name. Upstream tags are `b` plus a decimal, so a string
        // comparison puts b9999 above b10000 and would keep selecting a stale payload forever.
        var installed = Directory.EnumerateDirectories(_rootPath)
            .Select(path => Path.GetFileName(path) ?? string.Empty)
            .Select(name => (Name: name, Build: ParseBuildNumber(name)))
            .Where(entry => entry.Build > 0)
            .OrderByDescending(entry => entry.Build)
            .ToList();

        foreach (var candidate in candidates)
        {
            var suffix = "-" + candidate.ToString();
            foreach (var (name, _) in installed)
            {
                if (name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                    && Find(candidate, name[..^suffix.Length]) is { } payload)
                {
                    return payload;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Reads the build number out of an install directory name such as <c>b10107-win-cpu-x64</c>.
    /// </summary>
    /// <param name="directoryName">The directory name.</param>
    /// <returns>The build number, or zero when the name is not an install directory.</returns>
    private static long ParseBuildNumber(string directoryName)
    {
        if (directoryName.Length < 2 || directoryName[0] is not ('b' or 'B'))
        {
            return 0;
        }

        var end = 1;
        while (end < directoryName.Length && char.IsAsciiDigit(directoryName[end]))
        {
            end++;
        }

        return end > 1 && long.TryParse(
            directoryName.AsSpan(1, end - 1),
            System.Globalization.CultureInfo.InvariantCulture,
            out var number)
            ? number
            : 0;
    }

    /// <summary>
    /// Reads the newest upstream build tag.
    /// </summary>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The build tag, for example <c>b10107</c>.</returns>
    public async ValueTask<string> GetLatestBuildAsync(CancellationToken cancellationToken = default)
    {
        var release = await _releases.GetLatestAsync(cancellationToken).ConfigureAwait(false);
        return release.Tag;
    }

    /// <summary>
    /// Installs a payload, unless it is already present.
    /// </summary>
    /// <param name="id">Which payload.</param>
    /// <param name="build">Upstream build tag.</param>
    /// <param name="progress">Receives extraction and download progress.</param>
    /// <param name="cancellationToken">Cancels the installation.</param>
    /// <returns>The installed payload.</returns>
    /// <exception cref="InvalidOperationException">The release publishes no matching asset.</exception>
    /// <exception cref="InvalidDataException">The archive is not what the release published.</exception>
    /// <remarks>
    /// Nothing is extracted until the archive has been checked. The order is deliberate: the file
    /// this installs is a native executable that the daemon then runs, so an archive that failed
    /// verification must never reach a directory that anything later treats as installed.
    /// </remarks>
    public async ValueTask<LlamaCppPayload> InstallAsync(
        LlamaCppPayloadId id,
        string build,
        IProgress<long>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(build);

        if (Find(id, build) is { } existing)
        {
            return existing;
        }

        var release = await _releases.GetByTagAsync(build, cancellationToken).ConfigureAwait(false);
        var assetName = id.ToAssetName(build);

        var asset = release.Find(assetName)
            ?? throw new InvalidOperationException(
                $"Release {build} publishes no asset named '{assetName}'. "
                + $"Available: {release.DescribeAssets()}");

        var directory = GetInstallDirectory(id, build);
        var staging = directory + ".partial";

        if (Directory.Exists(staging))
        {
            Directory.Delete(staging, recursive: true);
        }

        Directory.CreateDirectory(staging);

        PayloadAssetRecord installed;
        try
        {
            installed = await _fetcher
                .InstallAsync(asset, staging, progress, cancellationToken)
                .ConfigureAwait(false);
        }
        catch
        {
            // The archive goes with it. Leaving a rejected download on disk invites a later run, or
            // a person, to treat it as a cache.
            Directory.Delete(staging, recursive: true);
            throw;
        }

        // Extraction happens under a staging name and is renamed once complete, so an interrupted
        // install can never be mistaken for a usable payload by the next run.
        if (Directory.Exists(directory))
        {
            Directory.Delete(directory, recursive: true);
        }

        Directory.Move(staging, directory);

        var server = FindServerExecutable(directory)
            ?? throw new InvalidOperationException(
                $"Payload '{assetName}' verified and extracted, but contains no {ServerFileName}. "
                + "Anti-virus software quarantining the extracted binary is the usual cause; "
                + "check its quarantine before re-downloading.");

        await PayloadRecord.WriteAsync(directory, [installed], cancellationToken).ConfigureAwait(false);

        if (!OperatingSystem.IsWindows())
        {
            // Archive entries do not always carry the execute bit through extraction.
            File.SetUnixFileMode(
                server,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute
                | UnixFileMode.GroupRead | UnixFileMode.GroupExecute
                | UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
        }

        return new LlamaCppPayload(id, build, directory, server);
    }

    /// <summary>
    /// Locates the server executable inside an installed payload.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <returns>The executable path, or null when it is absent.</returns>
    /// <remarks>
    /// Archives place binaries at the root on some platforms and under <c>build/bin/</c> on others,
    /// so the whole tree is searched rather than a fixed relative path being assumed.
    /// </remarks>
    public static string? FindServerExecutable(string directory)
    {
        if (!Directory.Exists(directory))
        {
            return null;
        }

        var direct = Path.Combine(directory, ServerFileName);
        if (File.Exists(direct))
        {
            return direct;
        }

        return Directory
            .EnumerateFiles(directory, ServerFileName, SearchOption.AllDirectories)
            .FirstOrDefault();
    }
}
