// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
    private readonly HttpClient _http;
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
        _http = http;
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

    /// <summary>An installed payload and what it occupies.</summary>
    /// <param name="Payload">The payload.</param>
    /// <param name="SizeBytes">What its directory holds.</param>
    public sealed record InstalledPayload(LlamaCppPayload Payload, long SizeBytes);

    /// <summary>
    /// Lists every payload installed under the root, newest build first, without measuring directory
    /// sizes on disk.
    /// </summary>
    internal IReadOnlyList<LlamaCppPayload> ListInstalledPayloads()
    {
        if (!Directory.Exists(_rootPath))
        {
            return [];
        }

        var found = new List<(long Build, LlamaCppPayload Payload)>();

        foreach (var directory in Directory.EnumerateDirectories(_rootPath))
        {
            var name = Path.GetFileName(directory);
            var build = ParseBuildNumber(name);
            if (build == 0 || FindServerExecutable(directory) is not { } server)
            {
                continue;
            }

            // The name is `<build>-<id>`, and the identifier is whatever follows the first hyphen.
            // Parsed back rather than reconstructed, so a payload this build does not know how to
            // compose a name for still appears in the inventory.
            var separator = name.IndexOf('-', StringComparison.Ordinal);
            var id = separator < 0 ? string.Empty : name[(separator + 1)..];

            found.Add((
                build,
                new LlamaCppPayload(ParseId(id), name[..Math.Max(separator, 0)], directory, server)));
        }

        return [.. found.OrderByDescending(entry => entry.Build).Select(entry => entry.Payload)];
    }

    /// <summary>
    /// Lists distinct payload identifiers installed under the root without walking file sizes.
    /// </summary>
    internal IReadOnlyList<LlamaCppPayloadId> ListInstalledIds()
    {
        if (!Directory.Exists(_rootPath))
        {
            return [];
        }

        var ids = new HashSet<LlamaCppPayloadId>();
        var ordered = new List<LlamaCppPayloadId>();

        foreach (var payload in ListInstalledPayloads())
        {
            if (ids.Add(payload.Id))
            {
                ordered.Add(payload.Id);
            }
        }

        return ordered;
    }

    /// <summary>
    /// Lists every payload installed under the root, newest build first.
    /// </summary>
    /// <remarks>
    /// Unlike <see cref="FindAllInstalled"/> this is not filtered by what this machine could run:
    /// an inventory exists to show what is taking up space, including a payload for hardware that
    /// has since been removed. Nothing here reclaims anything — LM Studio
    /// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089">#2089</see> is
    /// somebody asking for exactly this list and being unable to see it.
    /// </remarks>
    /// <returns>The installed payloads, newest build first.</returns>
    public IReadOnlyList<InstalledPayload> ListInstalled() =>
        [.. ListInstalledPayloads().Select(payload => new InstalledPayload(payload, MeasureDirectory(payload.Directory)))];

    /// <summary>Reads a rendered payload identifier back into its parts.</summary>
    /// <param name="id">The rendered identifier, for example <c>win-cuda-13.3-x64</c>.</param>
    /// <returns>The identifier.</returns>
    private static LlamaCppPayloadId ParseId(string id)
    {
        var parts = id.Split('-');
        return parts.Length switch
        {
            0 => new LlamaCppPayloadId(string.Empty, string.Empty, string.Empty),
            1 => new LlamaCppPayloadId(parts[0], string.Empty, string.Empty),
            2 => new LlamaCppPayloadId(parts[0], string.Empty, parts[1]),
            _ => new LlamaCppPayloadId(parts[0], string.Join('-', parts[1..^1]), parts[^1]),
        };
    }

    /// <summary>Adds up what a directory holds.</summary>
    private static long MeasureDirectory(string directory)
    {
        try
        {
            return new DirectoryInfo(directory)
                .EnumerateFiles("*", SearchOption.AllDirectories)
                .Sum(file => file.Length);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }

    /// <summary>
    /// Removes an installed payload.
    /// </summary>
    /// <param name="directory">The payload directory, as reported by <see cref="ListInstalled"/>.</param>
    /// <returns>Whether anything was removed.</returns>
    /// <remarks>
    /// Explicit only. Keeping an old build is the entire reason several can coexist — every
    /// upstream regression that had to be waited out was survived by running the previous build
    /// (ollama <see href="https://github.com/ollama/ollama/issues/13529">#13529</see>,
    /// <see href="https://github.com/ollama/ollama/issues/11299">#11299</see>) — so a rule that
    /// deleted old builds automatically would delete exactly what this arrangement is for.
    /// </remarks>
    public bool Remove(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        var full = Path.GetFullPath(directory);

        // Confined to the payload root. The directory name reaches this from a command line, and a
        // path that escapes the root is the traversal the model store already refuses.
        if (!full.StartsWith(_rootPath + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
            || !Directory.Exists(full))
        {
            return false;
        }

        Directory.Delete(full, recursive: true);
        return true;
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
        var release = await GetLatestReleaseAsync(cancellationToken).ConfigureAwait(false);
        return release.Tag;
    }

    /// <summary>
    /// Reads the newest upstream release, with the assets it publishes.
    /// </summary>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The release.</returns>
    /// <remarks>
    /// The asset list is how a caller learns which variants exist. It was previously reachable only
    /// from the message raised when a wanted asset was absent, so the one list that answers "what
    /// may I ask for" could only be seen by asking for the wrong thing.
    /// </remarks>
    public async ValueTask<Release> GetLatestReleaseAsync(CancellationToken cancellationToken = default)
    {
        var release = await _releases.GetLatestAsync(cancellationToken).ConfigureAwait(false);
        if (release.Find("nightly-tag.txt") is not { } marker)
        {
            return release;
        }

        using var response = await _http.GetAsync(marker.Url, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        await response.Content.LoadIntoBufferAsync(128, cancellationToken).ConfigureAwait(false);
        var tag = (await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)).Trim();
        if (tag.Length is < 2 or > 20 || tag[0] != 'b' || tag.AsSpan(1).ContainsAnyExceptInRange('0', '9'))
        {
            throw new InvalidDataException("The upstream release's nightly-tag.txt does not name a valid llama.cpp build.");
        }

        return await _releases.GetByTagAsync(tag, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Reads the assets of an explicitly selected binary build.</summary>
    internal ValueTask<Release> ReadReleaseAsync(string build, CancellationToken cancellationToken) =>
        _releases.GetByTagAsync(build, cancellationToken);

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
    public ValueTask<LlamaCppPayload> InstallAsync(
        LlamaCppPayloadId id,
        string build,
        IProgress<PayloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(build);

        var directory = GetInstallDirectory(id, build);
        var assetName = id.ToAssetName(build);

        return PayloadInstallTransaction.ExecuteAsync(
            directory,
            tryFindInstalled: dir => FindInDirectory(id, build, dir),
            stageAndValidateAsync: async (context, ct) =>
            {
                var release = await _releases.GetByTagAsync(build, ct).ConfigureAwait(false);
                var asset = release.Find(assetName)
                    ?? throw new InvalidOperationException(
                        $"Release {build} publishes no asset named '{assetName}'. "
                        + $"Available: {release.DescribeAssets()}");

                var installed = new List<PayloadAssetRecord>
                {
                    await context.FetchAndVerifyAsync(_fetcher, asset, progress, ct).ConfigureAwait(false),
                };

                var stagedServer = FindServerExecutable(context.StagingDirectory)
                    ?? throw new InvalidOperationException($"Payload '{assetName}' contains no {ServerFileName}.");

                if (!OperatingSystem.IsWindows())
                {
                    // Archive entries do not always carry the execute bit through extraction.
                    File.SetUnixFileMode(
                        stagedServer,
                        UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute
                        | UnixFileMode.GroupRead | UnixFileMode.GroupExecute
                        | UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
                }

                var companion = release.Find("cudart-" + assetName)
                    ?? release.Find("cudart-" + assetName.Replace("llama-" + build + "-", "llama-", StringComparison.Ordinal));
                if (id.Backend.StartsWith("cuda-", StringComparison.Ordinal) && companion is not null)
                {
                    const string CompanionSubdir = ".cudart-stage";
                    installed.Add(await context
                        .FetchAndVerifyAsync(_fetcher, companion, CompanionSubdir, progress, ct)
                        .ConfigureAwait(false));
                    var companionStage = Path.Combine(context.StagingDirectory, CompanionSubdir);
                    FlattenCompanionInto(companionStage, Path.GetDirectoryName(stagedServer)!);
                    PayloadStaging.Discard(companionStage);
                }

                return installed;
            },
            resolveInstalled: dir =>
            {
                var server = FindServerExecutable(dir)
                    ?? throw new InvalidOperationException(
                        $"Payload '{assetName}' verified and extracted, but contains no {ServerFileName}. "
                        + "Anti-virus software quarantining the extracted binary is the usual cause; "
                        + "check its quarantine before re-downloading.");

                return new LlamaCppPayload(id, build, dir, server);
            },
            cancellationToken);
    }

    private static LlamaCppPayload? FindInDirectory(LlamaCppPayloadId id, string build, string directory)
    {
        var server = FindServerExecutable(directory);
        return server is null ? null : new LlamaCppPayload(id, build, directory, server);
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

    /// <summary>
    /// Moves companion runtime files beside <c>llama-server</c>, stripping a single wrapper directory
    /// when an archive packs one (as Linux <c>cudart-*.tar.gz</c> releases do while binaries search
    /// <c>$ORIGIN</c>).
    /// </summary>
    private static void FlattenCompanionInto(string sourceDirectory, string targetDirectory)
    {
        var source = sourceDirectory;
        while (Directory.GetFiles(source).Length == 0)
        {
            var subdirectories = Directory.GetDirectories(source);
            if (subdirectories.Length != 1)
            {
                break;
            }

            source = subdirectories[0];
        }

        MoveDirectoryContents(source, targetDirectory);
    }

    private static void MoveDirectoryContents(string sourceDirectory, string targetDirectory)
    {
        Directory.CreateDirectory(targetDirectory);

        foreach (var file in Directory.GetFiles(sourceDirectory))
        {
            var destination = Path.Combine(targetDirectory, Path.GetFileName(file));
            File.Move(file, destination, overwrite: true);
        }

        foreach (var directory in Directory.GetDirectories(sourceDirectory))
        {
            MoveDirectoryContents(directory, Path.Combine(targetDirectory, Path.GetFileName(directory)));
        }
    }
}
