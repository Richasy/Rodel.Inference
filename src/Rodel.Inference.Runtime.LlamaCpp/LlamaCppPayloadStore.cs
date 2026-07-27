using System.IO.Compression;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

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
/// What was installed, and what it was checked against.
/// </summary>
/// <remarks>
/// Written beside the payload because verification that leaves no trace cannot be observed, and a
/// security check nobody can see is one that can silently stop happening. <c>rin doctor</c> reads
/// this back, so "the backend was verified" is a fact on screen rather than a claim in a document.
/// </remarks>
public sealed class LlamaCppPayloadRecord
{
    /// <summary>The release asset that was installed.</summary>
    [JsonPropertyName("asset")]
    public string? Asset { get; set; }

    /// <summary>The digest the release API published, and the archive was checked against.</summary>
    [JsonPropertyName("digest")]
    public string? Digest { get; set; }

    /// <summary>The archive's size in bytes.</summary>
    [JsonPropertyName("size_bytes")]
    public long SizeBytes { get; set; }

    /// <summary>When it was installed.</summary>
    [JsonPropertyName("installed_at")]
    public DateTimeOffset InstalledAt { get; set; }
}

internal sealed class GitHubReleaseDto
{
    [JsonPropertyName("tag_name")]
    public string? TagName { get; set; }

    [JsonPropertyName("assets")]
    public List<GitHubAssetDto>? Assets { get; set; }
}

internal sealed class GitHubAssetDto
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("browser_download_url")]
    public string? BrowserDownloadUrl { get; set; }

    [JsonPropertyName("size")]
    public long Size { get; set; }

    /// <summary>
    /// The content digest GitHub publishes for the asset, as <c>sha256:…</c>.
    /// </summary>
    /// <remarks>
    /// This is the whole basis for verifying a payload. It is served by the release API rather than
    /// by the CDN the archive comes from, which is what makes it a second channel and not merely a
    /// hash the attacker would also control. Measured on <c>ggml-org/llama.cpp</c>: populated on
    /// every asset checked, including releases four months old.
    /// </remarks>
    [JsonPropertyName("digest")]
    public string? Digest { get; set; }
}

[JsonSerializable(typeof(GitHubReleaseDto))]
[JsonSerializable(typeof(LlamaCppPayloadRecord))]
internal sealed partial class ReleaseJsonContext : JsonSerializerContext;

/// <summary>
/// Acquires llama.cpp release payloads and finds the server executable inside them.
/// </summary>
/// <remarks>
/// Payloads are installed under a directory named for the build and variant, so several can coexist
/// and a machine can fall back from an accelerated build to CPU without re-downloading.
/// </remarks>
public sealed class LlamaCppPayloadStore
{
    private const string ReleasesEndpoint = "https://api.github.com/repos/ggml-org/llama.cpp/releases";

    /// <summary>The file recording what a payload was verified against.</summary>
    /// <remarks>
    /// Prefixed so it cannot collide with anything upstream ships inside an archive.
    /// </remarks>
    private const string RecordFileName = "rin-payload.json";

    private readonly HttpClient _http;
    private readonly string _rootPath;

    /// <summary>Creates a payload store.</summary>
    /// <param name="http">Client used for downloads. Must send a user agent; GitHub requires one.</param>
    /// <param name="rootPath">Directory payloads are installed under.</param>
    public LlamaCppPayloadStore(HttpClient http, string rootPath)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        _http = http;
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
        var release = await GetReleaseAsync("latest", cancellationToken).ConfigureAwait(false);
        return release.TagName
            ?? throw new InvalidOperationException("The llama.cpp release feed returned no tag name.");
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

        var release = await GetReleaseAsync($"tags/{build}", cancellationToken).ConfigureAwait(false);
        var assetName = id.ToAssetName(build);

        var asset = release.Assets?.FirstOrDefault(a =>
            string.Equals(a.Name, assetName, StringComparison.OrdinalIgnoreCase))
            ?? throw new InvalidOperationException(
                $"Release {build} publishes no asset named '{assetName}'. "
                + $"Available: {string.Join(", ", release.Assets?.Select(a => a.Name) ?? [])}");

        var directory = GetInstallDirectory(id, build);
        var staging = directory + ".partial";

        if (Directory.Exists(staging))
        {
            Directory.Delete(staging, recursive: true);
        }

        Directory.CreateDirectory(staging);

        var archive = Path.Combine(staging, assetName);

        var (actualDigest, actualSize) = await DownloadAsync(
            new Uri(asset.BrowserDownloadUrl!),
            archive,
            progress,
            cancellationToken).ConfigureAwait(false);

        var check = PayloadVerification.Check(asset.Digest, asset.Size, actualDigest, actualSize);
        if (!check.Verified)
        {
            // The archive goes with it. Leaving a rejected download on disk invites a later run, or
            // a person, to treat it as a cache.
            Directory.Delete(staging, recursive: true);

            throw new InvalidDataException(
                $"Refusing to install '{assetName}': {check.Explanation}. "
                + Remedy(check.Outcome));
        }

        Extract(archive, staging);
        File.Delete(archive);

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

        await WriteRecordAsync(directory, asset, actualDigest, cancellationToken).ConfigureAwait(false);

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
    /// What to try, given why the archive was refused.
    /// </summary>
    /// <param name="outcome">Why it was refused.</param>
    /// <returns>The remedy, as a sentence.</returns>
    /// <remarks>
    /// Separated from the finding because the two failures have opposite remedies, and telling
    /// somebody behind a rewriting proxy to download it again is the whole of ollama
    /// <a href="https://github.com/ollama/ollama/issues/941">#941</a>.
    /// </remarks>
    private static string Remedy(PayloadIntegrity outcome) => outcome switch
    {
        PayloadIntegrity.ShortTransfer => "The connection dropped; running the same command again starts a fresh download and usually succeeds.",
        PayloadIntegrity.DigestMismatch => "The bytes arrived complete and altered, so retrying over the same route is unlikely to help. "
            + "Anti-virus software rewriting or quarantining the archive, or a proxy that inspects downloads, is the usual cause.",
        PayloadIntegrity.NoDigest => "This build cannot be verified; pick another build.",
        _ => "Report this: a release asset carrying an unrecognised digest is an upstream change, not a local fault.",
    };

    /// <summary>Records what was installed, beside what was installed.</summary>
    /// <param name="directory">The payload directory.</param>
    /// <param name="asset">The release asset it came from.</param>
    /// <param name="digest">The digest the archive was verified against.</param>
    /// <param name="cancellationToken">Cancels the write.</param>
    private static async ValueTask WriteRecordAsync(
        string directory,
        GitHubAssetDto asset,
        string digest,
        CancellationToken cancellationToken)
    {
        try
        {
            var file = new FileStream(
                Path.Combine(directory, RecordFileName),
                FileMode.Create,
                FileAccess.Write,
                FileShare.None);

            await using (file.ConfigureAwait(false))
            {
                await JsonSerializer.SerializeAsync(
                    file,
                    new LlamaCppPayloadRecord
                    {
                        Asset = asset.Name,
                        Digest = PayloadVerification.Normalize(digest),
                        SizeBytes = asset.Size,
                        InstalledAt = DateTimeOffset.UtcNow,
                    },
                    ReleaseJsonContext.Default.LlamaCppPayloadRecord,
                    cancellationToken).ConfigureAwait(false);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // The payload is installed and verified either way. Being unable to leave a note about
            // it is a reporting gap, not a reason to discard a download that just succeeded.
        }
    }

    /// <summary>
    /// Reads what a payload was verified against, if the record survives.
    /// </summary>
    /// <param name="directory">The payload directory.</param>
    /// <returns>The record, or null when there is none.</returns>
    /// <remarks>
    /// Absent for a payload installed before verification existed, and absent if the file was
    /// removed. Both mean "cannot say", which is reported as itself rather than as "unverified" —
    /// the same distinction the service makes between an empty accelerator list and a missing one.
    /// </remarks>
    public static LlamaCppPayloadRecord? ReadRecord(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        var path = Path.Combine(directory, RecordFileName);
        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            using var file = File.OpenRead(path);
            return JsonSerializer.Deserialize(file, ReleaseJsonContext.Default.LlamaCppPayloadRecord);
        }
        catch (Exception failure) when (failure is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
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

    private static void Extract(string archivePath, string destination)
    {
        if (archivePath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            ZipFile.ExtractToDirectory(archivePath, destination, overwriteFiles: true);
            return;
        }

        using var file = File.OpenRead(archivePath);
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        System.Formats.Tar.TarFile.ExtractToDirectory(gzip, destination, overwriteFiles: true);
    }

    private async ValueTask<GitHubReleaseDto> GetReleaseAsync(string selector, CancellationToken cancellationToken)
    {
        using var response = await _http
            .GetAsync(new Uri($"{ReleasesEndpoint}/{selector}"), cancellationToken)
            .ConfigureAwait(false);

        response.EnsureSuccessStatusCode();

        return await response.Content
            .ReadFromJsonAsync(ReleaseJsonContext.Default.GitHubReleaseDto, cancellationToken)
            .ConfigureAwait(false)
            ?? throw new InvalidOperationException("The llama.cpp release feed returned no content.");
    }

    /// <summary>
    /// Fetches the archive, hashing it as it is written.
    /// </summary>
    /// <param name="uri">Where to fetch from.</param>
    /// <param name="destination">Where to write it.</param>
    /// <param name="progress">Receives byte counts.</param>
    /// <param name="cancellationToken">Cancels the transfer.</param>
    /// <returns>The digest of what was written, and how many bytes there were.</returns>
    /// <remarks>
    /// Hashed on the way past rather than by reading the file again afterwards. A CUDA payload is
    /// several hundred megabytes, and a second full pass over it after the transfer reports one
    /// hundred per cent and then appears to hang — which is the shape of ollama
    /// <a href="https://github.com/ollama/ollama/issues/1736">#1736</a>, 83 reactions on a download
    /// that "slows to a crawl at 99%".
    /// </remarks>
    private async ValueTask<(string Digest, long Size)> DownloadAsync(
        Uri uri,
        string destination,
        IProgress<long>? progress,
        CancellationToken cancellationToken)
    {
        using var response = await _http
            .GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        response.EnsureSuccessStatusCode();

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        await using var source = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using var file = new FileStream(destination, FileMode.Create, FileAccess.Write, FileShare.None);

        var buffer = new byte[1024 * 1024];
        long completed = 0;

        int read;
        while ((read = await source.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            await file.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
            hash.AppendData(buffer, 0, read);
            completed += read;
            progress?.Report(completed);
        }

        return ("sha256:" + Convert.ToHexStringLower(hash.GetCurrentHash()), completed);
    }
}
