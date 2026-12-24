// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Core;

internal enum MaterializedPresentation
{
    AlreadyPresent = 0,
    Linked = 1,
    Copied = 2,
}

internal readonly record struct PresentationFile(string TargetPath, string BlobPath, string CanonicalDigest);

internal sealed record PresentationStamp
{
    [JsonPropertyName("schemaVersion")]
    public int SchemaVersion { get; init; } = 1;

    [JsonPropertyName("identity")]
    public required string Identity { get; init; }

    [JsonPropertyName("files")]
    public required IReadOnlyList<PresentationFileStamp> Files { get; init; }
}

internal sealed record PresentationFileStamp(
    [property: JsonPropertyName("relativePath")] string RelativePath,
    [property: JsonPropertyName("blobDigest")] string BlobDigest,
    [property: JsonPropertyName("length")] long Length,
    [property: JsonPropertyName("lastWriteUtcTicks")] long LastWriteUtcTicks,
    [property: JsonPropertyName("blobLength")] long BlobLength,
    [property: JsonPropertyName("blobLastWriteUtcTicks")] long BlobLastWriteUtcTicks);

[JsonSerializable(typeof(PresentationStamp))]
internal sealed partial class PresentationStampJsonContext : JsonSerializerContext;

/// <summary>
/// Shared hard-link / copy presentation engine unifying <see cref="ModelDirectory"/> and
/// <see cref="SplitModel"/>, including verified legacy presentation lookup and controlled
/// rematerialization from existing blobs.
/// </summary>
internal static partial class ArtifactMaterializer
{
    private const int CompareBufferSize = 64 * 1024;
    private const int MaxCachedStamps = 256;
    private const string StampSuffix = ".verified.json";

    private static readonly Lock StampCacheSync = new();
    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    private static readonly Dictionary<string, PresentationStamp> VerifiedStampCache = new(PathComparer);

    internal static IReadOnlyList<MaterializedPresentation> MaterializeDirectory(
        ModelStoreLayout layout,
        BlobStore blobs,
        ModelManifest manifest,
        Func<string, string, bool>? tryLink = null)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        if (!manifest.IsDirectory)
        {
            throw new ArgumentException("The manifest is not a directory-shaped model.", nameof(manifest));
        }

        var directory = ModelDirectory.GetDirectory(layout, manifest);
        var entries = BuildDirectoryEntries(directory, blobs, manifest);
        var identity = ComputePresentationIdentity(manifest);
        return Materialize(directory, identity, entries, "in the model directory", tryLink);
    }

    internal static IReadOnlyList<MaterializedPresentation> MaterializeSplit(
        ModelStoreLayout layout,
        BlobStore blobs,
        ModelManifest manifest,
        Func<string, string, bool>? tryLink = null)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        if (manifest.ModelLayers.Count <= 1)
        {
            return [];
        }

        var directory = SplitModel.GetDirectory(layout, manifest);
        var entries = BuildSplitEntries(directory, blobs, manifest);
        var identity = ComputePresentationIdentity(manifest);
        return Materialize(directory, identity, entries, "beside its sibling shards", tryLink);
    }

    internal static string ResolveForLoad(
        ModelStoreLayout layout,
        BlobStore blobs,
        ModelManifest manifest,
        Func<string, string, bool>? tryLink = null)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(blobs);
        ArgumentNullException.ThrowIfNull(manifest);

        var expectedIdentity = ComputePresentationIdentity(manifest);
        string canonicalDirectory;
        string? legacyDirectory;
        IReadOnlyList<PresentationFile> canonicalEntries;
        IReadOnlyList<PresentationFile>? legacyEntries = null;
        string contextPhrase;

        if (manifest.IsDirectory)
        {
            canonicalDirectory = ModelDirectory.GetDirectory(layout, manifest);
            canonicalEntries = BuildDirectoryEntries(canonicalDirectory, blobs, manifest);
            legacyDirectory = ModelDirectory.GetLegacyDirectory(layout, manifest);
            if (!string.Equals(legacyDirectory, canonicalDirectory, StringComparison.OrdinalIgnoreCase))
            {
                legacyEntries = BuildDirectoryEntries(legacyDirectory, blobs, manifest);
            }

            contextPhrase = "in the model directory";
        }
        else
        {
            canonicalDirectory = SplitModel.GetDirectory(layout, manifest);
            canonicalEntries = BuildSplitEntries(canonicalDirectory, blobs, manifest);
            legacyDirectory = ArtifactIdentity.GetLegacySplitDirectory(layout, manifest);
            if (legacyDirectory is not null
                && !string.Equals(legacyDirectory, canonicalDirectory, StringComparison.OrdinalIgnoreCase))
            {
                legacyEntries = BuildSplitEntries(legacyDirectory, blobs, manifest);
            }

            contextPhrase = "beside its sibling shards";
        }

        if (Directory.Exists(canonicalDirectory)
            && VerifyOrMigratePresentation(canonicalDirectory, expectedIdentity, canonicalEntries))
        {
            return canonicalDirectory;
        }

        if (legacyDirectory is not null
            && legacyEntries is not null
            && Directory.Exists(legacyDirectory)
            && VerifyOrMigratePresentation(legacyDirectory, expectedIdentity, legacyEntries))
        {
            return legacyDirectory;
        }

        try
        {
            _ = Materialize(canonicalDirectory, expectedIdentity, canonicalEntries, contextPhrase, tryLink);
            return canonicalDirectory;
        }
        catch (Exception error) when (error is UnauthorizedAccessException or IOException)
        {
            throw new ModelLoadException(
                new InferenceError(
                    InferenceErrorKind.ModelLoadFailed,
                    $"The presentation directory for '{manifest.Repository}' is missing or outdated at '{canonicalDirectory}' "
                    + $"and could not be materialized from existing blobs ({error.Message}). "
                    + "Ensure the account has write access to the model store, or run 'rin pull' with write access to rematerialize it."),
                error);
        }
    }

    internal static string GetStampPath(string directory) =>
        Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory)) + StampSuffix;

    internal static void DeletePresentation(string directory)
    {
        var fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        InvalidateCachedStamp(fullDirectory);

        var stampPath = fullDirectory + StampSuffix;
        if (File.Exists(stampPath))
        {
            File.Delete(stampPath);
        }

        if (Directory.Exists(fullDirectory))
        {
            Directory.Delete(fullDirectory, recursive: true);
        }
    }

    internal static void SweepOrphanedStamps(string root, HashSet<string> livePresentations)
    {
        if (!Directory.Exists(root))
        {
            return;
        }

        foreach (var stampPath in Directory.EnumerateFiles(root, "*" + StampSuffix))
        {
            var fullStamp = Path.GetFullPath(stampPath);
            var correspondingDirectory = fullStamp[..^StampSuffix.Length];
            if (!livePresentations.Contains(correspondingDirectory))
            {
                InvalidateCachedStamp(correspondingDirectory);
                try
                {
                    File.Delete(fullStamp);
                }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException)
                {
                    // Best-effort cleanup of orphaned verification metadata.
                }
            }
        }
    }

    internal static IReadOnlyList<PresentationFile> BuildDirectoryEntries(
        string directory,
        BlobStore blobs,
        ModelManifest manifest)
    {
        var entries = new List<PresentationFile>(manifest.Layers.Count);
        foreach (var layer in manifest.Layers)
        {
            var relative = ModelDirectory.RelativePath(manifest.PresentationRoot, layer.Path);
            var target = ResolveTarget(directory, relative);
            var blob = blobs.GetPath(layer.Digest);
            entries.Add(new PresentationFile(target, blob, ArtifactIdentity.NormalizeDigest(layer.Digest)));
        }

        return entries;
    }

    internal static IReadOnlyList<PresentationFile> BuildSplitEntries(
        string directory,
        BlobStore blobs,
        ModelManifest manifest)
    {
        var shards = manifest.ModelLayers;
        var entries = new List<PresentationFile>(shards.Count);
        foreach (var layer in shards)
        {
            var fileName = Path.GetFileName(layer.Path);
            var target = ResolveTarget(directory, fileName);
            var blob = blobs.GetPath(layer.Digest);
            entries.Add(new PresentationFile(target, blob, ArtifactIdentity.NormalizeDigest(layer.Digest)));
        }

        return entries;
    }

    internal static IReadOnlyList<MaterializedPresentation> Materialize(
        string directory,
        string expectedIdentity,
        IReadOnlyList<PresentationFile> files,
        string contextPhrase,
        Func<string, string, bool>? tryLink = null)
    {
        if (Directory.Exists(directory) && VerifyPresentationFast(directory, expectedIdentity, files))
        {
            var unchanged = new MaterializedPresentation[files.Count];
            Array.Fill(unchanged, MaterializedPresentation.AlreadyPresent);
            return unchanged;
        }

        Directory.CreateDirectory(directory);

        var linker = tryLink ?? TryCreateHardLink;
        var results = new List<MaterializedPresentation>(files.Count);

        foreach (var entry in files)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(entry.TargetPath)!);

            if (File.Exists(entry.TargetPath))
            {
                if (VerifyFileMatchesBlob(entry.TargetPath, entry.BlobPath))
                {
                    results.Add(MaterializedPresentation.AlreadyPresent);
                    continue;
                }

                File.Delete(entry.TargetPath);
            }

            results.Add(Present(entry.BlobPath, entry.TargetPath, contextPhrase, linker));
        }

        RecordVerifiedStamp(directory, expectedIdentity, files);
        return results;
    }

    /// <summary>
    /// Validates an existing presentation directory against its persisted or cached
    /// <see cref="PresentationStamp"/> without opening model/blob contents or writing to disk.
    /// </summary>
    internal static bool TryValidateStampReadOnly(
        string directory,
        ModelManifest manifest,
        IReadOnlyList<PresentationFile> entries)
    {
        ArgumentNullException.ThrowIfNull(directory);
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(entries);

        return VerifyPresentationFast(directory, ComputePresentationIdentity(manifest), entries);
    }

    internal static bool VerifyPresentation(IReadOnlyList<PresentationFile> files)
    {
        foreach (var entry in files)
        {
            if (!VerifyFileMatchesBlob(entry.TargetPath, entry.BlobPath))
            {
                return false;
            }
        }

        return true;
    }

    internal static bool VerifyFileMatchesBlob(string targetPath, string blobPath)
    {
        if (!File.Exists(targetPath) || !File.Exists(blobPath))
        {
            return false;
        }

        try
        {
            using var target = new FileStream(targetPath, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            using var blob = new FileStream(blobPath, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);

            if (target.Length != blob.Length)
            {
                return false;
            }

            // On NTFS/ReFS, hard-linked presentations share the exact volume serial and file index
            // with the immutable CAS blob, so identity is proved in O(1) without reading gigabytes.
            if (OperatingSystem.IsWindows() && AreSameWindowsFile(target.SafeFileHandle, blob.SafeFileHandle))
            {
                return true;
            }

            return StreamsEqual(target, blob);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static string ComputePresentationIdentity(ModelManifest manifest) =>
        manifest.IsDirectory
            ? "dir:" + manifest.ModelDigest
            : "split:" + ArtifactIdentity.ComputeSplitPresentationIdentity(manifest);

    private static bool VerifyOrMigratePresentation(
        string directory,
        string expectedIdentity,
        IReadOnlyList<PresentationFile> entries)
    {
        if (VerifyPresentationFast(directory, expectedIdentity, entries))
        {
            return true;
        }

        if (!VerifyPresentation(entries))
        {
            return false;
        }

        RecordVerifiedStamp(directory, expectedIdentity, entries);
        return true;
    }

    private static bool VerifyPresentationFast(
        string directory,
        string expectedIdentity,
        IReadOnlyList<PresentationFile> entries)
    {
        var fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));

        if (TryReadStamp(fullDirectory) is { } diskStamp
            && MatchesStamp(fullDirectory, diskStamp, expectedIdentity, entries))
        {
            CacheStamp(fullDirectory, diskStamp);
            return true;
        }

        if (TryGetCachedStamp(fullDirectory) is { } cachedStamp
            && MatchesStamp(fullDirectory, cachedStamp, expectedIdentity, entries))
        {
            return true;
        }

        return false;
    }

    private static bool MatchesStamp(
        string fullDirectory,
        PresentationStamp stamp,
        string expectedIdentity,
        IReadOnlyList<PresentationFile> entries)
    {
        if (stamp.SchemaVersion != 1
            || !string.Equals(stamp.Identity, expectedIdentity, StringComparison.Ordinal)
            || stamp.Files is null
            || stamp.Files.Count != entries.Count)
        {
            return false;
        }

        var byRelative = new Dictionary<string, PresentationFileStamp>(stamp.Files.Count, StringComparer.Ordinal);
        foreach (var file in stamp.Files)
        {
            if (file is null || string.IsNullOrEmpty(file.RelativePath))
            {
                return false;
            }

            if (!byRelative.TryAdd(file.RelativePath, file))
            {
                return false;
            }
        }

        foreach (var entry in entries)
        {
            var relative = Path.GetRelativePath(fullDirectory, entry.TargetPath).Replace('\\', '/');
            if (!byRelative.TryGetValue(relative, out var recorded)
                || !string.Equals(recorded.BlobDigest, entry.CanonicalDigest, StringComparison.Ordinal))
            {
                return false;
            }

            try
            {
                var targetInfo = new FileInfo(entry.TargetPath);
                var blobInfo = new FileInfo(entry.BlobPath);
                if (!targetInfo.Exists || !blobInfo.Exists)
                {
                    return false;
                }

                if (targetInfo.Length != recorded.Length
                    || targetInfo.LastWriteTimeUtc.Ticks != recorded.LastWriteUtcTicks
                    || blobInfo.Length != recorded.BlobLength
                    || blobInfo.LastWriteTimeUtc.Ticks != recorded.BlobLastWriteUtcTicks
                    || targetInfo.Length != blobInfo.Length)
                {
                    return false;
                }
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        return true;
    }

    private static void RecordVerifiedStamp(
        string directory,
        string expectedIdentity,
        IReadOnlyList<PresentationFile> entries)
    {
        var fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        var files = new List<PresentationFileStamp>(entries.Count);
        foreach (var entry in entries)
        {
            var targetInfo = new FileInfo(entry.TargetPath);
            var blobInfo = new FileInfo(entry.BlobPath);
            if (!targetInfo.Exists || !blobInfo.Exists)
            {
                return;
            }

            var relative = Path.GetRelativePath(fullDirectory, entry.TargetPath).Replace('\\', '/');
            files.Add(new PresentationFileStamp(
                relative,
                entry.CanonicalDigest,
                targetInfo.Length,
                targetInfo.LastWriteTimeUtc.Ticks,
                blobInfo.Length,
                blobInfo.LastWriteTimeUtc.Ticks));
        }

        var stamp = new PresentationStamp
        {
            Identity = expectedIdentity,
            Files = files,
        };

        CacheStamp(fullDirectory, stamp);
        TryWriteStamp(fullDirectory, stamp);
    }

    private static PresentationStamp? TryReadStamp(string fullDirectory)
    {
        var stampPath = fullDirectory + StampSuffix;
        if (!File.Exists(stampPath))
        {
            return null;
        }

        try
        {
            using var stream = new FileStream(stampPath, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            return JsonSerializer.Deserialize(stream, PresentationStampJsonContext.Default.PresentationStamp);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    private static void TryWriteStamp(string fullDirectory, PresentationStamp stamp)
    {
        var stampPath = fullDirectory + StampSuffix;
        var temporary = stampPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                JsonSerializer.Serialize(stream, stamp, PresentationStampJsonContext.Default.PresentationStamp);
            }

            File.Move(temporary, stampPath, overwrite: true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Read-only accounts (e.g. LocalService) can still serve verified legacy presentations
            // using the in-process stamp cache without requiring write access.
            TryDeleteQuietly(temporary);
        }
    }

    private static void TryDeleteQuietly(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
        }
    }

    private static void CacheStamp(string fullDirectory, PresentationStamp stamp)
    {
        lock (StampCacheSync)
        {
            if (VerifiedStampCache.Count >= MaxCachedStamps && !VerifiedStampCache.ContainsKey(fullDirectory))
            {
                VerifiedStampCache.Clear();
            }

            VerifiedStampCache[fullDirectory] = stamp;
        }
    }

    private static PresentationStamp? TryGetCachedStamp(string fullDirectory)
    {
        lock (StampCacheSync)
        {
            return VerifiedStampCache.GetValueOrDefault(fullDirectory);
        }
    }

    private static void InvalidateCachedStamp(string fullDirectory)
    {
        lock (StampCacheSync)
        {
            VerifiedStampCache.Remove(fullDirectory);
        }
    }

    internal static void ClearStampCache()
    {
        lock (StampCacheSync)
        {
            VerifiedStampCache.Clear();
        }
    }

    internal static string ResolveTarget(string directory, string relative)
    {
        if (string.IsNullOrWhiteSpace(relative)
            || Path.IsPathRooted(relative)
            || relative.Contains(':', StringComparison.Ordinal))
        {
            throw new ArgumentException($"Unsafe model file path '{relative}'.", nameof(relative));
        }

        foreach (var segment in relative.Split('/', '\\'))
        {
            if (segment.Length == 0 || segment is "." or "..")
            {
                throw new ArgumentException($"Unsafe model file path '{relative}'.", nameof(relative));
            }

            foreach (var c in segment)
            {
                if (Path.GetInvalidFileNameChars().Contains(c))
                {
                    throw new ArgumentException($"Unsafe character in model file path '{relative}'.", nameof(relative));
                }
            }
        }

        var root = Path.GetFullPath(directory);
        var target = Path.GetFullPath(Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar)));

        if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.Ordinal))
        {
            throw new ArgumentException($"Model file path '{relative}' escapes the model directory.", nameof(relative));
        }

        return target;
    }

    private static MaterializedPresentation Present(
        string blob,
        string target,
        string contextPhrase,
        Func<string, string, bool> tryLink)
    {
        if (tryLink(target, blob))
        {
            return MaterializedPresentation.Linked;
        }

        try
        {
            File.Copy(blob, target, overwrite: true);
            return MaterializedPresentation.Copied;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new IOException(
                $"Could not present '{Path.GetFileName(target)}' {contextPhrase}: {error.Message}",
                error);
        }
    }

    private static bool TryCreateHardLink(string target, string blob) =>
        OperatingSystem.IsWindows() && CreateHardLinkW(target, blob, nint.Zero);

    private static bool StreamsEqual(Stream left, Stream right)
    {
        var leftBuffer = ArrayPool<byte>.Shared.Rent(CompareBufferSize);
        var rightBuffer = ArrayPool<byte>.Shared.Rent(CompareBufferSize);
        try
        {
            while (true)
            {
                var leftRead = ReadFull(left, leftBuffer.AsSpan(0, CompareBufferSize));
                var rightRead = ReadFull(right, rightBuffer.AsSpan(0, CompareBufferSize));
                if (leftRead != rightRead)
                {
                    return false;
                }

                if (leftRead == 0)
                {
                    return true;
                }

                if (!leftBuffer.AsSpan(0, leftRead).SequenceEqual(rightBuffer.AsSpan(0, rightRead)))
                {
                    return false;
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(leftBuffer);
            ArrayPool<byte>.Shared.Return(rightBuffer);
        }
    }

    private static int ReadFull(Stream stream, Span<byte> buffer)
    {
        var total = 0;
        while (total < buffer.Length)
        {
            var read = stream.Read(buffer[total..]);
            if (read == 0)
            {
                break;
            }

            total += read;
        }

        return total;
    }

    private static bool AreSameWindowsFile(SafeFileHandle left, SafeFileHandle right) =>
        GetFileInformationByHandle(left, out var leftInfo)
        && GetFileInformationByHandle(right, out var rightInfo)
        && leftInfo.VolumeSerialNumber == rightInfo.VolumeSerialNumber
        && leftInfo.FileIndexHigh == rightInfo.FileIndexHigh
        && leftInfo.FileIndexLow == rightInfo.FileIndexLow;

    [StructLayout(LayoutKind.Sequential)]
    internal struct FileTime
    {
        public uint Low;
        public uint High;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ByHandleFileInformation
    {
        public uint FileAttributes;
        public FileTime CreationTime;
        public FileTime LastAccessTime;
        public FileTime LastWriteTime;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh;
        public uint FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh;
        public uint FileIndexLow;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateHardLinkW", SetLastError = true,
        StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateHardLinkW(string fileName, string existingFileName, nint securityAttributes);

    [LibraryImport("kernel32.dll", EntryPoint = "GetFileInformationByHandle", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetFileInformationByHandle(SafeFileHandle file, out ByHandleFileInformation info);
}
