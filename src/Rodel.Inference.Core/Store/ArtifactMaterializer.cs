// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.Buffers;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Core;

internal enum MaterializedPresentation
{
    AlreadyPresent = 0,
    Linked = 1,
    Copied = 2,
}

internal readonly record struct PresentationFile(string TargetPath, string BlobPath);

/// <summary>
/// Shared hard-link / copy presentation engine unifying <see cref="ModelDirectory"/> and
/// <see cref="SplitModel"/>, including verified legacy presentation lookup and controlled
/// rematerialization from existing blobs.
/// </summary>
internal static partial class ArtifactMaterializer
{
    private const int CompareBufferSize = 64 * 1024;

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
        return Materialize(directory, entries, "in the model directory", tryLink);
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
        return Materialize(directory, entries, "beside its sibling shards", tryLink);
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

        if (Directory.Exists(canonicalDirectory) && VerifyPresentation(canonicalEntries))
        {
            return canonicalDirectory;
        }

        if (legacyDirectory is not null
            && legacyEntries is not null
            && Directory.Exists(legacyDirectory)
            && VerifyPresentation(legacyEntries))
        {
            return legacyDirectory;
        }

        try
        {
            _ = Materialize(canonicalDirectory, canonicalEntries, contextPhrase, tryLink);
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
            entries.Add(new PresentationFile(target, blob));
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
            entries.Add(new PresentationFile(target, blob));
        }

        return entries;
    }

    internal static IReadOnlyList<MaterializedPresentation> Materialize(
        string directory,
        IReadOnlyList<PresentationFile> files,
        string contextPhrase,
        Func<string, string, bool>? tryLink = null)
    {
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

        return results;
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
    private struct ByHandleFileInformation
    {
        public uint FileAttributes;
        public long CreationTime;
        public long LastAccessTime;
        public long LastWriteTime;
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
