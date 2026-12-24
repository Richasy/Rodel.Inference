// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Server;

#pragma warning disable MEAI001

internal static partial class SpeakCommand
{
    internal static async ValueTask WriteAtomicallyAsync(
        string outputPath,
        ReadOnlyMemory<byte> audio,
        string? protectedPath,
        CancellationToken cancellationToken)
    {
        using var output = AtomicWaveOutput.Reserve(outputPath, protectedPath);
        await output.PublishAsync(audio, cancellationToken).ConfigureAwait(false);
    }

    internal static bool PathsConflict(string first, string second)
    {
        if (OperatingSystem.IsWindows() && File.Exists(first) && File.Exists(second))
        {
            return WindowsFileId.Read(first) == WindowsFileId.Read(second);
        }

        var comparison = OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()
            ? StringComparison.OrdinalIgnoreCase
            : StringComparison.Ordinal;
        return string.Equals(ResolveLinks(first), ResolveLinks(second), comparison);
    }

    private static AtomicWaveOutput? TryReserveOutput(
        string outputPath,
        string? protectedPath,
        ConsoleReporter reporter)
    {
        try
        {
            return AtomicWaveOutput.Reserve(outputPath, protectedPath);
        }
        catch (Exception failure) when (failure is ArgumentException
            or NotSupportedException
            or PathTooLongException
            or IOException
            or UnauthorizedAccessException)
        {
            reporter.Failure($"Could not prepare '{outputPath}': {failure.Message}");
            return null;
        }
    }

    private static string ResolveLinks(string path)
    {
        var fullPath = Path.GetFullPath(path);
        var root = Path.GetPathRoot(fullPath)!;
        var current = root;

        foreach (var segment in fullPath[root.Length..].Split(
            Path.DirectorySeparatorChar,
            StringSplitOptions.RemoveEmptyEntries))
        {
            var candidate = Path.Combine(current, segment);
            FileSystemInfo? entry = Directory.Exists(candidate)
                ? new DirectoryInfo(candidate)
                : File.Exists(candidate)
                    ? new FileInfo(candidate)
                    : null;
            current = entry?.ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? candidate;
        }

        return Path.GetFullPath(current);
    }

    private static void TryPlay(string path, ConsoleReporter reporter)
    {
        try
        {
            using var process = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception failure) when (failure is Win32Exception or InvalidOperationException)
        {
            reporter.Warning($"WAV was saved, but the default player could not be opened: {failure.Message}");
        }
    }

    private readonly record struct WindowsFileId(uint Volume, uint High, uint Low)
    {
        public static unsafe WindowsFileId Read(string path)
        {
            using var handle = File.OpenHandle(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            ByHandleFileInformation information;
            if (!GetFileInformationByHandle(handle, &information))
            {
                throw new IOException(
                    $"Could not identify '{path}'.",
                    new Win32Exception(Marshal.GetLastPInvokeError()));
            }

            return new WindowsFileId(
                information.VolumeSerialNumber,
                information.FileIndexHigh,
                information.FileIndexLow);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ByHandleFileInformation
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

    [StructLayout(LayoutKind.Sequential)]
    private struct FileTime
    {
        public uint Low;
        public uint High;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool GetFileInformationByHandle(
        SafeFileHandle file,
        ByHandleFileInformation* information);
}

internal sealed class AtomicWaveOutput : IDisposable
{
    private readonly string? _protectedPath;
    private FileStream? _stream;
    private bool _published;

    private AtomicWaveOutput(
        string fullPath,
        string temporaryPath,
        string? protectedPath,
        FileStream stream)
    {
        FullPath = fullPath;
        TemporaryPath = temporaryPath;
        _protectedPath = protectedPath;
        _stream = stream;
    }

    public string FullPath { get; }

    internal string TemporaryPath { get; }

    public static AtomicWaveOutput Reserve(string outputPath, string? protectedPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        var fullPath = Path.GetFullPath(outputPath);
        if (Directory.Exists(fullPath))
        {
            throw new IOException($"'{fullPath}' is a directory, not a WAV file.");
        }

        if (protectedPath is not null && SpeakCommand.PathsConflict(fullPath, protectedPath))
        {
            throw new IOException("The output path resolves to the reference audio.");
        }

        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        var temporary = fullPath + ".partial-" + Guid.NewGuid().ToString("N");
        var stream = new FileStream(
            temporary,
            new FileStreamOptions
            {
                Mode = FileMode.CreateNew,
                Access = FileAccess.Write,
                Share = FileShare.Read,
                Options = FileOptions.Asynchronous,
            });
        return new AtomicWaveOutput(fullPath, temporary, protectedPath, stream);
    }

    public async ValueTask PublishAsync(
        ReadOnlyMemory<byte> audio,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_stream is null, this);
        await _stream.WriteAsync(audio, cancellationToken).ConfigureAwait(false);
        await _stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        _stream.Dispose();
        _stream = null;

        if (_protectedPath is not null && SpeakCommand.PathsConflict(FullPath, _protectedPath))
        {
            throw new IOException("The output path resolves to the reference audio.");
        }

        File.Move(TemporaryPath, FullPath, overwrite: true);
        _published = true;
    }

    public void Dispose()
    {
        _stream?.Dispose();
        _stream = null;
        if (_published)
        {
            return;
        }

        try
        {
            if (File.Exists(TemporaryPath))
            {
                File.Delete(TemporaryPath);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }
}

#pragma warning restore MEAI001
