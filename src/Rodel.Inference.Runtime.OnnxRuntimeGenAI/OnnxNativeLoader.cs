// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Points the operating system at a payload's native libraries.
/// </summary>
/// <remarks>
/// <para>
/// <b>This is what makes the payload model possible for an in-process library.</b> The ONNX Runtime
/// managed binding resolves <c>onnxruntime.dll</c> by name at the first P/Invoke, from the
/// executable's own directory — which is not where a downloaded payload lives. Measured on a
/// NativeAOT binary with no native libraries beside it: a bare run fails with
/// <c>DllNotFoundException</c>, and the same run after
/// <c>SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)</c> plus
/// <c>AddDllDirectory(payload)</c> loads successfully, transitive native dependencies included.
/// </para>
/// <para>
/// The transitive part is why this uses the loader search path rather than
/// <see cref="NativeLibrary.SetDllImportResolver"/>. A resolver intercepts managed P/Invokes only,
/// and the generator library loads the runtime library itself, natively — a resolver would never
/// see that.
/// </para>
/// <para>
/// <b>Never called in the control plane.</b> Adding the directory is harmless; what follows it is
/// not. Loading ONNX Runtime into the process that supervises everything is the failure ADR 0001 D2
/// forbids and that onnxruntime-genai
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1830">#1830</see> demonstrates —
/// an <c>AccessViolationException</c> inside <c>OgaTokenizerEncode</c> that terminates a .NET
/// process outright — with onnxruntime
/// <see href="https://github.com/microsoft/onnxruntime/issues/25670">#25670</see> showing a provider
/// library faulting during a TLS callback before any API call is made at all.
/// </para>
/// </remarks>
public static partial class OnnxNativeLoader
{
    /// <summary>Search the directories added by <c>AddDllDirectory</c>, and the system directory.</summary>
    private const uint LoadLibrarySearchDefaultDirs = 0x00001000;

    /// <summary>
    /// Makes a payload's native libraries loadable by this process.
    /// </summary>
    /// <param name="nativeDirectory">The directory holding the native libraries.</param>
    /// <returns><see langword="true"/> when the directory was added.</returns>
    /// <exception cref="DirectoryNotFoundException">The directory does not exist.</exception>
    /// <remarks>
    /// Must be called before the first P/Invoke into the runtime. Once a native library is loaded
    /// the search path no longer matters, and adding a second payload's directory afterwards would
    /// silently have no effect — which is why the caller is a short-lived worker process that does
    /// this once at startup rather than a long-lived host that might change its mind.
    /// </remarks>
    public static bool AddSearchDirectory(string nativeDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nativeDirectory);

        if (!Directory.Exists(nativeDirectory))
        {
            throw new DirectoryNotFoundException(
                $"The ONNX Runtime payload directory '{nativeDirectory}' does not exist.");
        }

        if (!OperatingSystem.IsWindows())
        {
            return false;
        }

        if (!SetDefaultDllDirectories(LoadLibrarySearchDefaultDirs))
        {
            return false;
        }

        return AddDllDirectory(Path.GetFullPath(nativeDirectory)) != nint.Zero;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetDefaultDllDirectories(uint directoryFlags);

    [LibraryImport("kernel32.dll", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint AddDllDirectory(string newDirectory);
}
