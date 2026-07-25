using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Ties a child process tree to the lifetime of this process on Windows.
/// </summary>
/// <remarks>
/// <para>
/// A worker is a child process holding gigabytes of VRAM. If the control plane dies — crash, kill,
/// debugger stop — nothing in the child makes it exit, and the memory stays occupied until the user
/// notices and kills it by hand. A Job Object with
/// <c>JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE</c> makes the operating system do the cleanup: when the
/// last handle to the job closes, every process in it is terminated.
/// </para>
/// <para>
/// This also covers the case that a plain <c>Process.Kill(entireProcessTree: true)</c> misses, where
/// a worker has spawned helpers of its own that outlive it.
/// </para>
/// <para>
/// Non-Windows platforms get a no-op; process-group handling there is a separate mechanism and is
/// not needed for the Windows-first milestones.
/// </para>
/// </remarks>
public sealed partial class ProcessJob : IDisposable
{
    private const int JobObjectExtendedLimitInformation = 9;
    private const uint LimitKillOnJobClose = 0x2000;

    private readonly nint _handle;
    private bool _disposed;

    private ProcessJob(nint handle) => _handle = handle;

    /// <summary>Whether this platform supports tying child lifetime to the parent.</summary>
    public static bool IsSupported => OperatingSystem.IsWindows();

    /// <summary>
    /// Creates a job that kills its members when disposed, or null where unsupported.
    /// </summary>
    /// <returns>The job, or null on platforms without one.</returns>
    public static ProcessJob? Create()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        var handle = CreateJobObjectW(nint.Zero, null);
        if (handle == nint.Zero)
        {
            return null;
        }

        var information = default(ExtendedLimitInformation);
        information.BasicLimitInformation.LimitFlags = LimitKillOnJobClose;

        var size = Marshal.SizeOf<ExtendedLimitInformation>();
        var buffer = Marshal.AllocHGlobal(size);
        try
        {
            Marshal.StructureToPtr(information, buffer, fDeleteOld: false);
            if (!SetInformationJobObject(handle, JobObjectExtendedLimitInformation, buffer, (uint)size))
            {
                CloseHandle(handle);
                return null;
            }
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }

        return new ProcessJob(handle);
    }

    /// <summary>Enrols a process in the job.</summary>
    /// <param name="processHandle">The process to enrol.</param>
    /// <returns><see langword="true"/> when the process was enrolled.</returns>
    public bool Assign(nint processHandle)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return OperatingSystem.IsWindows() && AssignProcessToJobObject(_handle, processHandle);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        if (OperatingSystem.IsWindows() && _handle != nint.Zero)
        {
            // Closing the last handle terminates every member, which is the entire point.
            CloseHandle(_handle);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimitInformation
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public nuint MinimumWorkingSetSize;
        public nuint MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public nuint Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IoCounters
    {
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimitInformation
    {
        public BasicLimitInformation BasicLimitInformation;
        public IoCounters IoInfo;
        public nuint ProcessMemoryLimit;
        public nuint JobMemoryLimit;
        public nuint PeakProcessMemoryUsed;
        public nuint PeakJobMemoryUsed;
    }

    [LibraryImport("kernel32.dll", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint CreateJobObjectW(nint securityAttributes, string? name);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetInformationJobObject(
        nint job,
        int informationClass,
        nint information,
        uint informationLength);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool AssignProcessToJobObject(nint job, nint process);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CloseHandle(nint handle);
}
