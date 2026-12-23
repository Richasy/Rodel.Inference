// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Rodel.Inference;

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
/// <b>Internal, and shared from the abstractions floor rather than owned by one backend.</b> Both
/// the llama.cpp and the ONNX Runtime backends launch worker processes and both need this exact
/// supervision, and the ONNX backend must never take a dependency on the llama.cpp backend. Placing
/// it here — the one project both already reference, with zero dependencies beyond the BCL — lets
/// both reach one implementation through <c>InternalsVisibleTo</c> without either becoming public
/// API or either runtime referencing the other.
/// </para>
/// <para>
/// Non-Windows platforms get a no-op; process-group handling there is a separate mechanism and is
/// not needed for the Windows-first milestones.
/// </para>
/// <para>
/// Two known limits, recorded rather than hidden. The child is enrolled after
/// <see cref="System.Diagnostics.Process.Start(System.Diagnostics.ProcessStartInfo)"/> has returned,
/// so a grandchild spawned in that window is outside the job;
/// <c>PROC_THREAD_ATTRIBUTE_JOB_LIST</c> closes it but needs a raw <c>CreateProcess</c>. .NET 11
/// exposes both as <c>ProcessStartInfo.KillOnParentExit</c>, which would replace this whole file —
/// this project targets <c>net10.0</c>, so it cannot yet.
/// </para>
/// <para>
/// Deliberately without <c>JOB_OBJECT_LIMIT_BREAKAWAY_OK</c>, which .NET's own equivalent job sets.
/// That job supervises whatever a caller chose to start; this one supervises one known executable
/// that never asks to break away, and allowing an escape would weaken the only guarantee the job
/// exists to give for no measured benefit.
/// </para>
/// </remarks>
internal sealed partial class ProcessJob : IDisposable
{
    private const int JobObjectExtendedLimitInformation = 9;
    private const uint LimitKillOnJobClose = 0x2000;

    private readonly nint _handle;
    private int _disposed;

    private ProcessJob(nint handle) => _handle = handle;

    /// <summary>
    /// Creates a job that kills its members when disposed.
    /// </summary>
    /// <returns>The job, or the reason there is not one.</returns>
    /// <remarks>
    /// The failure is returned rather than swallowed. A worker with no job holding it looks exactly
    /// like a protected one from the outside, so a supervision guarantee that quietly stopped
    /// applying would never be noticed — the failure mode ADR 0012 records for the payload digest.
    /// </remarks>
    public static (ProcessJob? Job, string? Failure) Create()
    {
        if (!OperatingSystem.IsWindows())
        {
            return (null, null);
        }

        var handle = CreateJobObjectW(nint.Zero, null);
        if (handle == nint.Zero)
        {
            return (null, LastError("CreateJobObject"));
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
                var failure = LastError("SetInformationJobObject");
                CloseHandle(handle);
                return (null, failure);
            }
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }

        return (new ProcessJob(handle), null);
    }

    /// <summary>Enrols a process in the job.</summary>
    /// <param name="processHandle">The process to enrol.</param>
    /// <returns>Null when the process was enrolled, or the reason it was not.</returns>
    public string? Assign(nint processHandle)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        return AssignProcessToJobObject(_handle, processHandle)
            ? null
            : LastError("AssignProcessToJobObject");
    }

    /// <summary>
    /// Terminates every process currently enrolled in the job, including descendants.
    /// </summary>
    /// <param name="exitCode">Exit code assigned to terminated processes.</param>
    /// <returns>
    /// <see langword="true"/> when termination succeeded or was unnecessary on this platform;
    /// <see langword="false"/> if the job was already disposed or the OS call failed.
    /// </returns>
    public bool Terminate(uint exitCode = 1)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return false;
        }

        if (!OperatingSystem.IsWindows() || _handle == nint.Zero)
        {
            return true;
        }

        return TerminateJobObject(_handle, exitCode);
    }

    private static string LastError(string call) => string.Create(
        System.Globalization.CultureInfo.InvariantCulture,
        $"{call} failed: {Marshal.GetLastPInvokeErrorMessage()} (0x{Marshal.GetLastPInvokeError():X8})");

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        if (OperatingSystem.IsWindows() && _handle != nint.Zero)
        {
            // Explicit TerminateJobObject before closing the last handle guarantees descendants
            // begin tearing down immediately even before handle close completes.
            _ = TerminateJobObject(_handle, 1);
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
    private static partial bool TerminateJobObject(nint job, uint exitCode);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CloseHandle(nint handle);
}
