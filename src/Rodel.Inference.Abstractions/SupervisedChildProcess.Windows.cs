// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Rodel.Inference;

internal sealed partial class SupervisedChildProcess
{
    private static readonly Lock ProcessCreationLock = new();

    private static unsafe SupervisedChildProcess StartWindows(
        ProcessStartInfo startInfo,
        SupervisedChildProcessOptions options)
    {
        // Fail closed before spawning: if a Job Object cannot be created, never start an
        // unsupervised worker.
        var (job, jobFailure) = (options.JobFactory ?? ProcessJob.Create)();
        if (job is null || jobFailure is { Length: > 0 })
        {
            job?.Dispose();
            throw new InvalidOperationException(
                $"Failed to create Windows job object for '{startInfo.FileName}': "
                + (jobFailure ?? "CreateJobObject returned null."));
        }

        var parentStdinWrite = nint.Zero;
        var parentStdoutRead = nint.Zero;
        var parentStderrRead = nint.Zero;

        var childStdinRead = nint.Zero;
        var childStdoutWrite = nint.Zero;
        var childStderrWrite = nint.Zero;

        var redirectAny = startInfo.RedirectStandardInput
            || startInfo.RedirectStandardOutput
            || startInfo.RedirectStandardError;

        var processInfo = default(ProcessInformation);
        var created = false;
        var createError = 0;

        try
        {
            var commandLine = BuildWindowsCommandLine(startInfo);
            var environmentBlock = BuildWindowsEnvironmentBlock(startInfo);
            var workingDirectory = string.IsNullOrWhiteSpace(startInfo.WorkingDirectory)
                ? null
                : startInfo.WorkingDirectory;

            lock (ProcessCreationLock)
            {
                var attrList = nint.Zero;
                var attrListInitialized = false;

                try
                {
                    if (redirectAny)
                    {
                        if (startInfo.RedirectStandardInput)
                        {
                            CreateInheritableChildPipe(out childStdinRead, out parentStdinWrite, childIsReadEnd: true);
                        }
                        else
                        {
                            childStdinRead = DuplicateStdHandleOrNul(StdInputHandle, isInput: true);
                        }

                        if (startInfo.RedirectStandardOutput)
                        {
                            CreateInheritableChildPipe(out parentStdoutRead, out childStdoutWrite, childIsReadEnd: false);
                        }
                        else
                        {
                            childStdoutWrite = DuplicateStdHandleOrNul(StdOutputHandle, isInput: false);
                        }

                        if (startInfo.RedirectStandardError)
                        {
                            CreateInheritableChildPipe(out parentStderrRead, out childStderrWrite, childIsReadEnd: false);
                        }
                        else
                        {
                            childStderrWrite = DuplicateStdHandleOrNul(StdErrorHandle, isInput: false);
                        }
                    }

                    var creationFlags = CreateSuspended | CreateUnicodeEnvironment;
                    if (startInfo.CreateNoWindow)
                    {
                        creationFlags |= CreateNoWindow;
                    }

                    var startupInfo = default(StartupInfoExW);
                    var inheritedHandles = stackalloc nint[3];

                    if (redirectAny)
                    {
                        creationFlags |= ExtendedStartupInfoPresent;
                        startupInfo.StartupInfo.Cb = (uint)sizeof(StartupInfoExW);
                        startupInfo.StartupInfo.DwFlags = StartfUseStdHandles;
                        startupInfo.StartupInfo.HStdInput = childStdinRead;
                        startupInfo.StartupInfo.HStdOutput = childStdoutWrite;
                        startupInfo.StartupInfo.HStdError = childStderrWrite;

                        inheritedHandles[0] = childStdinRead;
                        inheritedHandles[1] = childStdoutWrite;
                        inheritedHandles[2] = childStderrWrite;

                        nuint attrListSize = 0;
                        _ = InitializeProcThreadAttributeList(nint.Zero, 1, 0, ref attrListSize);
                        attrList = Marshal.AllocHGlobal((nint)attrListSize);
                        if (!InitializeProcThreadAttributeList(attrList, 1, 0, ref attrListSize))
                        {
                            throw new Win32Exception(Marshal.GetLastPInvokeError());
                        }

                        attrListInitialized = true;

                        if (!UpdateProcThreadAttribute(
                                attrList,
                                0,
                                (nuint)ProcThreadAttributeHandleList,
                                (nint)inheritedHandles,
                                (nuint)(3 * sizeof(nint)),
                                nint.Zero,
                                nint.Zero))
                        {
                            throw new Win32Exception(Marshal.GetLastPInvokeError());
                        }

                        startupInfo.LpAttributeList = attrList;
                    }
                    else
                    {
                        startupInfo.StartupInfo.Cb = (uint)sizeof(StartupInfoW);
                    }

                    fixed (char* cmdPtr = commandLine)
                    fixed (char* envPtr = environmentBlock)
                    {
                        created = CreateProcessW(
                            null,
                            cmdPtr,
                            nint.Zero,
                            nint.Zero,
                            redirectAny,
                            creationFlags,
                            (nint)envPtr,
                            workingDirectory,
                            &startupInfo,
                            out processInfo);

                        if (!created)
                        {
                            createError = Marshal.GetLastPInvokeError();
                        }
                    }
                }
                finally
                {
                    if (attrListInitialized)
                    {
                        DeleteProcThreadAttributeList(attrList);
                    }

                    if (attrList != nint.Zero)
                    {
                        Marshal.FreeHGlobal(attrList);
                    }

                    // Always close child-side ends in the parent immediately so pipe EOF tracks only
                    // child-process lifetime.
                    CloseRawHandle(ref childStdinRead);
                    CloseRawHandle(ref childStdoutWrite);
                    CloseRawHandle(ref childStderrWrite);
                }
            }

            if (!created)
            {
                throw new Win32Exception(createError);
            }

            options.OnProcessCreatedSuspended?.Invoke((int)processInfo.DwProcessId);

            // Enroll the suspended process before any instruction executes. Fail closed if
            // enrollment fails, terminating and awaiting the child before reporting the error.
            var assignFailure = options.JobAssigner is not null
                ? options.JobAssigner(job, processInfo.HProcess)
                : job.Assign(processInfo.HProcess);

            if (assignFailure is { Length: > 0 })
            {
                TerminateRawAndWait(processInfo.HProcess);
                throw new InvalidOperationException(
                    $"Failed to enroll child process {processInfo.DwProcessId} ('{startInfo.FileName}') "
                    + $"in Windows job object: {assignFailure}");
            }

            var safeProcessHandle = new SafeProcessHandle(processInfo.HProcess, ownsHandle: true);
            processInfo.HProcess = nint.Zero;

            StreamWriter? stdinWriter = null;
            StreamReader? stdoutReader = null;
            StreamReader? stderrReader = null;

            try
            {
                if (parentStdinWrite != nint.Zero)
                {
                    var stdinHandle = new SafeFileHandle(parentStdinWrite, ownsHandle: true);
                    parentStdinWrite = nint.Zero;
                    var stdinStream = new FileStream(stdinHandle, FileAccess.Write, bufferSize: 4096, isAsync: false);
                    stdinWriter = new StreamWriter(stdinStream, ResolveInputEncoding(startInfo), bufferSize: 4096, leaveOpen: false)
                    {
                        AutoFlush = true,
                    };
                }

                if (parentStdoutRead != nint.Zero)
                {
                    var stdoutHandle = new SafeFileHandle(parentStdoutRead, ownsHandle: true);
                    parentStdoutRead = nint.Zero;
                    var stdoutStream = new FileStream(stdoutHandle, FileAccess.Read, bufferSize: 4096, isAsync: false);
                    stdoutReader = new StreamReader(
                        stdoutStream,
                        ResolveOutputEncoding(startInfo.StandardOutputEncoding),
                        detectEncodingFromByteOrderMarks: true,
                        bufferSize: 4096,
                        leaveOpen: false);
                }

                if (parentStderrRead != nint.Zero)
                {
                    var stderrHandle = new SafeFileHandle(parentStderrRead, ownsHandle: true);
                    parentStderrRead = nint.Zero;
                    var stderrStream = new FileStream(stderrHandle, FileAccess.Read, bufferSize: 4096, isAsync: false);
                    stderrReader = new StreamReader(
                        stderrStream,
                        ResolveOutputEncoding(startInfo.StandardErrorEncoding),
                        detectEncodingFromByteOrderMarks: true,
                        bufferSize: 4096,
                        leaveOpen: false);
                }

                var supervised = new SupervisedChildProcess(
                    (int)processInfo.DwProcessId,
                    safeProcessHandle,
                    portableProcess: null,
                    job,
                    stdinWriter,
                    stdoutReader,
                    stderrReader,
                    options);

                // Ownership of job, safeProcessHandle, and streams has transferred to supervised.
                job = null;
                safeProcessHandle = null;
                stdinWriter = null;
                stdoutReader = null;
                stderrReader = null;

                supervised.AttachWindowsExitWait();

                if (ResumeThread(processInfo.HThread) == uint.MaxValue)
                {
                    var resumeError = Marshal.GetLastPInvokeError();
                    CloseRawHandle(ref processInfo.HThread);
                    supervised.DisposeAsync().AsTask().GetAwaiter().GetResult();
                    throw new Win32Exception(resumeError);
                }

                CloseRawHandle(ref processInfo.HThread);
                return supervised;
            }
            catch
            {
                stdinWriter?.Dispose();
                stdoutReader?.Dispose();
                stderrReader?.Dispose();

                if (safeProcessHandle is not null)
                {
                    _ = TerminateProcess(safeProcessHandle, 1);
                    _ = WaitForSingleObject(safeProcessHandle, 5000);
                    safeProcessHandle.Dispose();
                }

                throw;
            }
        }
        catch
        {
            CloseRawHandle(ref processInfo.HThread);
            CloseRawHandle(ref processInfo.HProcess);
            CloseRawHandle(ref parentStdinWrite);
            CloseRawHandle(ref parentStdoutRead);
            CloseRawHandle(ref parentStderrRead);
            job?.Dispose();
            throw;
        }
    }

    private static void TerminateRawAndWait(nint processHandle)
    {
        if (processHandle == nint.Zero)
        {
            return;
        }

        _ = TerminateProcessRaw(processHandle, 1);
        _ = WaitForSingleObjectRaw(processHandle, 5000);
    }

    private static void CreateInheritableChildPipe(
        out nint readHandle,
        out nint writeHandle,
        bool childIsReadEnd)
    {
        var security = new SecurityAttributes
        {
            NLength = (uint)Marshal.SizeOf<SecurityAttributes>(),
            LpSecurityDescriptor = nint.Zero,
            BInheritHandle = 0,
        };

        if (!CreatePipe(out readHandle, out writeHandle, ref security, 0))
        {
            throw new Win32Exception(Marshal.GetLastPInvokeError());
        }

        var childEnd = childIsReadEnd ? readHandle : writeHandle;
        if (!SetHandleInformation(childEnd, HandleFlagInherit, HandleFlagInherit))
        {
            var error = Marshal.GetLastPInvokeError();
            CloseRawHandle(ref readHandle);
            CloseRawHandle(ref writeHandle);
            throw new Win32Exception(error);
        }
    }

    private static nint DuplicateStdHandleOrNul(int stdHandleId, bool isInput)
    {
        var existing = GetStdHandle(stdHandleId);
        if (existing != nint.Zero && existing != InvalidHandleValue)
        {
            var currentProcess = GetCurrentProcess();
            if (DuplicateHandle(
                    currentProcess,
                    existing,
                    currentProcess,
                    out var duplicated,
                    0,
                    inheritHandle: true,
                    DuplicateSameAccess))
            {
                return duplicated;
            }
        }

        var security = new SecurityAttributes
        {
            NLength = (uint)Marshal.SizeOf<SecurityAttributes>(),
            LpSecurityDescriptor = nint.Zero,
            BInheritHandle = 1,
        };

        var nulHandle = CreateFileW(
            "NUL",
            isInput ? GenericRead : GenericWrite,
            FileShareRead | FileShareWrite,
            ref security,
            OpenExisting,
            0,
            nint.Zero);

        if (nulHandle == InvalidHandleValue || nulHandle == nint.Zero)
        {
            throw new Win32Exception(Marshal.GetLastPInvokeError());
        }

        return nulHandle;
    }

    private static void CloseRawHandle(ref nint handle)
    {
        if (handle != nint.Zero && handle != InvalidHandleValue)
        {
            _ = CloseHandle(handle);
        }

        handle = nint.Zero;
    }

    private static Encoding ResolveInputEncoding(ProcessStartInfo startInfo)
    {
        if (startInfo.StandardInputEncoding is not null)
        {
            return startInfo.StandardInputEncoding;
        }

        try
        {
            return Console.InputEncoding;
        }
        catch (IOException)
        {
            return new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        }
    }

    private static Encoding ResolveOutputEncoding(Encoding? configured)
    {
        if (configured is not null)
        {
            return configured;
        }

        try
        {
            return Console.OutputEncoding;
        }
        catch (IOException)
        {
            return new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        }
    }

    internal static char[] BuildWindowsCommandLine(ProcessStartInfo startInfo)
    {
        var builder = new StringBuilder();
        var fileName = startInfo.FileName.Trim();
        var isQuoted = fileName.Length >= 2 && fileName[0] == '"' && fileName[^1] == '"';
        if (!isQuoted)
        {
            builder.Append('"');
        }

        builder.Append(fileName);
        if (!isQuoted)
        {
            builder.Append('"');
        }

        if (startInfo.ArgumentList.Count > 0)
        {
            foreach (var argument in startInfo.ArgumentList)
            {
                builder.Append(' ');
                AppendWindowsArgument(builder, argument);
            }
        }
        else if (!string.IsNullOrEmpty(startInfo.Arguments))
        {
            builder.Append(' ');
            builder.Append(startInfo.Arguments);
        }

        builder.Append('\0');
        var result = new char[builder.Length];
        builder.CopyTo(0, result, 0, result.Length);
        return result;
    }

    private static void AppendWindowsArgument(StringBuilder builder, string argument)
    {
        if (argument.Length == 0)
        {
            builder.Append("\"\"");
            return;
        }

        var needsQuotes = false;
        foreach (var ch in argument)
        {
            if (ch is ' ' or '\t' or '\n' or '\v' or '"')
            {
                needsQuotes = true;
                break;
            }
        }

        if (!needsQuotes)
        {
            builder.Append(argument);
            return;
        }

        builder.Append('"');
        var index = 0;
        while (index < argument.Length)
        {
            var backslashes = 0;
            while (index < argument.Length && argument[index] == '\\')
            {
                backslashes++;
                index++;
            }

            if (index == argument.Length)
            {
                builder.Append('\\', backslashes * 2);
                break;
            }

            if (argument[index] == '"')
            {
                builder.Append('\\', (backslashes * 2) + 1);
                builder.Append('"');
            }
            else
            {
                builder.Append('\\', backslashes);
                builder.Append(argument[index]);
            }

            index++;
        }

        builder.Append('"');
    }

    private static char[] BuildWindowsEnvironmentBlock(ProcessStartInfo startInfo)
    {
        var entries = new List<KeyValuePair<string, string>>(startInfo.Environment.Count);
        foreach (var entry in startInfo.Environment)
        {
            if (!string.IsNullOrEmpty(entry.Key) && entry.Value is not null)
            {
                entries.Add(new KeyValuePair<string, string>(entry.Key, entry.Value));
            }
        }

        entries.Sort(static (left, right) => StringComparer.OrdinalIgnoreCase.Compare(left.Key, right.Key));

        var builder = new StringBuilder();
        foreach (var entry in entries)
        {
            builder.Append(entry.Key);
            builder.Append('=');
            builder.Append(entry.Value);
            builder.Append('\0');
        }

        if (builder.Length == 0)
        {
            builder.Append('\0');
        }

        builder.Append('\0');
        var result = new char[builder.Length];
        builder.CopyTo(0, result, 0, result.Length);
        return result;
    }

    private sealed class ProcessWaitHandle : WaitHandle
    {
        private ProcessWaitHandle(SafeWaitHandle waitHandle) => SafeWaitHandle = waitHandle;

        internal static ProcessWaitHandle Create(SafeProcessHandle processHandle)
        {
            var current = GetCurrentProcess();
            var refAdded = false;
            processHandle.DangerousAddRef(ref refAdded);
            try
            {
                if (!DuplicateHandle(
                        current,
                        processHandle.DangerousGetHandle(),
                        current,
                        out var duplicated,
                        SynchronizeAccess,
                        inheritHandle: false,
                        0))
                {
                    throw new Win32Exception(Marshal.GetLastPInvokeError());
                }

                return new ProcessWaitHandle(new SafeWaitHandle(duplicated, ownsHandle: true));
            }
            finally
            {
                if (refAdded)
                {
                    processHandle.DangerousRelease();
                }
            }
        }
    }
}
