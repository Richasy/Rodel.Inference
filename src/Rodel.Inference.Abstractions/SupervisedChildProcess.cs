// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32.SafeHandles;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Rodel.Inference;

/// <summary>
/// Options controlling stream ownership, background draining, and supervision hooks for
/// <see cref="SupervisedChildProcess"/>.
/// </summary>
internal sealed class SupervisedChildProcessOptions
{
    /// <summary>Drains stdout concurrently via <see cref="ProcessOutputDrain"/> instead of exposing <see cref="SupervisedChildProcess.StandardOutput"/>.</summary>
    internal bool DrainStandardOutput { get; init; }

    /// <summary>Drains stderr concurrently via <see cref="ProcessOutputDrain"/> instead of exposing <see cref="SupervisedChildProcess.StandardError"/>.</summary>
    internal bool DrainStandardError { get; init; }

    internal DiagnosticTail? StdoutTail { get; init; }

    internal DiagnosticTail? StderrTail { get; init; }

    internal Action<string>? StdoutObserver { get; init; }

    internal Action<string>? StderrObserver { get; init; }

    internal Action<Exception>? OnObserverError { get; init; }

    /// <summary>Test seam replacing <see cref="ProcessJob.Create"/> on Windows.</summary>
    internal Func<(ProcessJob? Job, string? Failure)>? JobFactory { get; init; }

    /// <summary>Test seam replacing <see cref="ProcessJob.Assign"/> on Windows.</summary>
    internal Func<ProcessJob, nint, string?>? JobAssigner { get; init; }

    /// <summary>Test seam invoked with the child PID after suspended creation and before job assignment.</summary>
    internal Action<int>? OnProcessCreatedSuspended { get; init; }

    internal bool ShouldDrainStdout =>
        DrainStandardOutput || StdoutObserver is not null || StdoutTail is not null;

    internal bool ShouldDrainStderr =>
        DrainStandardError || StderrObserver is not null || StderrTail is not null;
}

/// <summary>
/// Supervises a native worker child process with fail-closed Windows Job Object enrollment,
/// deterministic termination ordering, and optional concurrent stream draining.
/// </summary>
/// <remarks>
/// <para>
/// On Windows, the child is created suspended via <c>CreateProcessW</c> with an explicit
/// <c>PROC_THREAD_ATTRIBUTE_HANDLE_LIST</c> (preventing accidental inheritance of unrelated parent
/// handles), enrolled in a <see cref="ProcessJob"/> before its primary thread ever runs, and killed
/// and awaited immediately if enrollment fails.
/// </para>
/// <para>
/// Teardown via <see cref="TerminateAndWaitAsync"/> is shared, idempotent, and non-cancellable. It
/// unconditionally terminates the Windows job (reaping descendants that may still hold inherited
/// pipe handles even after the root child exited) <b>before</b> awaiting pipe drain EOF.
/// </para>
/// </remarks>
internal sealed partial class SupervisedChildProcess : IAsyncDisposable
{
    private readonly SafeProcessHandle? _windowsHandle;
    private readonly Process? _portableProcess;
    private readonly ProcessJob? _job;
    private readonly TaskCompletionSource<int> _exitTcs = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Lock _lifecycleLock = new();
    private readonly StreamWriter? _standardInput;
    private readonly StreamReader? _ownedStdoutReader;
    private readonly StreamReader? _ownedStderrReader;
    private ProcessWaitHandle? _waitHandle;
    private RegisteredWaitHandle? _registeredWait;
    private EventHandler? _exitedHandlers;
    private bool _exitedNotified;
    private Task? _terminateTask;
    private Task? _disposeTask;
    private int _exitFired;
    private int _exitCode;
    private int _disposed;

    private SupervisedChildProcess(
        int pid,
        SafeProcessHandle? windowsHandle,
        Process? portableProcess,
        ProcessJob? job,
        StreamWriter? standardInput,
        StreamReader? standardOutput,
        StreamReader? standardError,
        SupervisedChildProcessOptions options)
    {
        Id = pid;
        _windowsHandle = windowsHandle;
        _portableProcess = portableProcess;
        _job = job;
        _standardInput = standardInput;
        _ownedStdoutReader = standardOutput;
        _ownedStderrReader = standardError;

        if (standardOutput is not null)
        {
            if (options.ShouldDrainStdout)
            {
                StdoutDrain = new ProcessOutputDrain(
                    standardOutput,
                    options.StdoutTail,
                    options.StdoutObserver,
                    options.OnObserverError);
                StdoutTail = StdoutDrain.Tail;
            }
            else
            {
                StandardOutput = standardOutput;
            }
        }

        if (standardError is not null)
        {
            if (options.ShouldDrainStderr)
            {
                StderrDrain = new ProcessOutputDrain(
                    standardError,
                    options.StderrTail,
                    options.StderrObserver,
                    options.OnObserverError);
                StderrTail = StderrDrain.Tail;
            }
            else
            {
                StandardError = standardError;
            }
        }
    }

    internal event EventHandler? Exited
    {
        add
        {
            if (value is null)
            {
                return;
            }

            var invokeNow = false;
            lock (_lifecycleLock)
            {
                if (_exitedNotified)
                {
                    invokeNow = true;
                }
                else
                {
                    _exitedHandlers += value;
                }
            }

            if (invokeNow)
            {
                _ = Task.Run(() => value(this, EventArgs.Empty));
            }
        }

        remove
        {
            if (value is null)
            {
                return;
            }

            lock (_lifecycleLock)
            {
                _exitedHandlers -= value;
            }
        }
    }

    internal int Id { get; }

    internal StreamWriter? StandardInput => _standardInput;

    /// <summary>Owned protocol stdout stream when stdout is not internally drained.</summary>
    internal StreamReader? StandardOutput { get; }

    /// <summary>Owned stderr stream when stderr is not internally drained.</summary>
    internal StreamReader? StandardError { get; }

    internal DiagnosticTail? StdoutTail { get; }

    internal DiagnosticTail? StderrTail { get; }

    internal ProcessOutputDrain? StdoutDrain { get; }

    internal ProcessOutputDrain? StderrDrain { get; }

    internal bool HasExited
    {
        get
        {
            if (_exitTcs.Task.IsCompleted)
            {
                return true;
            }

            if (Volatile.Read(ref _disposed) != 0)
            {
                return true;
            }

            if (_windowsHandle is not null)
            {
                try
                {
                    if (!_windowsHandle.IsClosed && WaitForSingleObject(_windowsHandle, 0) == WaitObject0)
                    {
                        CompleteWindowsExit();
                        return true;
                    }
                }
                catch (ObjectDisposedException)
                {
                    return true;
                }

                return false;
            }

            if (_portableProcess is not null)
            {
                try
                {
                    if (_portableProcess.HasExited)
                    {
                        CompleteExit(_portableProcess.ExitCode);
                        return true;
                    }
                }
                catch (Exception failure) when (failure is InvalidOperationException or ObjectDisposedException)
                {
                    return true;
                }
            }

            return false;
        }
    }

    internal int ExitCode
    {
        get
        {
            if (TryGetExitCode(out var exitCode))
            {
                return exitCode;
            }

            throw new InvalidOperationException($"Child process {Id} has not exited yet.");
        }
    }

    internal ulong ResidentBytes
    {
        get
        {
            if (HasExited || Volatile.Read(ref _disposed) != 0)
            {
                return 0;
            }

            if (_windowsHandle is not null)
            {
                try
                {
                    if (_windowsHandle.IsClosed)
                    {
                        return 0;
                    }

                    var counters = default(ProcessMemoryCounters);
                    counters.Cb = (uint)Marshal.SizeOf<ProcessMemoryCounters>();
                    return K32GetProcessMemoryInfo(_windowsHandle, out counters, counters.Cb)
                        ? (ulong)counters.WorkingSetSize
                        : 0;
                }
                catch (ObjectDisposedException)
                {
                    return 0;
                }
            }

            if (_portableProcess is not null)
            {
                try
                {
                    _portableProcess.Refresh();
                    return _portableProcess.HasExited ? 0 : (ulong)Math.Max(0, _portableProcess.WorkingSet64);
                }
                catch (Exception failure) when (failure is InvalidOperationException or ObjectDisposedException)
                {
                    return 0;
                }
            }

            return 0;
        }
    }

    internal static SupervisedChildProcess Start(ProcessStartInfo startInfo) =>
        Start(startInfo, new SupervisedChildProcessOptions());

    internal static SupervisedChildProcess Start(
        ProcessStartInfo startInfo,
        SupervisedChildProcessOptions options)
    {
        ArgumentNullException.ThrowIfNull(startInfo);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(startInfo.FileName);

        if (startInfo.UseShellExecute)
        {
            throw new ArgumentException(
                "SupervisedChildProcess requires ProcessStartInfo.UseShellExecute = false.",
                nameof(startInfo));
        }

        if (options.ShouldDrainStdout && !startInfo.RedirectStandardOutput)
        {
            throw new ArgumentException(
                "Draining standard output requires ProcessStartInfo.RedirectStandardOutput = true.",
                nameof(options));
        }

        if (options.ShouldDrainStderr && !startInfo.RedirectStandardError)
        {
            throw new ArgumentException(
                "Draining standard error requires ProcessStartInfo.RedirectStandardError = true.",
                nameof(options));
        }

        return OperatingSystem.IsWindows()
            ? StartWindows(startInfo, options)
            : StartPortable(startInfo, options);
    }

    internal bool TryGetExitCode(out int exitCode)
    {
        if (HasExited && _exitTcs.Task.IsCompletedSuccessfully)
        {
            exitCode = Volatile.Read(ref _exitCode);
            return true;
        }

        exitCode = 0;
        return false;
    }

    internal Task<int> WaitForExitAsync(CancellationToken cancellationToken = default) =>
        cancellationToken.CanBeCanceled
            ? _exitTcs.Task.WaitAsync(cancellationToken)
            : _exitTcs.Task;

    /// <summary>
    /// Terminates the process tree (including its Windows Job Object) and awaits process exit and
    /// any owned pipe drains. Shared across concurrent callers, idempotent, and non-cancellable.
    /// </summary>
    internal Task TerminateAndWaitAsync()
    {
        lock (_lifecycleLock)
        {
            _terminateTask ??= TerminateCoreAsync();
            return _terminateTask;
        }
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync()
    {
        Task disposeTask;
        lock (_lifecycleLock)
        {
            _disposeTask ??= DisposeCoreAsync();
            disposeTask = _disposeTask;
        }

        return new ValueTask(disposeTask);
    }

    private async Task TerminateCoreAsync()
    {
        if (OperatingSystem.IsWindows())
        {
            // Always terminate and dispose the job BEFORE awaiting pipe drains, even if the root
            // process already exited: a descendant in the job may still hold inherited pipe ends.
            _job?.Terminate(1);

            if (_windowsHandle is not null && !_windowsHandle.IsClosed && !HasExited)
            {
                try
                {
                    _ = TerminateProcess(_windowsHandle, 1);
                }
                catch (ObjectDisposedException)
                {
                }
            }

            _job?.Dispose();

            await _exitTcs.Task.ConfigureAwait(false);
        }
        else if (_portableProcess is not null)
        {
            try
            {
                if (!_portableProcess.HasExited)
                {
                    _portableProcess.Kill(entireProcessTree: true);
                }
            }
            catch (Exception failure) when (failure is InvalidOperationException or NotSupportedException or Win32Exception)
            {
            }

            try
            {
                await _portableProcess.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
                CompleteExit(_portableProcess.ExitCode);
            }
            catch (Exception failure) when (failure is InvalidOperationException or ObjectDisposedException)
            {
                CompleteExit(-1);
            }
        }

        // Now that the job and process tree are terminated, every child-held pipe write end is
        // closing, so awaiting owned drains observes EOF without hanging.
        if (StdoutDrain is not null)
        {
            await StdoutDrain.DisposeAsync().ConfigureAwait(false);
        }

        if (StderrDrain is not null)
        {
            await StderrDrain.DisposeAsync().ConfigureAwait(false);
        }
    }

    private async Task DisposeCoreAsync()
    {
        try
        {
            await TerminateAndWaitAsync().ConfigureAwait(false);
        }
        finally
        {
            Volatile.Write(ref _disposed, 1);

            _registeredWait?.Unregister(null);
            _registeredWait = null;

            _waitHandle?.Dispose();
            _waitHandle = null;

            _standardInput?.Dispose();
            _ownedStdoutReader?.Dispose();
            _ownedStderrReader?.Dispose();
            _job?.Dispose();
            _windowsHandle?.Dispose();
            _portableProcess?.Dispose();
        }
    }

    private void AttachWindowsExitWait()
    {
        if (_windowsHandle is null)
        {
            return;
        }

        _waitHandle = ProcessWaitHandle.Create(_windowsHandle);
        _registeredWait = ThreadPool.RegisterWaitForSingleObject(
            _waitHandle,
            static (state, _) => ((SupervisedChildProcess)state!).CompleteWindowsExit(),
            this,
            Timeout.InfiniteTimeSpan,
            executeOnlyOnce: true);
    }

    private void CompleteWindowsExit()
    {
        var code = -1;
        if (_windowsHandle is not null)
        {
            try
            {
                if (!_windowsHandle.IsClosed && GetExitCodeProcess(_windowsHandle, out var raw))
                {
                    code = unchecked((int)raw);
                }
            }
            catch (ObjectDisposedException)
            {
            }
        }

        CompleteExit(code);
    }

    private void CompleteExit(int exitCode)
    {
        if (Interlocked.Exchange(ref _exitFired, 1) != 0)
        {
            return;
        }

        Volatile.Write(ref _exitCode, exitCode);
        _exitTcs.TrySetResult(exitCode);

        var registered = Interlocked.Exchange(ref _registeredWait, null);
        registered?.Unregister(null);

        EventHandler? handlers;
        lock (_lifecycleLock)
        {
            _exitedNotified = true;
            handlers = _exitedHandlers;
            _exitedHandlers = null;
        }

        handlers?.Invoke(this, EventArgs.Empty);
    }

    private static SupervisedChildProcess StartPortable(
        ProcessStartInfo startInfo,
        SupervisedChildProcessOptions options)
    {
        var process = new Process
        {
            StartInfo = startInfo,
            EnableRaisingEvents = true,
        };

        var exitedTcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        process.Exited += (_, _) =>
        {
            try
            {
                exitedTcs.TrySetResult(process.ExitCode);
            }
            catch (InvalidOperationException)
            {
                exitedTcs.TrySetResult(-1);
            }
        };

        if (!process.Start())
        {
            process.Dispose();
            throw new InvalidOperationException($"Could not start '{startInfo.FileName}'.");
        }

        var supervised = new SupervisedChildProcess(
            process.Id,
            windowsHandle: null,
            portableProcess: process,
            job: null,
            standardInput: startInfo.RedirectStandardInput ? process.StandardInput : null,
            standardOutput: startInfo.RedirectStandardOutput ? process.StandardOutput : null,
            standardError: startInfo.RedirectStandardError ? process.StandardError : null,
            options);

        _ = exitedTcs.Task.ContinueWith(
            static (completed, state) =>
            {
                var target = (SupervisedChildProcess)state!;
                target.CompleteExit(completed.IsCompletedSuccessfully ? completed.Result : -1);
            },
            supervised,
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);

        if (process.HasExited)
        {
            supervised.CompleteExit(process.ExitCode);
        }

        return supervised;
    }
}
