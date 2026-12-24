// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using Rodel.Inference.Server;
using System.Diagnostics;
using System.Text;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ServiceCommandTests
{
    private static readonly TimeSpan ProcessTestBudget = TimeSpan.FromSeconds(20);

    // ---- Shared binding validation across ServiceCommand and ServeCommand ----------------------

    [TestMethod]
    public async Task ServiceInstall_RefusesInvalidBindingsBeforeProvisioning()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        (string? Host, int Port, string? ApiKey, string ExpectedFragment)[] invalidCases =
        [
            ("not-an-ip", 11922, null, "not an IP address"),
            ("[::1]:11922", 11922, null, "not an IP address"),
            ("127.0.0.1", 0, null, "out of range"),
            ("127.0.0.1", -1, null, "out of range"),
            ("127.0.0.1", 65536, null, "out of range"),
            ("127.0.0.1", 11922, "   ", "blank whitespace"),
            ("0.0.0.0", 11922, null, "without an API key"),
            ("::", 11922, null, "without an API key"),
            ("192.168.1.50", 11922, string.Empty, "without an API key"),
        ];

        foreach (var (host, port, apiKey, expectedFragment) in invalidCases)
        {
            Assert.IsFalse(
                ServiceCommand.TryValidateInstallBinding(host, port, apiKey, out _, out var failure),
                $"Expected invalid binding: host='{host}', port={port}, apiKey='{apiKey}'");
            Assert.IsNotNull(failure);
            StringAssert.Contains(failure.Summary, expectedFragment);

            // InstallCoreAsync must reject immediately with exit code 2 before elevation or SCM.
            using var output = new StringWriter();
            var exit = await ServiceCommand.InstallCoreAsync(
                host,
                port,
                apiKey,
                new ConsoleReporter(output, interactive: false),
                CancellationToken.None);

            Assert.AreEqual(2, exit, $"host='{host}', port={port}: {output}");
            StringAssert.Contains(output.ToString(), expectedFragment);
        }
    }

    [TestMethod]
    public void ServiceInstall_AcceptsValidLoopbackAndAuthenticatedExposedBindings()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        Assert.IsTrue(ServiceCommand.TryValidateInstallBinding(null, 11922, null, out var defaultOpt, out _));
        Assert.AreEqual("127.0.0.1", defaultOpt.Address.ToString());
        Assert.AreEqual(11922, defaultOpt.Port);

        Assert.IsTrue(ServiceCommand.TryValidateInstallBinding("[::1]", 11922, null, out var ipv6Opt, out _));
        Assert.AreEqual("::1", ipv6Opt.Address.ToString());

        Assert.IsTrue(ServiceCommand.TryValidateInstallBinding("0.0.0.0", 9999, "secret", out var exposedOpt, out _));
        Assert.IsTrue(exposedOpt.IsExposed);
        Assert.AreEqual("secret", exposedOpt.ApiKey);
    }

    [TestMethod]
    public async Task ServeCommand_SharesBindingValidationAndPermitsDynamicPort()
    {
        Assert.IsTrue(ControlPlane.TryValidateBinding("127.0.0.1", 0, null, allowDynamicPort: true, out var dynamicOpt, out _));
        Assert.AreEqual(0, dynamicOpt.Port);

        foreach (var (host, port, apiKey, expectedFragment) in new (string?, int, string?, string)[]
        {
            ("not-an-ip", 11922, null, "not an IP address"),
            ("127.0.0.1", -1, null, "out of range"),
            ("127.0.0.1", 70000, null, "out of range"),
            ("0.0.0.0", 11922, null, "without an API key"),
            ("127.0.0.1", 11922, "   ", "blank whitespace"),
        })
        {
            using var output = new StringWriter();
            var exit = await ServeCommand.ExecuteCoreAsync(
                host,
                port,
                apiKey,
                modelsDirectory: null,
                runtimesDirectory: null,
                new ConsoleReporter(output, interactive: false),
                CancellationToken.None);

            Assert.AreEqual(2, exit, output.ToString());
            StringAssert.Contains(output.ToString(), expectedFragment);
        }
    }

    // ---- ServiceControl concurrent stdout/stderr draining, timeout & cancellation --------------

    [TestMethod]
    public async Task ServiceControl_ExecuteAsync_DrainsHeavyConcurrentStdoutAndStderrWithoutDeadlock()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        // Write > 64 KB to stderr BEFORE writing to stdout — sequential ReadToEnd() on stdout first
        // would deadlock indefinitely on Windows anonymous pipes.
        var script =
            "$chunk = 'E' * 512; "
            + "1..200 | ForEach-Object { [Console]::Error.WriteLine($chunk) }; "
            + "1..200 | ForEach-Object { [Console]::Out.WriteLine('O' * 512) }; "
            + "exit 0";

        var failure = await ServiceControl
            .ExecuteAsync("pwsh", ["-NoProfile", "-Command", script], ProcessTestBudget, CancellationToken.None)
            .WaitAsync(ProcessTestBudget);

        Assert.IsNull(failure, failure ?? string.Empty);
    }

    [TestMethod]
    public async Task ServiceControl_ExecuteAsync_StopsChildOnTimeoutAndCancellation()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var timeoutResult = await ServiceControl
            .ExecuteAsync(
                "cmd.exe",
                ["/c", "ping -n 60 127.0.0.1 >nul"],
                TimeSpan.FromMilliseconds(400),
                CancellationToken.None)
            .WaitAsync(ProcessTestBudget);

        Assert.IsNotNull(timeoutResult);
        StringAssert.Contains(timeoutResult, "did not finish");

        var readyDir = Path.Combine(Path.GetTempPath(), "rin-svc-cancel-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(readyDir);
        try
        {
            var readyFile = Path.Combine(readyDir, "ready.txt");
            var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var watcher = new FileSystemWatcher(readyDir, "ready.txt");
            watcher.Created += (_, _) => started.TrySetResult();
            watcher.EnableRaisingEvents = true;

            using var cts = new CancellationTokenSource();
            var script = $"[IO.File]::WriteAllText('{readyFile.Replace("'", "''", StringComparison.Ordinal)}', 'ok'); Start-Sleep -Seconds 60";
            var runTask = ServiceControl.ExecuteAsync(
                "pwsh",
                ["-NoProfile", "-Command", script],
                TimeSpan.FromSeconds(30),
                cts.Token);

            if (!File.Exists(readyFile))
            {
                await started.Task.WaitAsync(ProcessTestBudget);
            }

            cts.Cancel();

            await Assert.ThrowsAsync<OperationCanceledException>(() => runTask.WaitAsync(ProcessTestBudget));
        }
        finally
        {
            Directory.Delete(readyDir, recursive: true);
        }
    }

    // ---- ProbeCommand SupervisedChildProcess (ProcessJob + awaited exit) -----------------------

    [TestMethod]
    public async Task ProbeCommand_LaunchCoreAsync_SupervisesChildAndAttributesTimeoutAndCrash()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        // 1. Timeout: emits registration marker on stderr immediately via cmd.exe, then waits ->
        // terminated & awaited with culprit attributed.
        var hangStart = CreateCmdStartInfo(
            $">&2 echo {OnnxProbeRunner.RegistrationMarker}TestEp& ping -n 60 127.0.0.1 >nul");

        var hung = await ProbeCommand
            .LaunchCoreAsync(hangStart, TimeSpan.FromSeconds(1), CancellationToken.None)
            .AsTask()
            .WaitAsync(ProcessTestBudget);

        Assert.IsNull(hung.Capture);
        Assert.AreEqual("TestEp", hung.DiedRegistering);
        StringAssert.Contains(hung.Problem, "TestEp");

        // 2. Crash before JSON output: captures culprit provider and non-zero exit code.
        var crashStart = CreateCmdStartInfo(
            $">&2 echo {OnnxProbeRunner.RegistrationMarker}CrashEp& exit /b 7");

        var crashed = await ProbeCommand
            .LaunchCoreAsync(crashStart, ProcessTestBudget, CancellationToken.None)
            .AsTask()
            .WaitAsync(ProcessTestBudget);

        Assert.IsNull(crashed.Capture);
        Assert.AreEqual("CrashEp", crashed.DiedRegistering);
        StringAssert.Contains(crashed.Problem, "CrashEp");
        StringAssert.Contains(crashed.Problem, "7");

        // 3. Caller cancellation: waits for child startup signal, cancels, kills child tree, and
        // propagates OperationCanceledException.
        var readyDir = Path.Combine(Path.GetTempPath(), "rin-probe-cancel-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(readyDir);
        try
        {
            var readyFile = Path.Combine(readyDir, "ready.txt");
            var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var watcher = new FileSystemWatcher(readyDir, "ready.txt");
            watcher.Created += (_, _) => started.TrySetResult();
            watcher.EnableRaisingEvents = true;

            var script = $"[IO.File]::WriteAllText('{readyFile.Replace("'", "''", StringComparison.Ordinal)}', 'ok'); Start-Sleep -Seconds 60";
            var cancelStart = CreatePwshStartInfo(script);
            using var cts = new CancellationTokenSource();

            var runTask = ProbeCommand.LaunchCoreAsync(cancelStart, TimeSpan.FromSeconds(30), cts.Token).AsTask();
            if (!File.Exists(readyFile))
            {
                await started.Task.WaitAsync(ProcessTestBudget);
            }

            cts.Cancel();

            await Assert.ThrowsAsync<OperationCanceledException>(() => runTask.WaitAsync(ProcessTestBudget));
        }
        finally
        {
            Directory.Delete(readyDir, recursive: true);
        }
    }

    private static ProcessStartInfo CreateCmdStartInfo(string command)
    {
        var start = new ProcessStartInfo("cmd.exe")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        start.ArgumentList.Add("/c");
        start.ArgumentList.Add(command);
        return start;
    }

    private static ProcessStartInfo CreatePwshStartInfo(string script)
    {
        var start = new ProcessStartInfo("pwsh")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        start.ArgumentList.Add("-NoProfile");
        start.ArgumentList.Add("-Command");
        start.ArgumentList.Add(script);
        return start;
    }
}
