// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the behaviour of the file log a support ticket is built from.
/// </summary>
/// <remarks>
/// The caps are the point. ollama rolls only when the server restarts and says so in its own source
/// (<c>// TODO consider rotation based on size or time, not just every server invocation</c>), so a
/// long-lived daemon has one arbitrarily large file; llama.cpp truncates at every start instead,
/// which throws away the run that just failed.
/// </remarks>
[TestClass]
public sealed class FileLogTests
{
    private string _root = string.Empty;

    [TestInitialize]
    public void CreateRoot()
    {
        _root = Path.Combine(Path.GetTempPath(), "rodel-log-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_root);
    }

    [TestCleanup]
    public void RemoveRoot()
    {
        try
        {
            Directory.Delete(_root, recursive: true);
        }
        catch (IOException)
        {
            // A handle the operating system has not released yet is not a test failure.
        }
    }

    [TestMethod]
    public void Write_CreatesTheDirectoryItWasGiven()
    {
        // The service account cannot create its own log directory before the installer has, and a
        // foreground run has no installer at all.
        var path = Path.Combine(_root, "nested", "deeper", "rin.log");
        using var writer = new FileLogWriter(new FileLogOptions { Path = path });

        writer.Write("hello");

        Assert.IsNull(writer.Failure);
        Assert.IsTrue(File.Exists(path));
    }

    [TestMethod]
    public void Write_AppendsRatherThanTruncating()
    {
        // llama.cpp opens its log with "w" at every start, which loses the evidence from the run
        // that just crashed — the one run anybody wants to read.
        var path = Path.Combine(_root, "rin.log");

        using (var first = new FileLogWriter(new FileLogOptions { Path = path }))
        {
            first.Write("from the first run");
        }

        using (var second = new FileLogWriter(new FileLogOptions { Path = path }))
        {
            second.Write("from the second run");
        }

        var text = File.ReadAllText(path);
        StringAssert.Contains(text, "from the first run");
        StringAssert.Contains(text, "from the second run");
    }

    [TestMethod]
    public void Write_RollsWhenTheFileReachesTheCap()
    {
        var path = Path.Combine(_root, "rin.log");
        using var writer = new FileLogWriter(new FileLogOptions
        {
            Path = path,
            MaxBytes = 256,
            MaxGenerations = 3,
        });

        for (var i = 0; i < 40; i++)
        {
            writer.Write(new string('x', 64));
        }

        Assert.IsTrue(File.Exists(path), "the current file is always present");
        Assert.IsTrue(File.Exists(path + ".1"), "the previous generation is kept");
        Assert.IsTrue(new FileInfo(path).Length < 256 + 128, "the current file is bounded");
    }

    [TestMethod]
    public void Write_KeepsNoMoreThanTheGenerationCap()
    {
        // The cap is what stops a log filling a disk, which is the failure this file exists to
        // avoid causing while trying to make one easier to diagnose.
        var path = Path.Combine(_root, "rin.log");
        using var writer = new FileLogWriter(new FileLogOptions
        {
            Path = path,
            MaxBytes = 128,
            MaxGenerations = 2,
        });

        for (var i = 0; i < 200; i++)
        {
            writer.Write(new string('x', 64));
        }

        Assert.IsFalse(File.Exists(path + ".3"), "nothing beyond the cap survives");
        Assert.AreEqual(3, Directory.GetFiles(_root, "rin.log*").Length);
    }

    [TestMethod]
    public void Write_KeepsReportingTheChannelsHealthAcrossARoll()
    {
        // Failure is what `rin doctor` reads, and it used to be assigned once in the constructor
        // while Roll() discarded the result of reopening. A log that stopped receiving writes after
        // its first rotation would still have reported healthy.
        var path = Path.Combine(_root, "rin.log");
        using var writer = new FileLogWriter(new FileLogOptions
        {
            Path = path,
            MaxBytes = 128,
            MaxGenerations = 2,
        });

        for (var i = 0; i < 40; i++)
        {
            writer.Write(new string('x', 64));
        }

        writer.Write("after the roll");

        Assert.IsNull(writer.Failure, "reopening succeeded, so nothing should be reported");

        // Shared for reading and writing: the writer still holds the file, which is the whole point
        // of the log being tailable while the daemon runs.
        using var reader = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var text = new StreamReader(reader);

        StringAssert.Contains(
            text.ReadToEnd(),
            "after the roll",
            "a write after a roll has to reach the current file");
    }

    [TestMethod]
    public void Failure_IsReportedRatherThanThrown()
    {
        // A daemon that will not start because it cannot keep a diary is worse than one that starts
        // and says so. ollama #2147 is a service that crash-looped 151 times on a directory it
        // could not create.
        var occupied = Path.Combine(_root, "occupied");
        File.WriteAllText(occupied, "not a directory");

        using var writer = new FileLogWriter(new FileLogOptions
        {
            Path = Path.Combine(occupied, "rin.log"),
        });

        Assert.IsNotNull(writer.Failure);

        // And it still accepts writes without throwing.
        writer.Write("dropped");
    }

    [TestMethod]
    public void Provider_WritesTheLevelCategoryAndMessage()
    {
        var path = Path.Combine(_root, "rin.log");
        using (var provider = new FileLoggerProvider(new FileLogOptions { Path = path }))
        {
            var logger = provider.CreateLogger("Rodel.Inference.Test");
            logger.Log(LogLevel.Warning, new EventId(1104), "state", null, (_, _) => "worker is not held");
        }

        var line = File.ReadAllLines(path)[0];

        StringAssert.Contains(line, "warn");
        StringAssert.Contains(line, "Rodel.Inference.Test[1104]");
        StringAssert.Contains(line, "worker is not held");

        // UTC and sortable: a daemon's log is read on a different machine often enough that a local
        // timestamp is a question rather than a fact.
        StringAssert.Contains(line, "Z  ");
    }

    [TestMethod]
    public void Provider_HonoursItsMinimumLevel()
    {
        var path = Path.Combine(_root, "rin.log");
        using (var provider = new FileLoggerProvider(new FileLogOptions
        {
            Path = path,
            MinimumLevel = LogLevel.Warning,
        }))
        {
            var logger = provider.CreateLogger("Test");
            Assert.IsFalse(logger.IsEnabled(LogLevel.Information));
            logger.Log(LogLevel.Information, default, "state", null, (_, _) => "chatter");
            logger.Log(LogLevel.Error, default, "state", null, (_, _) => "the interesting one");
        }

        var text = File.ReadAllText(path);
        Assert.DoesNotContain("chatter", text);
        StringAssert.Contains(text, "the interesting one");
    }

    [TestMethod]
    public void Provider_WritesTheExceptionUnderTheMessage()
    {
        var path = Path.Combine(_root, "rin.log");
        using (var provider = new FileLoggerProvider(new FileLogOptions { Path = path }))
        {
            var logger = provider.CreateLogger("Test");
            logger.Log(
                LogLevel.Error,
                default,
                "state",
                new InvalidOperationException("the worker went away"),
                (_, _) => "launch failed");
        }

        var text = File.ReadAllText(path);
        StringAssert.Contains(text, "launch failed");
        StringAssert.Contains(text, "the worker went away");
    }

    [TestMethod]
    public void FileFor_SeparatesTheServiceFromTheUser()
    {
        // One shared file would be worse than two: LM Studio #69 is every account on a machine
        // writing to one path, where the first to start owns it and the rest fail silently.
        var service = LogPaths.FileFor(isService: true);
        var user = LogPaths.FileFor(isService: false);

        Assert.AreNotEqual(service, user);
        StringAssert.StartsWith(service, LogPaths.ServiceDirectory);
        StringAssert.StartsWith(user, LogPaths.UserDirectory);
        Assert.EndsWith("rin.log", service);
    }

    [TestMethod]
    public void ServiceDirectory_IsMachineWideNotUnderAServiceProfile()
    {
        // A service's own %LOCALAPPDATA% resolves under C:\Windows\ServiceProfiles, which is the
        // reason the discovery note moved to %ProgramData% in ADR 0009. The log has the same
        // audience: somebody who has to find it and send it.
        StringAssert.StartsWith(
            LogPaths.ServiceDirectory,
            Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData));

        Assert.DoesNotContain("ServiceProfiles", LogPaths.ServiceDirectory);
    }
}
