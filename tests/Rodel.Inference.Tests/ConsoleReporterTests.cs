// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ConsoleReporterTests
{
    private static (ConsoleReporter Reporter, StringWriter Output) Create(bool interactive = false)
    {
        var writer = new StringWriter();
        return (new ConsoleReporter(writer, interactive), writer);
    }

    [TestMethod]
    public void Report_NeverDrawsALowerPercentageThanItAlreadyHas()
    {
        // A transfer can legitimately restart from zero — a server that ignores a range request
        // answers with the whole body — but a percentage that falls reads as lost work. ollama
        // #8484 is 32 reactions on exactly that.
        var (reporter, output) = Create();

        reporter.Report(new DownloadProgress("model.gguf", 600, 1000));
        reporter.Report(new DownloadProgress("model.gguf", 0, 1000));
        reporter.Report(new DownloadProgress("model.gguf", 100, 1000));

        var lines = output.ToString()
            .Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);

        Assert.AreEqual(1, lines.Length, output.ToString());
        StringAssert.Contains(lines[0], "60%");
    }

    [TestMethod]
    public void Report_StartsOverForTheNextFile()
    {
        // Each shard of a split model is its own transfer, so the high-water mark is per file.
        var (reporter, output) = Create();

        reporter.Report(new DownloadProgress("shard-00001-of-00002.gguf", 1000, 1000));
        reporter.Report(new DownloadProgress("shard-00002-of-00002.gguf", 0, 1000));

        var text = output.ToString();

        StringAssert.Contains(text, "shard-00001-of-00002.gguf");
        StringAssert.Contains(text, "shard-00002-of-00002.gguf");
    }

    [TestMethod]
    public void Report_WritesEveryTenthPercentWhenRedirected()
    {
        // A redirected stream gets whole lines rather than redraws, so a CI log stays readable.
        var (reporter, output) = Create();

        for (var completed = 0L; completed <= 1000; completed += 10)
        {
            reporter.Report(new DownloadProgress("model.gguf", completed, 1000));
        }

        var lines = output.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);

        Assert.AreEqual(11, lines.Length, "0 through 100 inclusive");
    }

    [TestMethod]
    public void Report_IgnoresProgressWithNoKnownTotal()
    {
        var (reporter, output) = Create();

        reporter.Report(new DownloadProgress("model.gguf", 100, null));

        Assert.AreEqual(string.Empty, output.ToString());
    }

    [TestMethod]
    public void Report_WritesNoEscapeSequences_WhenTheStreamIsRedirected()
    {
        // `rin pull … > log.txt` must not end up holding terminal control codes. ollama #16785 /
        // #16840 is that defect, still open: a redirected run writes `\x1b[<n>D` and `\x1b[K` into
        // the file because the width lookup fails and it draws anyway.
        var (reporter, output) = Create();

        for (var completed = 0L; completed <= 1000; completed += 10)
        {
            reporter.Report(new DownloadProgress("model.gguf", completed, 1000));
        }

        Assert.IsFalse(output.ToString().Contains('\u001b'), output.ToString());
    }

    [TestMethod]
    public void Section_And_Detail_WriteNoEscapeSequences_WhenRedirected()
    {
        var (reporter, output) = Create();

        reporter.Section("Plan");
        reporter.Detail("weights 409 MB + KV 96 MB");
        reporter.Warning("models path is not ASCII");
        reporter.Failure("the worker did not start");

        Assert.IsFalse(output.ToString().Contains('\u001b'), output.ToString());
    }

    /// <summary>CI capability enrichment must not override the application's explicit redirected-output contract.</summary>
    [TestMethod]
    [DoNotParallelize]
    public void RedirectedOutput_RemainsPlainTextUnderGitHubActionsEnrichment()
    {
        var previous = Environment.GetEnvironmentVariable("GITHUB_ACTIONS");
        try
        {
            Environment.SetEnvironmentVariable("GITHUB_ACTIONS", "true");
            var (reporter, output) = Create();
            reporter.Section("Plan");
            reporter.Warning("A model needs more memory.");
            reporter.Report(new DownloadProgress("model.gguf", 100, 100));
            Assert.IsFalse(output.ToString().Contains('\u001b'), output.ToString());
            Assert.IsFalse(reporter.Console.Profile.Capabilities.Ansi);
            Assert.IsFalse(reporter.Console.Profile.Capabilities.Interactive);
        }
        finally { Environment.SetEnvironmentVariable("GITHUB_ACTIONS", previous); }
    }

    [TestMethod]
    public void Detail_KeepsSquareBrackets_ThatMarkupWouldOtherwiseClaim()
    {
        // Details carry paths, versions and backend text; `[` is ordinary there and Spectre's
        // markup language claims it. Unescaped, the line is either mangled or the render throws.
        var (reporter, output) = Create();

        reporter.Detail("device [0] reported 6.1 GB");
        reporter.Failure("payload [cuda] is missing");

        StringAssert.Contains(output.ToString(), "[0]");
        StringAssert.Contains(output.ToString(), "[cuda]");
    }

    [TestMethod]
    public void DownloadProgress_ReportsSynchronouslyInOrderBeforeEndProgress()
    {
        // Progress<T> marshals callbacks to the ThreadPool, allowing late progress writes to
        // interleave with or trail subsequent completion output. The synchronous sink runs inline.
        var (reporter, output) = Create(interactive: false);
        var sink = reporter.DownloadProgress();

        for (var step = 0; step <= 10; step++)
        {
            sink.Report(new DownloadProgress("weights.gguf", step * 100L, 1000L));
        }

        reporter.EndProgress();
        reporter.Detail("sha256 verified");

        var lines = output.ToString()
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n', StringSplitOptions.RemoveEmptyEntries);

        Assert.AreEqual(12, lines.Length, output.ToString());
        StringAssert.Contains(lines[0], "0%");
        StringAssert.Contains(lines[10], "100%");
        StringAssert.Contains(lines[11], "sha256 verified");
    }
}
