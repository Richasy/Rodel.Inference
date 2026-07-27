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
}
