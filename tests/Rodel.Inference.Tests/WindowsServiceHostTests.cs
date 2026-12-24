// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// The command line a registered service is launched with.
/// </summary>
/// <remarks>
/// <para>
/// Asserted as data, with no Service Control Manager involved. What can go wrong here is a quoting
/// mistake or a missing path, and neither needs a service to reproduce — but both are invisible
/// until a machine with a space in a path fails at boot with nobody watching a console.
/// </para>
/// <para>
/// The paths matter more than they look. A service's working directory is <c>System32</c>, it sees
/// machine-scope environment variables only, and its <c>%LOCALAPPDATA%</c> is inside its own
/// profile — so a service left to resolve its own defaults downloads models into the system profile,
/// which is ollama <see href="https://github.com/ollama/ollama/issues/2551">#2551</see>.
/// </para>
/// </remarks>
[TestClass]
public sealed class WindowsServiceHostTests
{
    private const string Exe = @"C:\Program Files\Rodel.Inference\rin.exe";

    private static ServiceSettings Settings(
        string models = @"D:\models",
        string runtimes = @"D:\runtimes",
        string? apiKey = null,
        int port = 11922,
        string host = "127.0.0.1")
        => new(host, port, models, runtimes, apiKey);

    [TestMethod]
    public void BuildCommandLine_LaunchesServe()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings());

        StringAssert.StartsWith(line, $"\"{Exe}\" serve");
    }

    /// <summary>
    /// Both paths are pinned. Leaving either to the service's own resolution puts it in the system
    /// profile, where the user cannot see it and where a multi-gigabyte model fills the system disk.
    /// </summary>
    [TestMethod]
    public void BuildCommandLine_PinsBothStorePaths()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings());

        Assert.Contains("--models-dir \"D:\\models\"", line);
        Assert.Contains("--runtimes-dir \"D:\\runtimes\"", line);
    }

    [TestMethod]
    public void BuildCommandLine_PinsTheBindingAndPort()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings(port: 9999, host: "0.0.0.0"));

        Assert.Contains("--host \"0.0.0.0\"", line);
        Assert.Contains("--port 9999", line);
    }

    [TestMethod]
    public void BuildCommandLine_OmitsTheApiKeyWhenThereIsNone()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings());

        Assert.IsFalse(line.Contains("--api-key", StringComparison.Ordinal));
    }

    [TestMethod]
    public void BuildCommandLine_CarriesTheApiKey()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings(apiKey: "s3cret token"));

        Assert.Contains("--api-key \"s3cret token\"", line);
    }

    /// <summary>
    /// Quoted unconditionally rather than only when a space is present. A store under
    /// <c>C:\Program Files</c> or a user profile with a space in it is ordinary, and a command line
    /// that is correct only for the paths a developer happens to have is one that fails at boot.
    /// </summary>
    [TestMethod]
    public void BuildCommandLine_QuotesAPathContainingSpaces()
    {
        var line = WindowsServiceHost.BuildCommandLine(
            Exe,
            Settings(models: @"C:\Users\Ada Lovelace\AppData\Local\Rodel.Inference\models"));

        Assert.Contains("--models-dir \"C:\\Users\\Ada Lovelace\\AppData\\Local\\Rodel.Inference\\models\"", line);
    }

    /// <summary>
    /// A trailing backslash would escape the closing quote and swallow the next argument, which
    /// turns a drive-root store into a command line that parses as something else entirely.
    /// </summary>
    [TestMethod]
    public void BuildCommandLine_EscapesATrailingBackslash()
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings(models: @"D:\"));

        Assert.Contains("--models-dir \"D:\\\\\"", line);
        Assert.Contains("--runtimes-dir", line);
    }

    /// <summary>A secret containing quotes or backslashes must reach the service process without being rewritten by argv parsing.</summary>
    [TestMethod]
    [DataRow("abc\"def", "\"abc\\\"def\"")]
    [DataRow("abc\\\"def\\", "\"abc\\\\\\\"def\\\\\"")]
    public void BuildCommandLine_PreservesQuotedApiKey(string key, string quoted)
    {
        var line = WindowsServiceHost.BuildCommandLine(Exe, Settings(apiKey: key));
        Assert.Contains("--api-key " + quoted, line);
    }

    [TestMethod]
    public void Settings_ReportAConnectableEndpoint()
    {
        // The service binds every interface; a client still has to dial a loopback address, and the
        // conversion happens where the value is written rather than where it is read.
        Assert.AreEqual(new Uri("http://127.0.0.1:11922"), Settings(host: "0.0.0.0").Endpoint);
        Assert.AreEqual(new Uri("http://127.0.0.1:9999"), Settings(port: 9999).Endpoint);
    }

    /// <summary>
    /// Least privilege, and measured rather than assumed: on this machine a session-0
    /// <c>LocalService</c> account reached CUDA at 4545 t/s prefill against 5111 t/s from an
    /// interactive session, so there is no reason to run the daemon as <c>LocalSystem</c>.
    /// </summary>
    [TestMethod]
    public void Account_IsNotAPrivilegedOne()
    {
        // A daemon that executes downloaded native binaries should not hold the most privileged
        // account on the machine. This fails if somebody reaches for LocalSystem to fix a
        // permission problem that granting access to the store would have solved.
        var privileged = new[] { @"NT AUTHORITY\SYSTEM", "LocalSystem", @".\Administrator" };

        CollectionAssert.DoesNotContain(privileged, WindowsServiceHost.Account);
        Assert.Contains("LocalService", WindowsServiceHost.Account);
    }

    /// <summary>
    /// The check that turns an opaque start failure into an actionable one. Registering an
    /// executable that lives in a user profile succeeds, and then the service fails to start with
    /// "Access is denied" naming nothing — because a service account reaches Program Files through
    /// <c>BUILTIN\Users</c>, which a user profile grants nothing to.
    /// </summary>
    [TestMethod]
    public void IsInsideUserProfile_RejectsAPathInsideAProfile()
    {
        var profile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

        Assert.IsTrue(WindowsServiceHost.IsInsideUserProfile(Path.Combine(profile, "source", "rin.exe")));
        Assert.IsTrue(WindowsServiceHost.IsInsideUserProfile(profile));
    }

    [TestMethod]
    public void IsInsideUserProfile_AcceptsAMachineWidePath()
    {
        var programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);

        Assert.IsFalse(WindowsServiceHost.IsInsideUserProfile(
            Path.Combine(programFiles, "Rodel.Inference", "rin.exe")));
    }

    /// <summary>The one profile directory that is shared on purpose.</summary>
    [TestMethod]
    public void IsInsideUserProfile_AcceptsThePublicProfile()
    {
        var root = Path.GetDirectoryName(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile))!;

        Assert.IsFalse(WindowsServiceHost.IsInsideUserProfile(Path.Combine(root, "Public", "rin.exe")));
    }
}
