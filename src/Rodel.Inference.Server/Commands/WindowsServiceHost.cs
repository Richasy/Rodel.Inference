// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Server;

/// <summary>
/// What the daemon needs to know about being hosted by the Service Control Manager.
/// </summary>
/// <remarks>
/// <para>
/// Running as a service is measurably viable here, which is not what the prior art suggests. Both
/// comparable products avoid it: ollama ships no service installer and its maintainer answers
/// <a href="https://github.com/ollama/ollama/issues/4658">#4658</a> with "we do not currently offer
/// an installer that registers a system service… you can use NSSM", and Microsoft's Foundry Local
/// runs in the user's context rather than through the SCM. The usual explanation is that a Session-0
/// service cannot reach a WDDM GPU.
/// </para>
/// <para>
/// Measured on this machine (RTX 4090, llama.cpp b10107, gemma-embedding 0.3B Q8_0,
/// <c>llama-bench -p 32 -n 16 -r 1</c>):
/// </para>
/// <list type="table">
///   <item><description>interactive session 1, user account: CUDA, 5111 t/s prefill, 598 t/s decode</description></item>
///   <item><description>session 0, <c>NT AUTHORITY\SYSTEM</c>: CUDA, 5194 t/s, 635 t/s</description></item>
///   <item><description>session 0, <c>NT AUTHORITY\LocalService</c>: CUDA, 4545 t/s, 613 t/s</description></item>
/// </list>
/// <para>
/// So the session is not the barrier, and least privilege is not either — which is why the service
/// runs as <c>LocalService</c> rather than as <c>LocalSystem</c>. An interactive session was logged
/// on throughout, and the "nobody is logged in" case cannot be measured without logging out; the
/// accelerator is therefore probed at run time and reported rather than assumed.
/// </para>
/// </remarks>
internal static class WindowsServiceHost
{
    /// <summary>The name the service is registered under.</summary>
    /// <remarks>
    /// Taken from <see cref="DaemonEndpoint"/> rather than spelled here, because the tray has to
    /// name the same service to query it and two copies would eventually disagree.
    /// </remarks>
    public const string ServiceName = DaemonEndpoint.WindowsServiceName;

    /// <summary>What Services.msc shows.</summary>
    public const string DisplayName = "Rodel.Inference";

    /// <summary>The account the service logs on as.</summary>
    /// <remarks>
    /// Least privilege, and measured rather than assumed: <c>LocalService</c> reaches CUDA in
    /// session 0 on this machine. It cannot read the store without being granted access, which is
    /// why installation grants it explicitly — a service that cannot read its own models is
    /// Foundry Local <a href="https://github.com/microsoft/Foundry-Local/issues/433">#433</a>.
    /// </remarks>
    public const string Account = @"NT AUTHORITY\LocalService";

    /// <summary>
    /// Whether a path sits inside somebody's user profile, where a service account cannot read.
    /// </summary>
    /// <param name="path">The path to check.</param>
    /// <returns>True when a service account would be refused access.</returns>
    /// <remarks>
    /// <c>LocalService</c> reaches <c>Program Files</c> and <c>Windows</c> because it is a member of
    /// <c>BUILTIN\Users</c>, and a user profile deliberately does not grant that group anything. An
    /// executable left in one therefore registers as a service without complaint and then fails to
    /// start with "Access is denied", naming nothing. <c>C:\Users\Public</c> is excluded because it
    /// is the one profile directory that is shared on purpose.
    /// </remarks>
    public static bool IsInsideUserProfile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var profile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        var root = Path.GetDirectoryName(profile);
        if (root is null)
        {
            return false;
        }

        var full = Path.GetFullPath(path);
        if (!full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        var shared = Path.Combine(root, "Public") + Path.DirectorySeparatorChar;
        return !full.StartsWith(shared, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Builds the command line the SCM will launch.
    /// </summary>
    /// <param name="executablePath">The absolute path to this executable.</param>
    /// <param name="settings">What the service should serve.</param>
    /// <returns>A fully quoted command line.</returns>
    /// <remarks>
    /// <para>
    /// Every path is absolute and baked in here rather than resolved later. A service's working
    /// directory is <c>C:\Windows\System32</c>, its environment is machine scope only — a variable a
    /// user exported into their shell is invisible to it — and <c>%LOCALAPPDATA%</c> for a service
    /// account is inside its own profile, so a daemon left to resolve its own defaults would quietly
    /// download models into the system profile. That is ollama
    /// <a href="https://github.com/ollama/ollama/issues/2551">#2551</a>, 39 reactions.
    /// </para>
    /// <para>
    /// Baking them into the command line deliberately avoids inventing a machine-wide configuration
    /// file. The command line is already the highest tier of the existing precedence list, so this
    /// adds no tier and nothing new can disagree with anything. Resolving at install time is the
    /// same move <c>rin config set --home</c> made: ambiguity settled when a value is written cannot
    /// come back when it is read.
    /// </para>
    /// </remarks>
    public static string BuildCommandLine(string executablePath, ServiceSettings settings)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(executablePath);
        ArgumentNullException.ThrowIfNull(settings);

        var line = new StringBuilder();
        line.Append(Quote(executablePath)).Append(" serve");
        line.Append(" --host ").Append(Quote(settings.Host));
        line.Append(" --port ").Append(settings.Port.ToString(CultureInfo.InvariantCulture));
        line.Append(" --models-dir ").Append(Quote(settings.ModelsPath));
        line.Append(" --runtimes-dir ").Append(Quote(settings.RuntimesPath));

        if (settings.ApiKey is { Length: > 0 } key)
        {
            line.Append(" --api-key ").Append(Quote(key));
        }

        return line.ToString();
    }

    /// <summary>
    /// Quotes one argument for a Windows command line.
    /// </summary>
    /// <param name="value">The raw value.</param>
    /// <returns>The value, quoted and escaped.</returns>
    /// <remarks>
    /// Always quoted, never conditionally. A store path containing a space is ordinary, and a
    /// command line that is correct only for paths without one fails on exactly the machines where
    /// nobody is watching the console.
    /// </remarks>
    private static string Quote(string value)
    {
        var result = new StringBuilder("\"");
        var slashes = 0;
        foreach (var character in value)
        {
            if (character == '\\')
            {
                slashes++;
                continue;
            }

            result.Append('\\', character == '"' ? slashes * 2 + 1 : slashes);
            result.Append(character);
            slashes = 0;
        }

        return result.Append('\\', slashes * 2).Append('"').ToString();
    }
}

/// <summary>What a registered service was pinned to.</summary>
/// <param name="Host">The interface to bind.</param>
/// <param name="Port">The port to listen on.</param>
/// <param name="ModelsPath">The absolute models directory.</param>
/// <param name="RuntimesPath">The absolute backend payload directory.</param>
/// <param name="ApiKey">The token callers must present, if any.</param>
internal sealed record ServiceSettings(
    string Host,
    int Port,
    string ModelsPath,
    string RuntimesPath,
    string? ApiKey)
{
    /// <summary>Where a client on this machine reaches this service.</summary>
    public Uri Endpoint => DaemonEndpoint.ToConnectable(
        System.Net.IPAddress.TryParse(Host.Trim().Trim('[', ']'), out var address)
            ? address
            : System.Net.IPAddress.Loopback,
        Port);
}
