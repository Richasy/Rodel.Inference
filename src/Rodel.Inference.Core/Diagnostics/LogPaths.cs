// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Decides where the daemon writes its log.
/// </summary>
/// <remarks>
/// <para>
/// Two locations, because two accounts write them. A Windows service runs as
/// <c>NT AUTHORITY\LocalService</c>, whose <c>%LOCALAPPDATA%</c> resolves under
/// <c>C:\Windows\ServiceProfiles</c> — a directory a user cannot reasonably find, which is the same
/// reason the discovery note moved to <c>%ProgramData%</c> (ADR 0009). A foreground run belongs in
/// the user's own profile, where it needs no privilege to create.
/// </para>
/// <para>
/// One shared file for both would be worse than two: LM Studio
/// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/69">#69</see> is every
/// instance on a machine writing to one path, where the first account to start owns the file and
/// every later account's writes fail silently.
/// </para>
/// <para>
/// Which one is in effect is never guessed at: <c>rin doctor</c> prints both and marks the one this
/// process would use. Not being able to find the log at all is the most common logging complaint
/// upstream — ollama <see href="https://github.com/ollama/ollama/issues/967">#967</see> and
/// <see href="https://github.com/ollama/ollama/issues/10136">#10136</see>.
/// </para>
/// </remarks>
public static class LogPaths
{
    /// <summary>The directory a service writes to, readable by anyone who needs to send it.</summary>
    public static string ServiceDirectory { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
        "Rodel.Inference",
        "logs");

    /// <summary>The directory a foreground or embedded run writes to.</summary>
    public static string UserDirectory { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Rodel.Inference",
        "logs");

    /// <summary>The log file for a given host.</summary>
    /// <param name="isService">Whether this process was launched by the Service Control Manager.</param>
    /// <returns>The absolute path of the current log file.</returns>
    public static string FileFor(bool isService)
        => Path.Combine(isService ? ServiceDirectory : UserDirectory, "rin.log");
}
