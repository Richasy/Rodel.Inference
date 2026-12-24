// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Rodel.Inference.Core;

/// <summary>A profile that could not be read, kept so that listing can report it rather than hide it.</summary>
/// <param name="Name">The profile's name.</param>
/// <param name="Path">The file it was read from.</param>
/// <param name="Error">Why it could not be read.</param>
public sealed record BrokenProfile(string Name, string Path, ProfileParseError Error)
{
    /// <summary>Renders the failure with the file that caused it.</summary>
    /// <returns>One sentence naming the file, the line and the problem.</returns>
    public string Describe() => Error.Describe(Path);
}

/// <summary>
/// The profiles on this machine, stored beside the models they run.
/// </summary>
/// <remarks>
/// <para>
/// Beside the models rather than next to <c>config.json</c>, because a Windows service runs as
/// <c>LocalService</c> and its <c>%LOCALAPPDATA%</c> is under <c>ServiceProfiles</c> — a profile
/// written to the user's configuration directory would be invisible to the daemon that has to
/// serve it. The model store is already granted read to the service account at install (ADR 0009),
/// and it already moves as a unit when <c>RODEL_INFERENCE_MODELS</c> moves.
/// </para>
/// <para>
/// A profile holds no bytes, so it is not a manifest and does not enter the content-addressed
/// store. Making a derived entry out of a model is ollama's arrangement, and it makes a created
/// model indistinguishable from a pulled one in the listing they share.
/// </para>
/// </remarks>
public sealed class ProfileStore
{

    /// <summary>Creates a store over the profiles directory of a model store.</summary>
    /// <param name="modelsPath">The models directory; profiles live in a subdirectory of it.</param>
    public ProfileStore(string modelsPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelsPath);
        Root = Path.Combine(modelsPath, "profiles");
    }

    /// <summary>Where profile documents are read from.</summary>
    public string Root { get; }

    /// <summary>The path a profile of this name is stored at.</summary>
    /// <param name="name">A valid profile name.</param>
    /// <returns>The absolute path of its document.</returns>
    public string GetPath(string name)
    {
        if (!IsValidName(name))
        {
            throw new ArgumentException($"'{name}' is not a valid profile name.", nameof(name));
        }

        return Path.Combine(Root, name + ProfileDocument.FileSuffix);
    }

    /// <summary>
    /// Whether a name may be used for a profile.
    /// </summary>
    /// <remarks>
    /// It becomes a file name and is compared against what a caller sends as a model id, so it is
    /// restricted to what is unambiguous in both: letters, digits, dot, dash and underscore. A
    /// separator or a colon is refused rather than sanitised, because a name that is silently
    /// changed is a name the author cannot find again.
    /// </remarks>
    /// <param name="name">The candidate name.</param>
    /// <returns>Whether it is usable.</returns>
    public static bool IsValidName([NotNullWhen(true)] string? name) =>
        name is { Length: > 0 and <= 64 } &&
        name[0] != '.' &&
        name.All(character =>
            char.IsAsciiLetterOrDigit(character) || character is '-' or '_' or '.');

    /// <summary>
    /// Reads every profile, and every document that failed to parse.
    /// </summary>
    /// <remarks>
    /// A broken document is returned rather than skipped. Dropping it silently would leave a
    /// profile that a caller can see in their editor and the tool cannot see at all, with nothing
    /// on screen to connect the two.
    /// </remarks>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The profiles that parsed and the documents that did not.</returns>
    public async ValueTask<(IReadOnlyList<InferenceProfile> Profiles, IReadOnlyList<BrokenProfile> Broken)>
        ListAsync(CancellationToken cancellationToken = default)
    {
        var profiles = new List<InferenceProfile>();
        var broken = new List<BrokenProfile>();

        if (!Directory.Exists(Root))
        {
            return (profiles, broken);
        }

        foreach (var path in Directory
            .EnumerateFiles(Root, "*" + ProfileDocument.FileSuffix)
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase))
        {
            cancellationToken.ThrowIfCancellationRequested();

            var name = Path.GetFileName(path)[..^ProfileDocument.FileSuffix.Length];
            if (!IsValidName(name))
            {
                broken.Add(new BrokenProfile(
                    name,
                    path,
                    new ProfileParseError(0, "The file name is not a valid profile name.")));
                continue;
            }

            string text;
            try
            {
                text = await File.ReadAllTextAsync(path, cancellationToken).ConfigureAwait(false);
            }
            catch (FileNotFoundException)
            {
                // Removed concurrently between directory enumeration and file read.
                continue;
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                broken.Add(new BrokenProfile(
                    name,
                    path,
                    new ProfileParseError(0, $"Could not read profile file: {failure.Message}")));
                continue;
            }

            if (ProfileDocument.TryParse(name, text, out var profile, out var error))
            {
                profiles.Add(profile);
            }
            else
            {
                broken.Add(new BrokenProfile(name, path, error));
            }
        }

        return (profiles, broken);
    }

    /// <summary>
    /// Reads one profile by name.
    /// </summary>
    /// <param name="name">The profile name.</param>
    /// <param name="error">Why it could not be read, when a document exists and does not parse.</param>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The profile, or null when no document of that name exists or it does not parse.</returns>
    public async ValueTask<InferenceProfile?> ReadAsync(
        string name,
        Action<ProfileParseError>? error = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsValidName(name))
        {
            return null;
        }

        var path = GetPath(name);
        if (!File.Exists(path))
        {
            return null;
        }

        var text = await File.ReadAllTextAsync(path, cancellationToken).ConfigureAwait(false);
        if (ProfileDocument.TryParse(name, text, out var profile, out var failure))
        {
            return profile;
        }

        error?.Invoke(failure);
        return null;
    }
}
