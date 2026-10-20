using System.Security.Cryptography;
using System.Text;

using Rodel.Inference.Core;

namespace Rodel.Inference;

/// <summary>Resolves caller-owned GGUF artifacts without acquisition, store writes or backend inspection.</summary>
internal static class LocalModelFiles
{
    /// <summary>Records the bytes behind an explicit local binding; llama.cpp still validates and loads the model.</summary>
    /// <param name="artifacts">Absolute GGUF weights and optional projector paths.</param>
    /// <param name="cancellationToken">Cancels reading the artifacts.</param>
    /// <returns>The scheduler identity and unchanged source locations.</returns>
    public static async ValueTask<LocatedModel> ResolveAsync(
        ModelArtifacts artifacts,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        if (artifacts.Format != ModelArtifactFormat.Gguf
            || !Path.IsPathFullyQualified(artifacts.ModelPath)
            || artifacts.ProjectorPath is { } projector && !Path.IsPathFullyQualified(projector))
        {
            throw new ArgumentException("Local chat artifacts require absolute GGUF file paths.", nameof(artifacts));
        }

        var normalized = artifacts with
        {
            ModelPath = Path.GetFullPath(artifacts.ModelPath),
            ProjectorPath = artifacts.ProjectorPath is { } path ? Path.GetFullPath(path) : null,
        };

        try
        {
            var digest = await HashAsync(normalized.ModelPath, cancellationToken).ConfigureAwait(false);
            if (normalized.ProjectorPath is { } projectorPath)
            {
                var projectorDigest = await HashAsync(projectorPath, cancellationToken).ConfigureAwait(false);
                digest = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(digest + ":" + projectorDigest)));
            }

            return new LocatedModel(
                new ModelId { Name = normalized.ModelPath, Digest = "sha256:" + digest.ToLowerInvariant() },
                normalized);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new ModelLoadException(new InferenceError(
                error is FileNotFoundException or DirectoryNotFoundException
                    ? InferenceErrorKind.ModelNotFound
                    : InferenceErrorKind.ModelLoadFailed,
                $"The selected local model files could not be read: {error.Message}"), error);
        }
    }

    private static async Task<string> HashAsync(string path, CancellationToken cancellationToken)
    {
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            65536, FileOptions.Asynchronous | FileOptions.SequentialScan);
        return Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false));
    }
}
