using Rodel.Inference.Core;

namespace Rodel.Inference.Server;

/// <summary>A model in the store, ready to be handed to the scheduler.</summary>
/// <param name="Id">Its identity, name and digest together.</param>
/// <param name="Path">Where the weights are on disk.</param>
internal readonly record struct LocatedModel(ModelId Id, string Path);

/// <summary>
/// Turns the model name in a request into something that can actually be loaded.
/// </summary>
/// <remarks>
/// The daemon only serves what is already in the store. Downloading several gigabytes because a
/// chat request named something unfamiliar would turn one mistyped model into a long stall with no
/// way to see what is happening; pulling stays an explicit act.
/// </remarks>
internal static class ModelLocator
{
    /// <summary>
    /// Finds a stored model by the name a caller used.
    /// </summary>
    /// <param name="context">The store to search.</param>
    /// <param name="name">The model reference as written by the caller.</param>
    /// <param name="cancellationToken">Cancels reading the manifest.</param>
    /// <returns>The model, or null when it is not in the store.</returns>
    public static async ValueTask<LocatedModel?> LocateAsync(
        CommandContext context,
        string name,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);

        if (!ModelReference.TryParse(name, out var reference))
        {
            return null;
        }

        var manifest = await context.Store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            return null;
        }

        var digest = manifest.GetModelLayer().Digest;
        if (!context.Store.Blobs.Contains(digest))
        {
            return null;
        }

        return new LocatedModel(
            new ModelId { Name = reference.ToString(), Digest = digest },
            context.Store.Blobs.GetPath(digest));
    }
}
