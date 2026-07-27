namespace Rodel.Inference.Core;

/// <summary>A model in the store, ready to be handed to the scheduler.</summary>
/// <param name="Id">Its identity, name and digest together.</param>
/// <param name="Path">Where the weights are on disk.</param>
public readonly record struct LocatedModel(ModelId Id, string Path);

/// <summary>
/// Turns the model name in a request into something that can actually be loaded.
/// </summary>
/// <remarks>
/// <para>
/// Only what is already in the store is served. Downloading several gigabytes because a chat
/// request named something unfamiliar would turn one mistyped model into a long stall with no way
/// to see what is happening; pulling stays an explicit act.
/// </para>
/// <para>
/// This sits in Core rather than beside the HTTP surface because the answer must be identical
/// whether a request arrived over the wire or was made in-process by an embedded engine. Two copies
/// of this rule would be two definitions of what "the model exists" means.
/// </para>
/// </remarks>
public static class ModelLocator
{
    /// <summary>
    /// Finds a stored model by the name a caller used.
    /// </summary>
    /// <param name="store">The store to search.</param>
    /// <param name="name">The model reference as written by the caller.</param>
    /// <param name="cancellationToken">Cancels reading the manifest.</param>
    /// <returns>The model, or null when it is not in the store.</returns>
    public static async ValueTask<LocatedModel?> LocateAsync(
        ModelStore store,
        string name,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(store);

        if (!ModelReference.TryParse(name, out var reference))
        {
            return null;
        }

        var manifest = await store.ReadAsync(reference, cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            return null;
        }

        var digest = manifest.GetModelLayer().Digest;
        if (!manifest.Layers.All(layer => store.Blobs.Contains(layer.Digest)))
        {
            // Every shard, not just the first. A split model missing a later shard cannot load, and
            // reporting it as present would move the failure to load time with nothing pointing at
            // the cause.
            return null;
        }

        return new LocatedModel(
            new ModelId { Name = reference.ToString(), Digest = digest },
            SplitModel.GetLoadPath(store.Layout, store.Blobs, manifest));
    }
}
