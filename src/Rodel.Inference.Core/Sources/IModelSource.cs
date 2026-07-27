namespace Rodel.Inference.Core;

/// <summary>
/// A model registry the engine can resolve, search and download from.
/// </summary>
/// <remarks>
/// <para>
/// Acquisition is a first-party responsibility rather than something delegated to the inference
/// worker. <c>llama-server</c> can fetch from Hugging Face but has no ModelScope support, so
/// delegating would leave users who depend on ModelScope unserved. The worker only ever receives a
/// local path. See ADR 0002 D4.
/// </para>
/// <para>
/// Implementations must be safe for concurrent use.
/// </para>
/// </remarks>
public interface IModelSource
{
    /// <summary>Which registry this is.</summary>
    ModelSourceId Id { get; }

    /// <summary>
    /// Reads a repository's metadata and file listing.
    /// </summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The artifact description, or null when the repository does not exist.</returns>
    ValueTask<ModelArtifact?> GetArtifactAsync(string repository, CancellationToken cancellationToken = default);

    /// <summary>
    /// Searches the registry.
    /// </summary>
    /// <param name="query">Free-text query.</param>
    /// <param name="limit">Maximum number of results.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>Matching repositories, most downloaded first.</returns>
    ValueTask<IReadOnlyList<ModelSearchResult>> SearchAsync(
        string query,
        int limit = 20,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Reads only which model a repository declares as its base.
    /// </summary>
    /// <remarks>
    /// Distinct from <see cref="GetArtifactAsync"/> because walking a base chain needs the
    /// declaration and nothing else, while reading a full artifact also lists every file in the
    /// repository. Measured while building the index, that second request is the difference between
    /// a crawl that finishes in minutes and one that does not.
    /// </remarks>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>The declared base, or null when none is declared or the repository is unknown.</returns>
    ValueTask<string?> GetBaseModelAsync(string repository, CancellationToken cancellationToken = default);

    /// <summary>
    /// Lists the registry's most downloaded GGUF repositories.
    /// </summary>
    /// <remarks>
    /// Ordering by downloads decides only which repositories are <em>looked at</em>, never which
    /// are admitted: admission is structural, and popularity demonstrably surfaces modified
    /// derivatives first. Measured while writing ADR 0002, the hub's second most downloaded GGUF
    /// repository for one model family was an "Uncensored" variant ahead of the genuine one.
    /// </remarks>
    /// <param name="limit">Maximum number of repositories to return.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <returns>Repositories, most downloaded first.</returns>
    ValueTask<IReadOnlyList<ModelListing>> ListAsync(
        int limit,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Builds the download address for one file at an immutable revision.
    /// </summary>
    /// <param name="repository">Repository path, as <c>owner/name</c>.</param>
    /// <param name="revision">The immutable revision to download from.</param>
    /// <param name="filePath">Path within the repository.</param>
    /// <returns>The download address.</returns>
    Uri GetDownloadUri(string repository, string revision, string filePath);

    /// <summary>
    /// Measures how reachable this registry is from the current network.
    /// </summary>
    /// <remarks>
    /// Automatic source selection measures rather than geolocating: inferring a user's location
    /// from their address is both unreliable and presumptuous, whereas a latency probe answers the
    /// question that actually matters.
    /// </remarks>
    /// <param name="cancellationToken">Cancels the probe.</param>
    /// <returns>Round-trip time, or null when the registry is unreachable.</returns>
    ValueTask<TimeSpan?> ProbeAsync(CancellationToken cancellationToken = default);
}
