// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>One variant a release offers this machine, and what is known about it.</summary>
/// <param name="Id">The payload identifier.</param>
/// <param name="Variant">
/// The backend token to pass to <c>--variant</c>, or <c>cpu</c> where the platform publishes no
/// token at all.
/// </param>
/// <param name="AssetName">The release asset this would download.</param>
/// <param name="SizeBytes">The size the release API declared.</param>
/// <param name="HasDigest">Whether the release published a digest to verify it against.</param>
/// <param name="Detected">Whether this machine reports the accelerator this variant targets.</param>
/// <param name="InstalledDirectory">Where it already is, or null when it is not installed.</param>
public sealed record BackendOffer(
    LlamaCppPayloadId Id,
    string Variant,
    string AssetName,
    long SizeBytes,
    bool HasDigest,
    bool Detected,
    string? InstalledDirectory)
{
    /// <summary>Whether it is already on disk.</summary>
    public bool IsInstalled => InstalledDirectory is not null;
}

/// <summary>
/// Works out which backend variants a release offers this machine.
/// </summary>
/// <remarks>
/// <para>
/// A pure function over a release's asset names, the machine's detected accelerators and the
/// payload directory listing, so the whole of it is testable on a machine with none of the hardware
/// involved — the rule ADR 0022 records for the ONNX selector, applied to the same question one
/// backend over.
/// </para>
/// <para>
/// It exists because there was no way to find out what a variant may be called. ollama's
/// <c>OLLAMA_LLM_LIBRARY</c> has the same shape and no such listing, which is
/// <a href="https://github.com/ollama/ollama/issues/3891">#3891</a> — somebody who wanted to force
/// a backend and could not discover the strings it accepts.
/// </para>
/// </remarks>
public static class BackendCatalogue
{
    /// <summary>
    /// Lists the variants a release publishes for a platform, best first.
    /// </summary>
    /// <param name="assetNames">Every asset name the release publishes.</param>
    /// <param name="candidates">
    /// The candidates this machine resolves to, in preference order. Used to mark what was detected
    /// and to order the result.
    /// </param>
    /// <param name="assetSize">Reads an asset's declared size.</param>
    /// <param name="assetDigest">Reads an asset's published digest, or null when it has none.</param>
    /// <param name="installed">Directories of payloads already on disk, by identifier.</param>
    /// <param name="os">The platform token to keep, for example <c>win</c>.</param>
    /// <param name="arch">The architecture token to keep, for example <c>x64</c>.</param>
    /// <returns>The offers, detected candidates first and in candidate order, then the rest.</returns>
    public static IReadOnlyList<BackendOffer> Offers(
        IEnumerable<string> assetNames,
        IReadOnlyList<LlamaCppPayloadId> candidates,
        Func<string, long> assetSize,
        Func<string, string?> assetDigest,
        IReadOnlyDictionary<LlamaCppPayloadId, string> installed,
        string os,
        string arch)
    {
        ArgumentNullException.ThrowIfNull(assetNames);
        ArgumentNullException.ThrowIfNull(candidates);
        ArgumentNullException.ThrowIfNull(assetSize);
        ArgumentNullException.ThrowIfNull(assetDigest);
        ArgumentNullException.ThrowIfNull(installed);

        var offers = new List<BackendOffer>();
        var names = assetNames.ToArray();
        candidates = LlamaCppPayloadResolver.RefreshCandidates(
            candidates,
            names.Select(name => LlamaCppPayloadId.TryParseAssetName(name, out _, out var id) ? id : default),
            publishedOnly: true);

        foreach (var name in names)
        {
            if (!LlamaCppPayloadId.TryParseAssetName(name, out _, out var id))
            {
                continue;
            }

            // Another platform's archive is not an option this machine has, and listing it would
            // invite somebody to pin a variant that can never be installed here.
            if (!string.Equals(id.Os, os, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(id.Arch, arch, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            offers.Add(new BackendOffer(
                id,
                string.IsNullOrEmpty(id.Backend) ? "cpu" : id.Backend,
                name,
                assetSize(name),
                assetDigest(name) is { Length: > 0 },
                candidates.Contains(id),
                installed.TryGetValue(id, out var directory) ? directory : null));
        }

        // Candidate order first, because it is this machine's own answer and the reader is choosing
        // against it. Everything else follows by size, ascending: the remaining choice is usually
        // "I need something the probe did not detect", and the cheapest download that could serve
        // is the one to see first.
        return
        [
            .. offers
                .OrderBy(offer => IndexOf(candidates, offer.Id))
                .ThenBy(offer => offer.SizeBytes)
        ];
    }

    private static int IndexOf(IReadOnlyList<LlamaCppPayloadId> candidates, LlamaCppPayloadId id)
    {
        for (var i = 0; i < candidates.Count; i++)
        {
            if (candidates[i] == id)
            {
                return i;
            }
        }

        return int.MaxValue;
    }
}
