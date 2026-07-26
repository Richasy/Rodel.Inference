namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>What was found when a downloaded payload archive was checked.</summary>
internal enum PayloadIntegrity
{
    /// <summary>The bytes are what upstream published.</summary>
    Verified,

    /// <summary>Upstream published no digest, so there is nothing to check against.</summary>
    NoDigest,

    /// <summary>The published digest is not a digest this project will act on.</summary>
    MalformedDigest,

    /// <summary>The transfer ended before the declared size.</summary>
    ShortTransfer,

    /// <summary>The bytes arrived intact in length and are not the published content.</summary>
    DigestMismatch,
}

/// <summary>The outcome of checking one payload archive, and what to tell the user.</summary>
/// <param name="Outcome">What was found.</param>
/// <param name="Explanation">One sentence naming the problem and what usually causes it.</param>
internal sealed record PayloadCheck(PayloadIntegrity Outcome, string Explanation)
{
    /// <summary>Whether the archive may be extracted and executed.</summary>
    public bool Verified => Outcome is PayloadIntegrity.Verified;
}

/// <summary>
/// Decides whether a downloaded llama.cpp release archive is what upstream published.
/// </summary>
/// <remarks>
/// <para>
/// This matters more here than anywhere else in the project: the archive contains
/// <c>llama-server.exe</c>, and the next thing that happens to it is that this daemon
/// <em>executes</em> it. Until now nothing checked it at all, and there is no signature to fall back
/// on — measured on this machine, the shipped <c>llama-server.exe</c> reports <c>NotSigned</c>.
/// </para>
/// <para>
/// <b>The digest comes from a different place than the bytes.</b> Upstream publishes no
/// <c>SHA256SUMS</c> asset — measured against release <c>b10107</c>, all 25 assets are archives and
/// none is a checksum or a signature — so a hash shipped <em>alongside</em> the archive is not
/// available and would not be worth much anyway, since whoever could replace the archive could
/// replace the hash beside it. What is available is the <c>digest</c> field GitHub's release API
/// returns per asset, which arrives from <c>api.github.com</c> while the archive arrives from the
/// release CDN. That is the same shape package managers rely on: verify the hash the <em>index</em>
/// stated, not one the artifact carried.
/// </para>
/// <para>
/// The outcomes are separated because the remedies are. A short transfer is a dropped connection and
/// retrying fixes it; a length-correct mismatch is content that was rewritten in flight, and
/// retrying against the same proxy usually will not. ollama's entire user-facing message for the
/// second case is "digest mismatch, file must be downloaded again"
/// (<a href="https://github.com/ollama/ollama/issues/941">#941</a>, 46 reactions and still open),
/// which tells somebody behind a rewriting proxy to do the one thing that cannot help.
/// </para>
/// </remarks>
internal static class PayloadVerification
{
    private const string Algorithm = "sha256";
    private const int HexLength = 64;

    /// <summary>
    /// Checks a completed download against what the release API declared.
    /// </summary>
    /// <param name="declaredDigest">The digest from the release API, such as <c>sha256:abc…</c>.</param>
    /// <param name="declaredSize">The size the release API declared.</param>
    /// <param name="actualDigest">The digest computed while the bytes were being written.</param>
    /// <param name="actualSize">How many bytes actually arrived.</param>
    /// <returns>The outcome and its explanation.</returns>
    public static PayloadCheck Check(
        string? declaredDigest,
        long declaredSize,
        string actualDigest,
        long actualSize)
    {
        ArgumentNullException.ThrowIfNull(actualDigest);

        if (string.IsNullOrWhiteSpace(declaredDigest))
        {
            return new PayloadCheck(
                PayloadIntegrity.NoDigest,
                "the release does not publish a digest for this asset, so the download cannot be verified");
        }

        if (!IsWellFormed(declaredDigest))
        {
            // Attacker-influenced input: it comes from a remote API and decides whether native code
            // is executed. Anything that is not exactly this project's one algorithm is refused
            // rather than interpreted.
            return new PayloadCheck(
                PayloadIntegrity.MalformedDigest,
                $"the release declared '{Describe(declaredDigest)}', which is not a {Algorithm} digest");
        }

        // Checked before the digest, and this ordering is the point. A digest comparison cannot tell
        // a truncated download from a rewritten one, and reporting corruption for a dropped
        // connection sends the user looking for a problem that is not there.
        if (declaredSize > 0 && actualSize < declaredSize)
        {
            return new PayloadCheck(
                PayloadIntegrity.ShortTransfer,
                $"the transfer ended after {actualSize} of {declaredSize} bytes");
        }

        if (!Matches(declaredDigest, actualDigest))
        {
            return new PayloadCheck(
                PayloadIntegrity.DigestMismatch,
                $"expected {Normalize(declaredDigest)} but the {actualSize} bytes received hash to "
                + $"{Normalize(actualDigest)}");
        }

        return new PayloadCheck(PayloadIntegrity.Verified, $"verified against {Normalize(declaredDigest)}");
    }

    /// <summary>
    /// Whether a declared digest is one this project will act on.
    /// </summary>
    /// <param name="digest">The digest as published.</param>
    /// <returns><see langword="true"/> for exactly <c>sha256:</c> plus 64 hex characters.</returns>
    public static bool IsWellFormed(string? digest)
    {
        if (digest is null || digest.Length != Algorithm.Length + 1 + HexLength)
        {
            return false;
        }

        if (!digest.StartsWith(Algorithm, StringComparison.OrdinalIgnoreCase) || digest[Algorithm.Length] != ':')
        {
            return false;
        }

        foreach (var c in digest.AsSpan(Algorithm.Length + 1))
        {
            if (c is not (>= '0' and <= '9' or >= 'a' and <= 'f' or >= 'A' and <= 'F'))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Lower-cases a well-formed digest so two spellings of the same value compare equal.</summary>
    /// <param name="digest">The digest.</param>
    /// <returns>The digest in canonical form.</returns>
    public static string Normalize(string digest)
    {
        ArgumentNullException.ThrowIfNull(digest);
        return digest.ToLowerInvariant();
    }

    private static bool Matches(string declared, string actual) =>
        string.Equals(declared, actual, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Renders an untrusted digest for a message without letting it run away with the output.
    /// </summary>
    /// <param name="digest">The value as published.</param>
    /// <returns>A bounded, single-line rendering.</returns>
    private static string Describe(string digest)
    {
        var single = digest.ReplaceLineEndings(" ").Trim();
        return single.Length <= 80 ? single : single[..80] + "…";
    }
}
