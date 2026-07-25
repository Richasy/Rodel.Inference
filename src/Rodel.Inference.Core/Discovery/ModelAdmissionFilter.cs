using System.Text.RegularExpressions;

namespace Rodel.Inference.Core;

/// <summary>
/// Decides whether a repository may be recommended, using only structural tests over registry
/// metadata.
/// </summary>
/// <remarks>
/// <para>
/// This is the mechanism ADR 0002 D1 adopts instead of a curated list of good models. A curated
/// list would need an entry for every model ever released, would encode one person's taste, and
/// would be stale the day it shipped. These rules need no entries at all and keep working for
/// models that do not exist yet.
/// </para>
/// <para>
/// Ranking by popularity was measured and rejected: on Hugging Face the second most downloaded
/// Qwen3.6 GGUF repository was <c>HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive</c> at
/// 2,057,103 downloads, ahead of the faithful quantization. Popularity measures attention, not
/// fidelity.
/// </para>
/// <para>
/// <see cref="Evaluate"/> is a pure function: the caller supplies the base repository's metadata, so
/// admission can be tested exhaustively without a network.
/// </para>
/// </remarks>
public sealed partial class ModelAdmissionFilter
{
    /// <summary>
    /// Name fragments a quantizer may add beyond the base model's name.
    /// </summary>
    /// <remarks>
    /// This vocabulary is a slow-changing fact in the sense of ADR 0002 D0 — it describes
    /// quantization formats and packaging, not models — so compiling it in is safe. It is
    /// deliberately conservative: excluding a legitimate variant produces a missing entry that the
    /// exception table can add, whereas admitting an unknown token produces a wrong recommendation.
    /// </remarks>
    private static readonly HashSet<string> AllowedNameTokens = new(StringComparer.OrdinalIgnoreCase)
    {
        "gguf",
        "imatrix",
        "i1",
        "mtp",
        "qat",
    };

    private readonly HashSet<string> _excluded;

    /// <summary>Creates a filter.</summary>
    /// <param name="excludedRepositories">
    /// The exception table: repositories that fail the rules for a reason a human has reviewed.
    /// It handles edge cases rather than being the primary mechanism, so it does not grow with the
    /// ecosystem.
    /// </param>
    public ModelAdmissionFilter(IEnumerable<string>? excludedRepositories = null) =>
        _excluded = new HashSet<string>(excludedRepositories ?? [], StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Tests a repository for admission.
    /// </summary>
    /// <param name="candidate">The repository being considered.</param>
    /// <param name="baseArtifact">
    /// Metadata for the repository <paramref name="candidate"/> declares as its base, or null when
    /// it could not be resolved. Supplying it is the caller's job so this method stays pure.
    /// </param>
    /// <returns>The outcome, including a reason suitable for showing to a user.</returns>
    public AdmissionResult Evaluate(ModelArtifact candidate, ModelArtifact? baseArtifact)
    {
        ArgumentNullException.ThrowIfNull(candidate);

        if (_excluded.Contains(candidate.Repository))
        {
            return Reject(candidate, AdmissionRejection.Excluded, "listed in the exception table");
        }

        if (!candidate.ModelFiles.Any())
        {
            return Reject(candidate, AdmissionRejection.NoModelFile, "publishes no GGUF model file");
        }

        if (candidate.IsTerminal)
        {
            return Reject(
                candidate,
                AdmissionRejection.NoBaseModel,
                "declares no base model, so it is an original rather than a quantization");
        }

        if (candidate.Relation is not ModelRelation.Quantized)
        {
            return Reject(
                candidate,
                AdmissionRejection.NotAQuantization,
                $"relation to {candidate.BaseModel} is {candidate.Relation}, not a quantization");
        }

        // The decisive test. A base that is itself derived means the candidate quantizes somebody
        // else's fine-tune or merge, not an upstream original. One rule separates every faithful
        // quantization from every derivative without knowing any publisher.
        if (baseArtifact is not null && !baseArtifact.IsTerminal)
        {
            return Reject(
                candidate,
                AdmissionRejection.BaseIsDerived,
                $"base {candidate.BaseModel} is itself derived from {baseArtifact.BaseModel}");
        }

        var extra = FindNameExtension(candidate.Repository, candidate.BaseModel!);
        if (extra is not null)
        {
            return Reject(
                candidate,
                AdmissionRejection.NameNotMinimalExtension,
                $"name adds '{extra}' to the base name, which is not quantization vocabulary");
        }

        return new AdmissionResult(candidate.Repository, AdmissionRejection.None, "faithful quantization");
    }

    /// <summary>
    /// Returns the first name fragment that is not quantization vocabulary, or null when the
    /// candidate's name is a minimal extension of the base name.
    /// </summary>
    /// <remarks>
    /// This exists because the terminal-base test has one gap: a repository can declare a terminal
    /// base and still have modified the weights.
    /// <c>HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive</c> declares
    /// <c>Qwen/Qwen3.6-35B-A3B</c> and would otherwise be admitted; subtracting the base name
    /// leaves <c>Uncensored</c>, <c>HauhauCS</c> and <c>Aggressive</c>, none of which describe a
    /// quantization.
    /// <para>
    /// The base owner is allowed as a fragment because some quantizers flatten the base path into
    /// the name — bartowski publishes <c>bartowski/Ateron_Gemma-4-Novelist-Eclipse-31B-GGUF</c> for
    /// <c>Ateron/Gemma-4-Novelist-Eclipse-31B</c>.
    /// </para>
    /// </remarks>
    private static string? FindNameExtension(string candidateRepository, string baseRepository)
    {
        var candidateName = NamePart(candidateRepository);
        var baseName = NamePart(baseRepository);
        var baseOwner = OwnerPart(baseRepository);

        var at = candidateName.IndexOf(baseName, StringComparison.OrdinalIgnoreCase);
        if (at < 0)
        {
            // The candidate does not contain its own base's name at all, so nothing about it can
            // be verified by comparison.
            return candidateName;
        }

        var remainder = string.Concat(
            candidateName.AsSpan(0, at),
            " ",
            candidateName.AsSpan(at + baseName.Length));

        foreach (var segment in SegmentSeparators().Split(remainder))
        {
            if (segment.Length == 0)
            {
                continue;
            }

            // A quantization name contains underscores (Q4_K_M, IQ4_NL), so a segment is matched
            // whole before being split further. Splitting on underscore first would shatter
            // Q4_K_M into Q4, K and M, and the fragments would not match anything.
            if (IsAllowedToken(segment, baseOwner))
            {
                continue;
            }

            foreach (var token in segment.Split('_', StringSplitOptions.RemoveEmptyEntries))
            {
                if (!IsAllowedToken(token, baseOwner))
                {
                    return token;
                }
            }
        }

        return null;
    }

    private static bool IsAllowedToken(string token, string baseOwner)
    {
        if (AllowedNameTokens.Contains(token))
        {
            return true;
        }

        if (baseOwner.Length > 0 && token.Equals(baseOwner, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return QuantizationToken().IsMatch(token);
    }

    private static string NamePart(string repository)
    {
        var slash = repository.LastIndexOf('/');
        return slash < 0 ? repository : repository[(slash + 1)..];
    }

    private static string OwnerPart(string repository)
    {
        var slash = repository.LastIndexOf('/');
        return slash < 0 ? string.Empty : repository[..slash];
    }

    private static AdmissionResult Reject(ModelArtifact candidate, AdmissionRejection rejection, string detail) =>
        new(candidate.Repository, rejection, detail);

    /// <summary>
    /// Splits a repository name into segments. Underscore is deliberately not a separator here:
    /// quantization names contain it.
    /// </summary>
    [GeneratedRegex(@"[-.\s]+")]
    private static partial Regex SegmentSeparators();

    /// <summary>
    /// Matches a GGUF quantization or storage type: <c>Q4_K_M</c>, <c>IQ4_NL</c>, <c>Q8_0</c>,
    /// <c>BF16</c>, <c>F32</c>, <c>TQ1_0</c>.
    /// </summary>
    [GeneratedRegex(@"^(I?Q\d+(_[A-Za-z0-9]+)*|TQ\d+_\d+|B?F\d{1,2})$", RegexOptions.IgnoreCase)]
    private static partial Regex QuantizationToken();
}
