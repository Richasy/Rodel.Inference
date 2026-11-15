// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
/// <remarks>Creates a filter.</remarks>
/// <param name="excludedRepositories">
/// The exception table: repositories that fail the rules for a reason a human has reviewed.
/// It handles edge cases rather than being the primary mechanism, so it does not grow with the
/// ecosystem.
/// </param>
public sealed partial class ModelAdmissionFilter(IEnumerable<string>? excludedRepositories = null)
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

    private readonly HashSet<string> _excluded = new(excludedRepositories ?? [], StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Tests a repository for admission.
    /// </summary>
    /// <param name="candidate">The repository being considered.</param>
    /// <param name="baseChain">
    /// The repository <paramref name="candidate"/> declares as its base, followed by each
    /// successive base, ending at the root of the chain. Empty when nothing was declared. Supplying
    /// it is the caller's job so this method stays pure.
    /// </param>
    /// <returns>The outcome, including a reason suitable for showing to a user.</returns>
    public AdmissionResult Evaluate(ModelArtifact candidate, IReadOnlyList<string> baseChain)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(baseChain);

        var names = EvaluateNames(candidate.Repository, candidate.BaseModel, candidate.Relation);
        if (!names.IsAdmitted)
        {
            return names;
        }

        if (!candidate.ModelFiles.Any())
        {
            return Reject(candidate, AdmissionRejection.NoModelFile, "publishes no GGUF model file");
        }

        return EvaluateProvenance(candidate.Repository, baseChain);
    }

    /// <summary>
    /// Applies every test that needs nothing but the candidate's own listing entry.
    /// </summary>
    /// <remarks>
    /// Separated because it costs no network request at all, and a crawl that runs it first rejects
    /// the overwhelming majority of candidates before paying for anything. Measured while building
    /// the index, walking every candidate's base chain first made a crawl of three hundred
    /// repositories take over twelve minutes; running these tests first removes most of that work.
    /// </remarks>
    /// <param name="repository">The candidate repository, as <c>owner/name</c>.</param>
    /// <param name="baseModel">The base it declares, or null.</param>
    /// <param name="relation">How it declares it relates to that base.</param>
    /// <returns>The outcome.</returns>
    public AdmissionResult EvaluateNames(string repository, string? baseModel, ModelRelation relation)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);

        if (_excluded.Contains(repository))
        {
            return new AdmissionResult(repository, AdmissionRejection.Excluded, "listed in the exception table");
        }

        if (string.IsNullOrEmpty(baseModel))
        {
            return new AdmissionResult(
                repository,
                AdmissionRejection.NoBaseModel,
                "declares no base model, so it is an original rather than a quantization");
        }

        if (relation is not ModelRelation.Quantized)
        {
            return new AdmissionResult(
                repository,
                AdmissionRejection.NotAQuantization,
                $"relation to {baseModel} is {relation}, not a quantization");
        }

        var extra = FindNameExtension(repository, baseModel);
        return extra is not null
            ? new AdmissionResult(
                repository,
                AdmissionRejection.NameNotMinimalExtension,
                $"name adds '{extra}' to the base name, which is not quantization vocabulary")
            : new AdmissionResult(repository, AdmissionRejection.None, "faithful quantization");
    }

    /// <summary>
    /// Tests that the base model is an original rather than somebody else's derivative.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Measured correction to ADR 0002 D1.</b> This test previously required the declared base to
    /// be <em>terminal</em> — to declare no base of its own. Against the live hub that rejects
    /// almost everything anybody runs, because publishers derive their own instruction-tuned
    /// releases from their own pre-training checkpoints. Five of twelve popular bases were not
    /// terminal: <c>Qwen/Qwen3.5-4B</c> declares <c>base_model:finetune:Qwen/Qwen3.5-4B-Base</c>,
    /// <c>google/gemma-4-12B-it</c> declares <c>base_model:finetune:google/gemma-4-12B</c>, and so
    /// on. The rule would have excluded the models the index exists to name.
    /// </para>
    /// <para>
    /// Following the chain to its root and requiring the <em>owner</em> never to change keeps every
    /// rejection the terminal test was written for. Verified against nine chains read from the hub:
    /// the first-party tunes above are admitted, while
    /// <c>prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v1</c> (owner changes to <c>Qwen</c>),
    /// <c>Jackrong/Qwopus3.6-35B-A3B-v1</c> (through <c>unsloth</c> to <c>Qwen</c>) and
    /// <c>rinna/llama-3-youko-8b</c> (to <c>meta-llama</c>) are all rejected.
    /// </para>
    /// <para>
    /// The whole chain is needed rather than one hop: an organisation's fine-tune of its own
    /// fine-tune of somebody else's model looks first-party until the second hop.
    /// </para>
    /// </remarks>
    /// <param name="repository">The candidate repository.</param>
    /// <param name="baseChain">The declared base, then each successive base.</param>
    /// <returns>The outcome.</returns>
    public static AdmissionResult EvaluateProvenance(string repository, IReadOnlyList<string> baseChain)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        ArgumentNullException.ThrowIfNull(baseChain);

        if (baseChain.Count == 0)
        {
            return new AdmissionResult(
                repository,
                AdmissionRejection.NoBaseModel,
                "declares no base model, so it is an original rather than a quantization");
        }

        var owner = OwnerPart(baseChain[0]);
        foreach (var hop in baseChain)
        {
            if (!OwnerPart(hop).Equals(owner, StringComparison.OrdinalIgnoreCase))
            {
                return new AdmissionResult(
                    repository,
                    AdmissionRejection.BaseIsThirdParty,
                    $"base {baseChain[0]} is derived from {hop}, which another publisher owns, so "
                    + "it is somebody's variant rather than an original model");
            }
        }

        return new AdmissionResult(repository, AdmissionRejection.None, "faithful quantization");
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
    /// Derives the short name for a model from the base it was quantized from.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The alias names the <em>model</em>, not whoever packaged it, so every faithful quantization
    /// of one model collapses to one name and the choice between them is a tie-break rather than a
    /// naming decision.
    /// </para>
    /// <para>
    /// It must be safe in a URL path segment and in a model reference: no slash and no colon.
    /// ollama <see href="https://github.com/ollama/ollama/issues/13715">#13715</see> is a model id
    /// containing slashes that <c>GET /v1/models</c> lists and <c>/v1/models/{id}</c> then cannot
    /// fetch, because the router reads them as path separators.
    /// </para>
    /// </remarks>
    /// <param name="baseRepository">The base model, as <c>owner/name</c>.</param>
    /// <returns>The alias, or null when the name does not yield a usable one.</returns>
    public static string? DeriveAlias(string baseRepository)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseRepository);

        var alias = NamePart(baseRepository).ToLowerInvariant();
        return AliasShape().IsMatch(alias) ? alias : null;
    }

    /// <summary>
    /// Ranks repositories that derived the same alias, lowest first.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every candidate here has already passed the structural tests, so the choice is between
    /// quantizations of the <em>same</em> weights. A publisher's own GGUF release wins first,
    /// because it is the one it tests against.
    /// </para>
    /// <para>
    /// <b>Then the shortest name wins, ahead of downloads.</b> Measured on the first real crawl,
    /// <c>qwen3.6-27b</c> resolved to <c>unsloth/Qwen3.6-27B-MTP-GGUF</c> — a multi-token-prediction
    /// build with 3,012,575 downloads against the plain <c>unsloth/Qwen3.6-27B-GGUF</c> at 750,162.
    /// Both are admitted and both are the same weights, but somebody typing the model's name means
    /// the model, not a variant of it. Preferring the name that adds least is the same rule
    /// admission already applies, used to choose rather than to reject.
    /// </para>
    /// <para>
    /// The last key is the repository name, so the result is a total order. ollama's eviction victim
    /// came from Go's map iteration and "varied across runs and platforms"
    /// (<see href="https://github.com/ollama/ollama/pull/10185">#10185</see>); an index that is not
    /// reproducible cannot be diffed, and a diff is the only way anybody would review it.
    /// </para>
    /// </remarks>
    /// <param name="repository">The candidate repository.</param>
    /// <param name="downloads">Its download count.</param>
    /// <param name="baseRepository">The base model the alias came from.</param>
    /// <returns>A sort key.</returns>
    public static (int Tier, int AddedCharacters, long NegatedDownloads, string Repository) RankForAlias(
        string repository,
        long downloads,
        string baseRepository)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseRepository);

        var owner = OwnerPart(repository);
        var preferred = PreferredQuantizers.FindIndex(
            q => q.Equals(owner, StringComparison.OrdinalIgnoreCase));

        var tier = owner.Equals(OwnerPart(baseRepository), StringComparison.OrdinalIgnoreCase)
            ? 0
            : preferred >= 0 ? 1 + preferred : 1 + PreferredQuantizers.Count;

        var added = Math.Max(0, NamePart(repository).Length - NamePart(baseRepository).Length);

        return (tier, added, -downloads, repository);
    }

    /// <summary>
    /// Quantizers preferred when the model's own publisher released no GGUF.
    /// </summary>
    /// <remarks>
    /// A tie-breaker, never a safety mechanism: everything in this list has already passed the
    /// structural tests, and so has everything not in it.
    /// </remarks>
    private static readonly List<string> PreferredQuantizers =
        ["unsloth", "ggml-org", "lmstudio-community", "bartowski"];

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

    /// <summary>What an alias may look like: lowercase, and safe in a URL and in a reference.</summary>
    [GeneratedRegex("^[a-z0-9][a-z0-9._-]*$", RegexOptions.CultureInvariant)]
    private static partial Regex AliasShape();
}
