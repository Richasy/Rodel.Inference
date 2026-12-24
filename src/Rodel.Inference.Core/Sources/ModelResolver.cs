// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Core;

/// <summary>
/// Resolves a model reference to a repository and a specific quantization file.
/// </summary>
/// <remarks>
/// <para>
/// Resolution never depends on a curated catalogue, and <b>only a qualified reference resolves at
/// all</b>. A short name is a discovery aid rather than an address: it is whatever one crawl of a
/// third-party registry concluded, and it can name a different repository after the next refresh.
/// Nothing that runs a model is allowed to depend on that. See ADR 0002 D3.
/// </para>
/// <para>
/// This is the arrangement RamaLama reaches from the same position — it does not host models
/// either, and <c>transports/transport_factory.py</c> ends in a hard error for a name that is
/// neither an alias nor prefixed with a transport. Their own <c>shortnames.conf</c> is the reason
/// to go further and refuse aliases outright: its header calls the TheBloke repositories "legacy
/// and may be outdated" while <c>codellama</c> and <c>llama2</c> still point at them.
/// </para>
/// </remarks>
public sealed class ModelResolver
{
    private static readonly HashSet<string> SupportedStandaloneAudioCppFamilies = new(
        ["cosyvoice3", "voxcpm2"],
        StringComparer.Ordinal);

    private static readonly string[] Qwen3TtsFiles =
    [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "preprocessor_config.json",
        "speech_tokenizer/config.json",
        "speech_tokenizer/configuration.json",
        "speech_tokenizer/model.safetensors",
        "speech_tokenizer/preprocessor_config.json",
        "tokenizer_config.json",
        "vocab.json",
    ];

    private readonly IReadOnlyList<IModelSource> _sources;

    /// <summary>Creates a resolver.</summary>
    /// <param name="sources">Registries to resolve against, in preference order.</param>
    public ModelResolver(IReadOnlyList<IModelSource> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = sources;
    }

    /// <summary>Resolves an exact GGUF draft file under an explicit, separate stored tag.</summary>
    public async ValueTask<ModelResolution?> ResolveDraftAsync(
        ModelReference reference, string fileName, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentException.ThrowIfNullOrWhiteSpace(fileName);
        if (Path.IsPathRooted(fileName) || fileName.Split('/', '\\').Any(part => part is ".." or ".")
            || !fileName.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("A draft filename must be an exact repository-relative GGUF path.", nameof(fileName));
        }

        if (!reference.IsQualified || reference.Tag is null)
        {
            throw new ArgumentException("A draft acquisition requires a qualified repository and a separate explicit tag.", nameof(reference));
        }

        foreach (var source in SelectSources(reference.Source))
        {
            var artifact = await source.GetArtifactAsync(reference.Name, cancellationToken).ConfigureAwait(false);
            if (artifact is null)
            {
                continue;
            }

            var file = artifact.Files.SingleOrDefault(candidate => string.Equals(candidate.Path, fileName, StringComparison.Ordinal));
            if (file is null || !file.IsGguf || file.IsProjector
                || file.FileNameSpan.Contains("imatrix", StringComparison.OrdinalIgnoreCase)
                || GgufFileName.IsTrailingShard(file.Path))
            {
                throw new InvalidOperationException($"'{fileName}' is not an exact standalone GGUF draft or first shard in '{reference.Name}'.");
            }

            var inventory = ArtifactInventory.Build(artifact);
            var shards = inventory.ResolveShardsOrThrow(file, requireModelFile: false);
            if (await InspectAudioCppGgufAsync(source, artifact, shards[0], cancellationToken)
                    .ConfigureAwait(false) is { } draftAudioHeader)
            {
                throw new InvalidOperationException(
                    $"'{file.Path}' is an audio.cpp '{draftAudioHeader.Family}' package and cannot be "
                    + "acquired as a generation draft model.");
            }

            return new ModelResolution(source, artifact, file, shards, null);
        }

        return null;
    }

    /// <summary>
    /// Resolves a reference to a repository and the file to fetch.
    /// </summary>
    /// <remarks>
    /// A short name is refused rather than expanded. The refusal is a distinct outcome from a null
    /// return, which means the repository was not found in any registry: collapsing the two would
    /// tell somebody who typed a name the index does not carry that their repository does not
    /// exist.
    /// </remarks>
    /// <param name="reference">The reference to resolve.</param>
    /// <param name="cancellationToken">Cancels resolution.</param>
    /// <returns>The resolution, or null when the repository could not be found.</returns>
    /// <exception cref="InvalidOperationException">The reference is a short name.</exception>
    public async ValueTask<ModelResolution?> ResolveAsync(
        ModelReference reference,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);

        if (!reference.IsQualified)
        {
            throw new InvalidOperationException(
                $"'{reference}' is a short name, and short names are not executable. Name a "
                + "repository directly, as in hf:owner/repository:QUANT, or find one with "
                + $"'rin search {reference.Name}'.");
        }

        foreach (var source in SelectSources(reference.Source))
        {
            var artifact = await source.GetArtifactAsync(reference.Name, cancellationToken).ConfigureAwait(false);
            if (artifact is null)
            {
                continue;
            }

            if (await TryResolveAudioCppAsync(source, artifact, reference.Tag, cancellationToken)
                    .ConfigureAwait(false) is { } audioCpp)
            {
                return audioCpp;
            }

            if (string.Equals(
                artifact.BaseModel,
                "IndexTeam/IndexTTS-2.5",
                StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"'{artifact.Repository}' contains an IndexTTS 2.5 derivative but no valid "
                    + $"{AudioCppPackageMetadata.FileName}; refusing to route an audio.cpp package "
                    + "through another backend or bypass its license metadata.");
            }

            // An ONNX Runtime GenAI repository declares itself by carrying one or more
            // genai_config.json files; a GGUF repository never does. Build one inventory pass for
            // variants, GGUF candidates, shards, and projectors together.
            var inventory = ArtifactInventory.Build(artifact);
            var onnxVariants = inventory.OnnxVariants;
            var file = inventory.SelectModelFile(reference.Tag);
            if (onnxVariants.Count > 0)
            {
                var onnxMatches = reference.Tag is null
                    ? []
                    : onnxVariants
                        .Where(candidate => candidate.Leaf is { } leaf
                            && string.Equals(leaf, reference.Tag, StringComparison.OrdinalIgnoreCase))
                        .ToList();

                if (onnxMatches.Count > 1)
                {
                    return ResolveOnnx(source, artifact, reference.Tag, onnxVariants);
                }

                if (onnxMatches.Count == 1)
                {
                    if (file is not null)
                    {
                        throw new InvalidOperationException(
                            $"'{reference.Tag}' is ambiguous in '{artifact.Repository}': it names "
                            + $"both an ONNX Runtime GenAI variant at '{onnxMatches[0].Root}' and "
                            + $"the GGUF file '{file.Path}'. Use a repository that publishes one "
                            + "format under that tag.");
                    }

                    return BuildOnnx(source, artifact, onnxMatches[0]);
                }

                // A mixed repository keeps the existing GGUF behavior: an explicit quantization,
                // or the ordinary no-tag preference order, still selects GGUF. ONNX is selected
                // only by an exact variant leaf. When there is no GGUF candidate, the ONNX resolver
                // gives its precise missing/ambiguous/no-tag error.
                if (file is null)
                {
                    return ResolveOnnx(source, artifact, reference.Tag, onnxVariants);
                }
            }

            if (file is null)
            {
                // The repository exists and the quantization does not. Substituting a different one
                // would hand back weights the caller did not ask for, so this names what is there
                // instead — llama.cpp answers the same situation by listing the repository's GGUF
                // files (common/download.cpp, list_available_gguf_files).
                if (reference.Tag is { } requested)
                {
                    var available = inventory.ListQuantizations();
                    throw new InvalidOperationException(
                        $"'{artifact.Repository}' publishes no '{requested}' quantization. "
                        + (available.Count > 0
                            ? $"It has: {string.Join(", ", available)}."
                            : "It publishes no GGUF model file."));
                }

                continue;
            }

            var shards = inventory.ResolveShardsOrThrow(file, requireModelFile: true);
            if (await TryResolveStandaloneAudioCppGgufAsync(source, artifact, file, shards, reference.Tag, cancellationToken)
                    .ConfigureAwait(false) is { } audioGguf)
            {
                return audioGguf;
            }

            return new ModelResolution(source, artifact, file, shards, inventory.Projector);
        }

        return null;
    }

    /// <summary>
    /// Collects every shard of a split model, in order.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A split model is only loadable when all of its shards are present: the first one's header
    /// declares <c>split.count</c> and the loader rebuilds the rest of the names from it
    /// (<c>src/llama-model-loader.cpp:82</c>). Fetching the first alone produces a model that
    /// downloads cleanly, verifies cleanly and then fails at load time — which is the shape of
    /// ollama <see href="https://github.com/ollama/ollama/issues/5245">#5245</see>, its most
    /// requested import gap at 206 reactions.
    /// </para>
    /// <para>
    /// Strict validation requires exact directory, exact basename, exact count, and unique
    /// contiguous indices <c>1..N</c>.
    /// </para>
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <param name="primary">The file chosen for the requested quantization.</param>
    /// <returns>Every shard in index order, or just <paramref name="primary"/> when not split.</returns>
    public static IReadOnlyList<ModelFile> SelectShards(ModelArtifact artifact, ModelFile primary)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(primary);

        return ArtifactInventory.Build(artifact).ResolveShardsOrThrow(primary, requireModelFile: true);
    }

    /// <summary>
    /// Picks the quantization file to fetch.
    /// </summary>
    /// <remarks>
    /// A requested quantization is matched against the one the file name declares, not as a
    /// substring of the path. A substring match means <c>Q4_K</c> silently selects <c>Q4_K_M</c>,
    /// and a caller who asked for a specific quantization and got a different one has no way to
    /// tell. llama.cpp is stricter than a substring for the same reason — its pattern is
    /// <c>tag + "[.-]"</c>, requiring a separator (<c>common/download.cpp</c>,
    /// <c>find_best_model</c>) — and when nothing matches it lists what the repository does hold
    /// rather than substituting something.
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <param name="requested">The quantization the caller asked for, if any.</param>
    /// <returns>The chosen file, or null when nothing matched.</returns>
    public static ModelFile? SelectFile(ModelArtifact artifact, string? requested) =>
        ArtifactInventory.SelectFileSinglePass(artifact, requested);

    /// <summary>
    /// Lists the quantizations a repository publishes, for an error that names the alternatives.
    /// </summary>
    /// <param name="artifact">The repository.</param>
    /// <returns>Quantization names, in the order the registry listed them.</returns>
    public static IReadOnlyList<string> ListQuantizations(ModelArtifact artifact) =>
        ArtifactInventory.Build(artifact).ListQuantizations();

    /// <summary>The config file every ONNX Runtime GenAI model directory carries at its root.</summary>
    public const string OnnxConfigFileName = "genai_config.json";

    /// <summary>
    /// Finds every ONNX Runtime GenAI variant a repository publishes.
    /// </summary>
    /// <remarks>
    /// A candidate variant is an exact directory that holds a <c>genai_config.json</c>. The variant
    /// root is that directory, and the tag that selects it is the root's last path segment — so
    /// <c>cuda/cuda-int4-rtn-block-32/genai_config.json</c> is the variant <c>cuda-int4-rtn-block-32</c>.
    /// </remarks>
    /// <param name="artifact">The repository.</param>
    /// <returns>The variants, by root in a stable order; empty when the repository publishes none.</returns>
    public static IReadOnlyList<OnnxVariantCandidate> FindOnnxVariants(ModelArtifact artifact) =>
        ArtifactInventory.Build(artifact).OnnxVariants;

    /// <summary>
    /// Resolves an ONNX Runtime GenAI reference to a variant, refusing rather than guessing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A tag names a variant by its leaf directory. With no tag and more than one variant, the
    /// reference is refused with the leaves listed — the choice is never made on hardware or
    /// popularity, exactly as a short name is refused rather than expanded. With a tag that names no
    /// variant, the alternatives are listed. A tag that matches two variants under different parents
    /// is ambiguous and cannot be distinguished, because a tag carries no slash — so the full roots
    /// are listed.
    /// </para>
    /// </remarks>
    private static ModelResolution ResolveOnnx(
        IModelSource source,
        ModelArtifact artifact,
        string? tag,
        IReadOnlyList<OnnxVariantCandidate> variants)
    {
        if (tag is null)
        {
            if (variants.Count == 1)
            {
                return BuildOnnx(source, artifact, variants[0]);
            }

            throw new InvalidOperationException(
                $"'{artifact.Repository}' publishes {variants.Count} ONNX Runtime GenAI variants; name one "
                + $"as a tag. Available: {DescribeLeaves(variants)}. For example: "
                + $"rin pull hf:{artifact.Repository}:{variants.First(v => v.Leaf is not null).Leaf}");
        }

        var matches = variants
            .Where(v => v.Leaf is { } leaf && string.Equals(leaf, tag, StringComparison.OrdinalIgnoreCase))
            .ToList();

        return matches.Count switch
        {
            1 => BuildOnnx(source, artifact, matches[0]),
            0 => throw new InvalidOperationException(
                $"'{artifact.Repository}' publishes no ONNX Runtime GenAI variant named '{tag}'. "
                + $"Available: {DescribeLeaves(variants)}."),
            _ => throw new InvalidOperationException(
                $"'{tag}' is ambiguous in '{artifact.Repository}': it names {matches.Count} variants under "
                + "different directories, and a tag cannot contain '/'. Full roots: "
                + $"{string.Join(", ", matches.Select(m => m.Root))}."),
        };
    }

    private static ModelResolution BuildOnnx(
        IModelSource source,
        ModelArtifact artifact,
        OnnxVariantCandidate variant)
    {
        var files = artifact.Files
            .Where(f => IsUnderRoot(f.Path.Replace('\\', '/'), variant.Root))
            .OrderBy(f => f.Path.Replace('\\', '/'), StringComparer.Ordinal)
            .ToList();

        var config = files.First(f =>
            LastSegment(f.Path.Replace('\\', '/')).Equals(OnnxConfigFileName, StringComparison.OrdinalIgnoreCase));

        return ModelResolution.ForDirectory(
            source,
            artifact,
            ModelArtifactFormat.OnnxGenAiDirectory,
            new DirectoryModelResolution(variant.Root, variant.Leaf, null, files, config));
    }

    private static async ValueTask<ModelResolution?> TryResolveAudioCppAsync(
        IModelSource source,
        ModelArtifact artifact,
        string? tag,
        CancellationToken cancellationToken)
    {
        var packageFiles = artifact.Files
            .Where(file => string.Equals(
                file.Path.Replace('\\', '/'),
                AudioCppPackageMetadata.FileName,
                StringComparison.OrdinalIgnoreCase))
            .ToList();
        if (packageFiles.Count > 1)
        {
            throw new InvalidOperationException(
                $"'{artifact.Repository}' publishes more than one {AudioCppPackageMetadata.FileName}.");
        }

        if (packageFiles.Count == 1)
        {
            if (tag is not null)
            {
                throw new InvalidOperationException(
                    $"'{artifact.Repository}' is an audio.cpp package selected as a whole and accepts no tag.");
            }

            return await ResolveAudioCppPackageAsync(
                    source,
                    artifact,
                    packageFiles[0],
                    artifact.Files.ToDictionary(
                        file => file.Path.Replace('\\', '/'),
                        StringComparer.OrdinalIgnoreCase),
                    cancellationToken)
                .ConfigureAwait(false);
        }

        if (tag is not null)
        {
            return null;
        }

        var qwenFiles = new Dictionary<string, ModelFile>(StringComparer.OrdinalIgnoreCase);
        foreach (var required in Qwen3TtsFiles)
        {
            var matches = artifact.Files
                .Where(file => string.Equals(
                    file.Path.Replace('\\', '/'),
                    required,
                    StringComparison.OrdinalIgnoreCase))
                .ToList();
            if (matches.Count == 0)
            {
                return null;
            }

            if (matches.Count > 1)
            {
                throw new InvalidOperationException(
                    $"'{artifact.Repository}' publishes more than one '{required}'.");
            }

            qwenFiles.Add(required, matches[0]);
        }

        var files = qwenFiles;

        string configText;
        try
        {
            configText = await source
                .ReadTextFileAsync(artifact.Repository, artifact.Revision, "config.json", cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            throw new InvalidOperationException(
                $"Could not inspect '{artifact.Repository}' as an audio.cpp model: {failure.Message}",
                failure);
        }

        try
        {
            using var config = JsonDocument.Parse(configText);
            var root = config.RootElement;
            if (!root.TryGetProperty("model_type", out var modelType)
                || !string.Equals(modelType.GetString(), "qwen3_tts", StringComparison.Ordinal))
            {
                return null;
            }

            if (!root.TryGetProperty("tts_model_type", out var variant)
                || variant.GetString() is not ("base" or "custom_voice" or "voice_design"))
            {
                throw new InvalidOperationException(
                    $"'{artifact.Repository}' declares qwen3_tts but no supported tts_model_type.");
            }
        }
        catch (JsonException failure)
        {
            throw new InvalidOperationException(
                $"'{artifact.Repository}' has an invalid config.json: {failure.Message}",
                failure);
        }

        var selected = Qwen3TtsFiles
            .Select(path => files[path])
            .OrderBy(file => file.Path.Replace('\\', '/'), StringComparer.Ordinal)
            .ToList();

        return ModelResolution.ForDirectory(
            source,
            artifact,
            ModelArtifactFormat.AudioCppDirectory,
            new DirectoryModelResolution(string.Empty, null, "qwen3_tts", selected, files["config.json"]));
    }

    private static async ValueTask<AudioCppGgufInfo?> InspectAudioCppGgufAsync(
        IModelSource source,
        ModelArtifact artifact,
        ModelFile primaryFile,
        CancellationToken cancellationToken)
    {
        byte[]? prefix;
        try
        {
            prefix = await source
                .ReadFilePrefixAsync(
                    artifact.Repository,
                    artifact.Revision,
                    primaryFile.Path,
                    AudioCppGgufHeader.DefaultPrefixBytes,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is HttpRequestException
            or IOException
            or InvalidDataException
            or TimeoutException)
        {
            throw new InvalidOperationException(
                $"Could not inspect GGUF header of '{primaryFile.Path}' in '{artifact.Repository}': {failure.Message}",
                failure);
        }

        // Null means this IModelSource implementation does not support remote prefix inspection.
        if (prefix is null)
        {
            return null;
        }

        var status = AudioCppGgufHeader.Inspect(prefix, out var header);
        return status switch
        {
            AudioCppGgufHeaderStatus.NotAudioCpp => null,
            AudioCppGgufHeaderStatus.AudioCpp when header is not null => header,
            _ => throw new InvalidOperationException(
                $"Could not classify GGUF header of '{primaryFile.Path}' in '{artifact.Repository}': "
                + "the leading metadata was incomplete or malformed."),
        };
    }

    private static async ValueTask<ModelResolution?> TryResolveStandaloneAudioCppGgufAsync(
        IModelSource source,
        ModelArtifact artifact,
        ModelFile file,
        IReadOnlyList<ModelFile> shards,
        string? tag,
        CancellationToken cancellationToken)
    {
        var header = await InspectAudioCppGgufAsync(source, artifact, shards[0], cancellationToken)
            .ConfigureAwait(false);
        if (header is null)
        {
            return null;
        }

        if (shards.Count > 1)
        {
            throw new InvalidOperationException(
                $"'{file.Path}' is a split audio.cpp '{header.Family}' package; split audio.cpp GGUF packages are not supported.");
        }

        if (string.Equals(header.Family, "index_tts2", StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"'{file.Path}' is an audio.cpp IndexTTS GGUF without {AudioCppPackageMetadata.FileName}; "
                + "IndexTTS 2.5 requires a complete provenance and license package.");
        }

        if (!SupportedStandaloneAudioCppFamilies.Contains(header.Family))
        {
            throw new InvalidOperationException(
                $"'{file.Path}' is an audio.cpp '{header.Family}' package, which is not yet supported "
                + "for speech synthesis (supported self-contained families: qwen3_tts, index_tts2, cosyvoice3, voxcpm2).");
        }

        var root = ArtifactInventory.NormalizeDirectory(file.Path);
        var precision = GgufFileName.ReadQuantization(file.Path) ?? header.WeightType;
        var directory = new DirectoryModelResolution(root, tag, header.Family, [file], file)
        {
            Precision = precision,
        };

        return ModelResolution.ForDirectory(
            source,
            artifact,
            ModelArtifactFormat.AudioCppDirectory,
            directory);
    }

    private static async ValueTask<ModelResolution> ResolveAudioCppPackageAsync(
        IModelSource source,
        ModelArtifact artifact,
        ModelFile packageFile,
        Dictionary<string, ModelFile> files,
        CancellationToken cancellationToken)
    {
        string text;
        try
        {
            text = await source
                .ReadTextFileAsync(
                    artifact.Repository,
                    artifact.Revision,
                    packageFile.Path,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is HttpRequestException or IOException)
        {
            throw new InvalidOperationException(
                $"Could not inspect '{artifact.Repository}' as an audio.cpp package: {failure.Message}",
                failure);
        }

        var package = AudioCppPackageMetadata.Parse(text);
        if (!string.Equals(artifact.BaseModel, "IndexTeam/IndexTTS-2.5", StringComparison.Ordinal)
            || artifact.Relation is not ModelRelation.Quantized)
        {
            throw new InvalidOperationException(
                $"'{artifact.Repository}' must declare a quantized base model of IndexTeam/IndexTTS-2.5.");
        }

        ModelFile Required(string path) =>
            files.TryGetValue(path, out var file)
                ? file
                : throw new InvalidOperationException(
                    $"'{artifact.Repository}' audio.cpp package is missing '{path}'.");

        var model = Required(package.ModelFile);
        if (!string.Equals(model.Sha256, package.ModelSha256, StringComparison.OrdinalIgnoreCase)
            || model.SizeBytes != package.ModelSizeBytes)
        {
            throw new InvalidOperationException(
                $"'{artifact.Repository}' audio.cpp package metadata does not match '{package.ModelFile}'.");
        }

        if (GgufFileName.ReadQuantization(model.Path) is { } namedPrecision
            && !string.Equals(namedPrecision, package.Precision, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException(
                $"'{artifact.Repository}' model filename declares '{namedPrecision}' while "
                + $"{AudioCppPackageMetadata.FileName} declares '{package.Precision}'.");
        }

        var required = new[]
        {
            packageFile,
            model,
            Required(package.ReadmeFile),
            Required(package.License.LicenseFile),
            Required(package.License.EnglishLicenseFile),
            Required(package.License.NoticeFile),
        }
        .Concat(package.ThirdPartyFiles.Select(Required))
        .OrderBy(file => file.Path.Replace('\\', '/'), StringComparer.Ordinal)
        .ToList();

        var directory = new DirectoryModelResolution(
            string.Empty,
            null,
            package.Family,
            (IReadOnlyList<ModelFile>)required,
            model);
        directory = directory with { Precision = package.Precision };

        return ModelResolution.ForDirectory(
            source,
            artifact,
            ModelArtifactFormat.AudioCppDirectory,
            directory) with
        {
            LicenseRequirement = package.License,
            Conversion = package.Conversion,
        };
    }

    private static bool IsUnderRoot(string path, string root) =>
        root.Length == 0 || path.StartsWith(root + "/", StringComparison.Ordinal);

    private static string DescribeLeaves(IReadOnlyList<OnnxVariantCandidate> variants) =>
        string.Join(", ", variants.Select(v => v.Leaf ?? "(repository root)"));

    private static string LastSegment(string path)
    {
        var slash = path.LastIndexOf('/');
        return slash < 0 ? path : path[(slash + 1)..];
    }

    private IEnumerable<IModelSource> SelectSources(ModelSourceId requested) =>
        requested is ModelSourceId.Auto
            ? _sources
            : _sources.Where(s => s.Id == requested);
}
/// <param name="Source">The registry it was found in.</param>
/// <param name="Artifact">The repository.</param>
/// <param name="File">
/// The weights file to fetch for a GGUF model, or the first shard of a split one. For an ONNX model
/// this is the package config, a representative file only; the real file set is
/// <see cref="Directory"/>.
/// </param>
/// <param name="Shards">Every shard of a GGUF model, in order. Empty for an ONNX model.</param>
/// <param name="Projector">The GGUF projector to fetch alongside, when the model is multimodal.</param>
public sealed record ModelResolution(
    IModelSource Source,
    ModelArtifact Artifact,
    ModelFile File,
    IReadOnlyList<ModelFile> Shards,
    ModelFile? Projector)
{
    /// <summary>The on-disk shape the resolved files take, and therefore which backend loads them.</summary>
    public ModelArtifactFormat Format { get; init; } = ModelArtifactFormat.Gguf;

    /// <summary>
    /// The resolved directory package, or null for a GGUF model.
    /// </summary>
    /// <remarks>
    /// A separate shape rather than an overload of <see cref="Shards"/> and <see cref="Projector"/>:
    /// those mean "the shards of one GGUF weights file" and "a GGUF projector", and an ONNX variant
    /// or audio.cpp package is neither. Keeping them empty and null for directory packages, and
    /// carrying the package here, means no field silently means two different things.
    /// </remarks>
    public DirectoryModelResolution? Directory { get; init; }

    /// <summary>License the caller must explicitly accept before acquisition, when required.</summary>
    public ModelLicenseRequirement? LicenseRequirement { get; init; }

    /// <summary>Immutable source and converter revisions for a derivative model.</summary>
    public ModelConversionProvenance? Conversion { get; init; }

    /// <summary>Total size of every file that has to be fetched.</summary>
    public long TotalSizeBytes => Directory is { } directory
        ? directory.TotalSizeBytes
        : Shards.Sum(s => s.SizeBytes) + (Projector?.SizeBytes ?? 0);

    /// <summary>Whether the weights are published as several shards.</summary>
    public bool IsSplit => Shards.Count > 1;

    /// <summary>Builds a directory-shaped model resolution.</summary>
    /// <param name="source">The registry it was found in.</param>
    /// <param name="artifact">The repository.</param>
    /// <param name="format">Backend-specific directory format.</param>
    /// <param name="directory">The resolved directory.</param>
    /// <returns>The resolution.</returns>
    public static ModelResolution ForDirectory(
        IModelSource source,
        ModelArtifact artifact,
        ModelArtifactFormat format,
        DirectoryModelResolution directory)
    {
        ArgumentNullException.ThrowIfNull(directory);
        if (format is not (ModelArtifactFormat.OnnxGenAiDirectory or ModelArtifactFormat.AudioCppDirectory))
        {
            throw new ArgumentOutOfRangeException(nameof(format), format, "Format is not directory-shaped.");
        }

        return new ModelResolution(source, artifact, directory.EntryFile, [], null)
        {
            Format = format,
            Directory = directory,
        };
    }
}

/// <summary>
/// One ONNX Runtime GenAI variant published in a repository — a directory that holds a
/// <c>genai_config.json</c>.
/// </summary>
/// <param name="Root">The repository-relative variant root, empty for a config at the repository root.</param>
/// <param name="Leaf">The last path segment of the root — the tag that selects it — or null for the repo root.</param>
public sealed record OnnxVariantCandidate(string Root, string? Leaf);

/// <summary>A resolved ONNX or audio.cpp directory package and every file it consists of.</summary>
/// <param name="Root">Repository-relative root, empty for the repository root.</param>
/// <param name="Leaf">The tag that selected it, or null when no tag was needed.</param>
/// <param name="RuntimeFamily">Backend-specific family, when required.</param>
/// <param name="Files">
/// Every required file beneath the root, in a stable order.
/// </param>
/// <param name="EntryFile">Representative config file.</param>
public sealed record DirectoryModelResolution(
    string Root,
    string? Leaf,
    string? RuntimeFamily,
    IReadOnlyList<ModelFile> Files,
    ModelFile EntryFile)
{
    /// <summary>Published storage precision of the selected package.</summary>
    public string? Precision { get; init; }

    /// <summary>Total size of every file in the variant.</summary>
    public long TotalSizeBytes => Files.Sum(f => f.SizeBytes);
}

/// <summary>A model license that must be accepted before its files are acquired.</summary>
/// <param name="Id">Stable license identifier.</param>
/// <param name="Terms">Immutable URL of the governing terms.</param>
/// <param name="LicenseFile">Governing-language license file included in the model package.</param>
/// <param name="EnglishLicenseFile">English translation included in the model package.</param>
/// <param name="NoticeFile">Derivative-work notice included in the model package.</param>
public sealed record ModelLicenseRequirement(
    string Id,
    string Terms,
    string LicenseFile,
    string EnglishLicenseFile,
    string NoticeFile);

/// <summary>Immutable conversion chain for a derivative model package.</summary>
/// <param name="SourceRepository">Original model repository.</param>
/// <param name="SourceRevision">Immutable original-model commit.</param>
/// <param name="ConverterRepository">Converter source repository.</param>
/// <param name="ConverterRevision">Immutable converter commit.</param>
public sealed record ModelConversionProvenance(
    string SourceRepository,
    string SourceRevision,
    string ConverterRepository,
    string ConverterRevision);
