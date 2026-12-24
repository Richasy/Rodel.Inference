// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

internal readonly record struct ShardGroupKey(string Directory, string Group);

internal readonly record struct GgufShardEntry(ModelFile File, int Index, int Count);

/// <summary>
/// Validates complete GGUF split shard sets requiring exact directory, exact basename, exact count,
/// and unique contiguous indices <c>1..N</c>.
/// </summary>
internal static class GgufShardSet
{
    internal static bool TryResolve(
        ModelFile primary,
        IReadOnlyList<GgufShardEntry>? groupEntries,
        out IReadOnlyList<ModelFile> shards,
        out string? error)
    {
        if (!GgufFileName.TryReadShardSpan(primary.Path.AsSpan(), out var group, out var index, out var count))
        {
            shards = [primary];
            error = null;
            return true;
        }

        if (count <= 0 || index != 1)
        {
            shards = [];
            error = $"Split shard '{primary.Path}' must be the first shard (1 of N) with a positive shard count.";
            return false;
        }

        if (groupEntries is null || groupEntries.Count == 0)
        {
            shards = [];
            error = $"Split model '{group.ToString()}' has no matching shards in its directory.";
            return false;
        }

        var slots = new ModelFile?[count];
        foreach (var entry in groupEntries)
        {
            if (entry.Count != count)
            {
                shards = [];
                error = $"Split model '{group.ToString()}' has conflicting shard counts ({entry.Count} vs {count}) at '{entry.File.Path}'.";
                return false;
            }

            if (entry.Index < 1 || entry.Index > count)
            {
                shards = [];
                error = $"Split model '{group.ToString()}' has out-of-range shard index {entry.Index} of {count} at '{entry.File.Path}'.";
                return false;
            }

            if (slots[entry.Index - 1] is not null)
            {
                shards = [];
                error = $"Split model '{group.ToString()}' has duplicate shard index {entry.Index} of {count}.";
                return false;
            }

            slots[entry.Index - 1] = entry.File;
        }

        for (var i = 0; i < count; i++)
        {
            if (slots[i] is null)
            {
                var directory = ArtifactInventory.NormalizeDirectory(primary.Path);
                var location = directory.Length == 0 ? "repository root" : $"directory '{directory}'";
                shards = [];
                error = $"Split model '{group.ToString()}' is incomplete: missing shard {i + 1} of {count} in {location}.";
                return false;
            }
        }

        var ordered = new ModelFile[count];
        for (var i = 0; i < count; i++)
        {
            ordered[i] = slots[i]!;
        }

        shards = ordered;
        error = null;
        return true;
    }
}

/// <summary>
/// Single-pass classification of a repository's files shared across normal resolution, draft
/// resolution, and index crawling.
/// </summary>
internal sealed class ArtifactInventory
{
    private static readonly string[] PreferredQuantizations =
    [
        "Q4_K_M", "Q4_K_S", "IQ4_NL", "IQ4_XS", "Q5_K_M", "Q5_K_S",
        "Q6_K", "Q8_0", "Q3_K_M", "IQ3_M", "Q4_0",
    ];

    private readonly Dictionary<ShardGroupKey, List<GgufShardEntry>> _modelShardGroups = [];
    private readonly Dictionary<ShardGroupKey, List<GgufShardEntry>> _draftShardGroups = [];
    private readonly List<ModelFile> _primaryModels = [];
    private readonly List<OnnxVariantCandidate> _onnxVariants = [];

    private ArtifactInventory()
    {
    }

    internal ModelFile? Projector { get; private set; }

    internal IReadOnlyList<ModelFile> PrimaryModels => _primaryModels;

    internal IReadOnlyList<OnnxVariantCandidate> OnnxVariants => _onnxVariants;

    internal static ArtifactInventory Build(ModelArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);

        var inventory = new ArtifactInventory();
        HashSet<string>? seenOnnxRoots = null;

        foreach (var file in artifact.Files)
        {
            if (file.IsGguf)
            {
                if (file.IsProjector)
                {
                    inventory.Projector ??= file;
                    continue;
                }

                var isModel = file.IsModel;
                var isImatrix = !isModel && file.FileNameSpan.Contains("imatrix", StringComparison.OrdinalIgnoreCase);
                var isSharded = GgufFileName.TryReadShardSpan(
                    file.Path.AsSpan(),
                    out var groupSpan,
                    out var shardIndex,
                    out var shardCount);

                if (isModel && (!isSharded || shardIndex <= 1))
                {
                    inventory._primaryModels.Add(file);
                }

                if (isSharded && !isImatrix)
                {
                    var key = new ShardGroupKey(NormalizeDirectory(file.Path), groupSpan.ToString());
                    var entry = new GgufShardEntry(file, shardIndex, shardCount);

                    if (isModel)
                    {
                        AddShard(inventory._modelShardGroups, key, entry);
                    }

                    AddShard(inventory._draftShardGroups, key, entry);
                }

                continue;
            }

            if (file.FileNameSpan.Equals(ModelResolver.OnnxConfigFileName, StringComparison.OrdinalIgnoreCase))
            {
                seenOnnxRoots ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                var root = NormalizeDirectory(file.Path);
                if (seenOnnxRoots.Add(root))
                {
                    var slash = root.LastIndexOf('/');
                    var leaf = slash < 0 ? root : root[(slash + 1)..];
                    inventory._onnxVariants.Add(new OnnxVariantCandidate(root, leaf.Length == 0 ? null : leaf));
                }
            }
        }

        if (inventory._onnxVariants.Count > 1)
        {
            inventory._onnxVariants.Sort(static (left, right) => StringComparer.Ordinal.Compare(left.Root, right.Root));
        }

        return inventory;
    }

    /// <summary>
    /// Selects a primary GGUF model file in a single zero-allocation scan without materializing a
    /// full inventory when only file selection is needed.
    /// </summary>
    internal static ModelFile? SelectFileSinglePass(ModelArtifact artifact, string? requested)
    {
        ArgumentNullException.ThrowIfNull(artifact);

        ModelFile? bestPreferred = null;
        var bestRank = int.MaxValue;
        ModelFile? smallest = null;
        var smallestSize = long.MaxValue;
        ModelFile? stemMatch = null;
        List<string>? duplicateStems = null;
        ModelFile? quantMatch = null;
        var requestedSpan = requested is null ? ReadOnlySpan<char>.Empty : requested.AsSpan();

        foreach (var file in artifact.Files)
        {
            if (!file.IsModel)
            {
                continue;
            }

            if (GgufFileName.TryReadShardSpan(file.Path.AsSpan(), out _, out var index, out _) && index > 1)
            {
                continue;
            }

            var quant = GgufFileName.ReadQuantizationSpan(file.Path.AsSpan());
            if (requested is not null)
            {
                if (IsExactStemMatch(file.FileNameSpan, requestedSpan))
                {
                    if (stemMatch is null)
                    {
                        stemMatch = file;
                    }
                    else
                    {
                        duplicateStems ??= [stemMatch.Path];
                        duplicateStems.Add(file.Path);
                    }
                }

                if (quantMatch is null && !quant.IsEmpty && quant.Equals(requestedSpan, StringComparison.OrdinalIgnoreCase))
                {
                    quantMatch = file;
                }

                continue;
            }

            if (!quant.IsEmpty)
            {
                var rank = GetPreferenceRank(quant);
                if (rank >= 0 && rank < bestRank)
                {
                    bestRank = rank;
                    bestPreferred = file;
                }
            }

            if (smallest is null || file.SizeBytes < smallestSize)
            {
                smallest = file;
                smallestSize = file.SizeBytes;
            }
        }

        if (requested is not null)
        {
            if (duplicateStems is not null)
            {
                throw new InvalidOperationException(
                    $"'{requested}' matches {duplicateStems.Count} GGUF files in different directories: "
                    + $"{string.Join(", ", duplicateStems)}.");
            }

            return stemMatch ?? quantMatch;
        }

        return bestPreferred ?? smallest;
    }

    internal ModelFile? SelectModelFile(string? requested)
    {
        ModelFile? bestPreferred = null;
        var bestRank = int.MaxValue;
        ModelFile? smallest = null;
        var smallestSize = long.MaxValue;
        ModelFile? stemMatch = null;
        List<string>? duplicateStems = null;
        ModelFile? quantMatch = null;
        var requestedSpan = requested is null ? ReadOnlySpan<char>.Empty : requested.AsSpan();

        foreach (var file in _primaryModels)
        {
            var quant = GgufFileName.ReadQuantizationSpan(file.Path.AsSpan());
            if (requested is not null)
            {
                if (IsExactStemMatch(file.FileNameSpan, requestedSpan))
                {
                    if (stemMatch is null)
                    {
                        stemMatch = file;
                    }
                    else
                    {
                        duplicateStems ??= [stemMatch.Path];
                        duplicateStems.Add(file.Path);
                    }
                }

                if (quantMatch is null && !quant.IsEmpty && quant.Equals(requestedSpan, StringComparison.OrdinalIgnoreCase))
                {
                    quantMatch = file;
                }

                continue;
            }

            if (!quant.IsEmpty)
            {
                var rank = GetPreferenceRank(quant);
                if (rank >= 0 && rank < bestRank)
                {
                    bestRank = rank;
                    bestPreferred = file;
                }
            }

            if (smallest is null || file.SizeBytes < smallestSize)
            {
                smallest = file;
                smallestSize = file.SizeBytes;
            }
        }

        if (requested is not null)
        {
            if (duplicateStems is not null)
            {
                throw new InvalidOperationException(
                    $"'{requested}' matches {duplicateStems.Count} GGUF files in different directories: "
                    + $"{string.Join(", ", duplicateStems)}.");
            }

            return stemMatch ?? quantMatch;
        }

        return bestPreferred ?? smallest;
    }

    private static bool IsExactStemMatch(ReadOnlySpan<char> fileName, ReadOnlySpan<char> requested)
    {
        const string suffix = ".gguf";
        if (fileName.Length <= suffix.Length
            || !fileName.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        return fileName[..^suffix.Length].Equals(requested, StringComparison.OrdinalIgnoreCase);
    }

    internal IReadOnlyList<string> ListQuantizations()
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result = new List<string>();
        foreach (var file in _primaryModels)
        {
            var span = GgufFileName.ReadQuantizationSpan(file.Path.AsSpan());
            if (span.IsEmpty)
            {
                continue;
            }

            var tag = span.ToString();
            if (seen.Add(tag))
            {
                result.Add(tag);
            }
        }

        return result;
    }

    internal bool TryResolveShards(
        ModelFile primary,
        bool requireModelFile,
        out IReadOnlyList<ModelFile> shards,
        out string? error)
    {
        if (!GgufFileName.TryReadShardSpan(primary.Path.AsSpan(), out var groupSpan, out _, out _))
        {
            shards = [primary];
            error = null;
            return true;
        }

        var map = requireModelFile ? _modelShardGroups : _draftShardGroups;
        var key = new ShardGroupKey(NormalizeDirectory(primary.Path), groupSpan.ToString());
        _ = map.TryGetValue(key, out var groupEntries);
        return GgufShardSet.TryResolve(primary, groupEntries, out shards, out error);
    }

    internal IReadOnlyList<ModelFile> ResolveShardsOrThrow(ModelFile primary, bool requireModelFile)
    {
        if (!TryResolveShards(primary, requireModelFile, out var shards, out var error))
        {
            throw new InvalidOperationException(error);
        }

        return shards;
    }

    internal static string NormalizeDirectory(string path)
    {
        var span = path.AsSpan();
        var slash = span.LastIndexOfAny('/', '\\');
        if (slash <= 0)
        {
            return string.Empty;
        }

        var dir = path[..slash];
        return dir.Contains('\\', StringComparison.Ordinal) ? dir.Replace('\\', '/') : dir;
    }

    private static int GetPreferenceRank(ReadOnlySpan<char> quantization)
    {
        for (var i = 0; i < PreferredQuantizations.Length; i++)
        {
            if (quantization.Equals(PreferredQuantizations[i], StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }

    private static void AddShard(
        Dictionary<ShardGroupKey, List<GgufShardEntry>> groups,
        ShardGroupKey key,
        GgufShardEntry entry)
    {
        if (!groups.TryGetValue(key, out var list))
        {
            list = [];
            groups.Add(key, list);
        }

        list.Add(entry);
    }
}
