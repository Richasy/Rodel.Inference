// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.RegularExpressions;

namespace Rodel.Inference.Core;

/// <summary>One shard of a split GGUF model.</summary>
/// <param name="Group">
/// The file name with the shard suffix removed, which every shard of one model shares.
/// </param>
/// <param name="Index">This shard's one-based position.</param>
/// <param name="Count">How many shards the model has.</param>
public readonly record struct GgufShard(string Group, int Index, int Count);

/// <summary>
/// Reads what a GGUF file's name says about it.
/// </summary>
/// <remarks>
/// Registries publish no structured field for either the quantization or the shard layout, so the
/// file name is the only place both are recorded. Parsing it in one place keeps the index, the
/// resolver and the store from disagreeing about which file is which.
/// </remarks>
public static partial class GgufFileName
{
    /// <summary>
    /// Reads the shard suffix, if the file has one.
    /// </summary>
    /// <param name="path">Path within the repository.</param>
    /// <returns>The shard, or null when the file is not part of a split model.</returns>
    public static GgufShard? ReadShard(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var name = Strip(path);
        var match = ShardPattern().Match(name);
        if (!match.Success)
        {
            return null;
        }

        return new GgufShard(
            name[..match.Index],
            int.Parse(match.Groups["index"].ValueSpan, System.Globalization.CultureInfo.InvariantCulture),
            int.Parse(match.Groups["count"].ValueSpan, System.Globalization.CultureInfo.InvariantCulture));
    }

    /// <summary>
    /// Whether the file is a shard other than the first.
    /// </summary>
    /// <remarks>
    /// Only <c>-00001-of-NNNNN</c> carries the model's metadata. Handing a caller a later shard
    /// fails deep inside the header with a message that reads like corruption.
    /// </remarks>
    /// <param name="path">Path within the repository.</param>
    /// <returns><see langword="true"/> when the file is a trailing shard.</returns>
    public static bool IsTrailingShard(string path) => ReadShard(path) is { Index: > 1 };

    /// <summary>
    /// Reads the quantization the file name declares.
    /// </summary>
    /// <remarks>
    /// The last name component that looks like a quantization wins, because a model's own name can
    /// contain something that resembles one — <c>Q3</c> in a product name, for instance — while the
    /// quantization is conventionally appended last.
    /// </remarks>
    /// <param name="path">Path within the repository.</param>
    /// <returns>The quantization as published, or null when the name declares none.</returns>
    public static string? ReadQuantization(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var name = Strip(path);
        if (ReadShard(path) is { } shard)
        {
            name = shard.Group;
        }

        string? found = null;
        foreach (var token in name.Split(['-', '.'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (QuantizationPattern().IsMatch(token))
            {
                found = token;
            }
        }

        return found;
    }

    private static string Strip(string path)
    {
        var name = System.IO.Path.GetFileName(path);
        return name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? name[..^5] : name;
    }

    [GeneratedRegex(@"-(?<index>\d{5})-of-(?<count>\d{5})$", RegexOptions.CultureInvariant)]
    private static partial Regex ShardPattern();

    /// <summary>
    /// What a quantization name looks like in a file name.
    /// </summary>
    /// <remarks>
    /// Covers the k-quants (<c>Q4_K_M</c>), the i-quants (<c>IQ4_NL</c>), the legacy forms
    /// (<c>Q8_0</c>) and the unquantized float types published alongside them.
    /// </remarks>
    [GeneratedRegex(
        @"^(i?q\d+(_[a-z0-9]+)*|orig|f16|bf16|f32|fp16|fp32)$",
        RegexOptions.CultureInvariant | RegexOptions.IgnoreCase)]
    private static partial Regex QuantizationPattern();
}
