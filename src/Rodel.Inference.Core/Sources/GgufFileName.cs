// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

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
public static class GgufFileName
{
    private const int ShardSuffixLength = 15; // "-00001-of-00006"

    /// <summary>
    /// Reads the shard suffix, if the file has one.
    /// </summary>
    /// <param name="path">Path within the repository.</param>
    /// <returns>The shard, or null when the file is not part of a split model.</returns>
    public static GgufShard? ReadShard(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        return TryReadShardSpan(path.AsSpan(), out var group, out var index, out var count)
            ? new GgufShard(group.ToString(), index, count)
            : null;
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
    public static bool IsTrailingShard(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        return TryReadShardSpan(path.AsSpan(), out _, out var index, out _) && index > 1;
    }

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

        var span = ReadQuantizationSpan(path.AsSpan());
        return span.IsEmpty ? null : span.ToString();
    }

    internal static bool TryReadShardSpan(
        ReadOnlySpan<char> path,
        out ReadOnlySpan<char> group,
        out int index,
        out int count)
    {
        var name = StripSpan(path);
        if (name.Length >= ShardSuffixLength
            && name[^ShardSuffixLength] == '-'
            && name.Slice(name.Length - 9, 4).SequenceEqual("-of-")
            && TryParseFiveDigits(name.Slice(name.Length - 14, 5), out index)
            && TryParseFiveDigits(name.Slice(name.Length - 5, 5), out count))
        {
            group = name[..^ShardSuffixLength];
            return true;
        }

        group = [];
        index = 0;
        count = 0;
        return false;
    }

    internal static ReadOnlySpan<char> ReadQuantizationSpan(ReadOnlySpan<char> path)
    {
        var name = StripSpan(path);
        if (TryReadShardSpan(path, out var group, out _, out _))
        {
            name = group;
        }

        ReadOnlySpan<char> found = [];
        var position = 0;
        while (position < name.Length)
        {
            while (position < name.Length && name[position] is '-' or '.')
            {
                position++;
            }

            if (position >= name.Length)
            {
                break;
            }

            var start = position;
            while (position < name.Length && name[position] is not ('-' or '.'))
            {
                position++;
            }

            var token = name[start..position];
            if (IsQuantizationToken(token))
            {
                found = token;
            }
        }

        return found;
    }

    private static ReadOnlySpan<char> StripSpan(ReadOnlySpan<char> path)
    {
        var slash = path.LastIndexOfAny('/', '\\');
        var name = slash < 0 ? path : path[(slash + 1)..];
        return name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? name[..^5] : name;
    }

    private static bool TryParseFiveDigits(ReadOnlySpan<char> digits, out int value)
    {
        value = 0;
        for (var i = 0; i < 5; i++)
        {
            var c = digits[i];
            if ((uint)(c - '0') > 9)
            {
                value = 0;
                return false;
            }

            value = (value * 10) + (c - '0');
        }

        return true;
    }

    private static bool IsQuantizationToken(ReadOnlySpan<char> token)
    {
        if (token.IsEmpty)
        {
            return false;
        }

        if (token.Equals("orig", StringComparison.OrdinalIgnoreCase)
            || token.Equals("f16", StringComparison.OrdinalIgnoreCase)
            || token.Equals("bf16", StringComparison.OrdinalIgnoreCase)
            || token.Equals("f32", StringComparison.OrdinalIgnoreCase)
            || token.Equals("fp16", StringComparison.OrdinalIgnoreCase)
            || token.Equals("fp32", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        var i = 0;
        if (token[0] is 'i' or 'I')
        {
            i = 1;
            if (i >= token.Length)
            {
                return false;
            }
        }

        if (token[i] is not ('q' or 'Q'))
        {
            return false;
        }

        i++;
        var digits = 0;
        while (i < token.Length && char.IsAsciiDigit(token[i]))
        {
            digits++;
            i++;
        }

        if (digits == 0)
        {
            return false;
        }

        while (i < token.Length)
        {
            if (token[i] != '_')
            {
                return false;
            }

            i++;
            var partLength = 0;
            while (i < token.Length && char.IsAsciiLetterOrDigit(token[i]))
            {
                partLength++;
                i++;
            }

            if (partLength == 0)
            {
                return false;
            }
        }

        return true;
    }
}
