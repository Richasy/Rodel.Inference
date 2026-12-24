// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;

namespace Rodel.Inference;

/// <summary>Structured metadata extracted from an audio.cpp GGUF header prefix.</summary>
/// <param name="Family">Embedded <c>audiocpp.model_spec.family</c> value (e.g. <c>kokoro_tts</c>).</param>
/// <param name="SpecVersion">Optional <c>audiocpp.model_spec.version</c> schema version.</param>
/// <param name="WeightType">Optional <c>audiocpp.weight_type</c> declaration.</param>
internal sealed record AudioCppGgufInfo(
    string Family,
    uint? SpecVersion,
    string? WeightType);

/// <summary>Classification result from inspecting a GGUF header prefix.</summary>
internal enum AudioCppGgufHeaderStatus
{
    /// <summary>Header is valid GGUF and confirmed not to be an audio.cpp package.</summary>
    NotAudioCpp,

    /// <summary>Header declares <c>general.architecture = "audiocpp"</c> with a non-empty family.</summary>
    AudioCpp,

    /// <summary>Prefix was truncated, malformed, or declared <c>audiocpp</c> without a readable family.</summary>
    Inconclusive,
}

/// <summary>
/// Bounded, zero-dependency reader for the leading metadata keys of an audio.cpp GGUF file.
/// </summary>
/// <remarks>
/// Lives in <c>Rodel.Inference.Abstractions</c> (alongside <see cref="ProcessJob"/>) so both
/// <c>Rodel.Inference.Core</c> (remote resolution via bounded HTTP Range prefix) and
/// <c>Rodel.Inference.Runtime.AudioCpp</c> (local on-disk inspection) share one canonical decoder
/// without violating the project dependency graph.
/// </remarks>
internal static class AudioCppGgufHeader
{
    internal const int DefaultPrefixBytes = 65_536;
    private const int MaxKeyBytes = 256;
    private const int MaxStringValueBytes = 65_536;
    private const ulong MaxInspectedKvEntries = 64;
    private const ulong MaxSkippedArrayElements = 4096;

    /// <summary>Classifies a GGUF prefix as non-audio, audio.cpp, or inconclusive.</summary>
    internal static AudioCppGgufHeaderStatus Inspect(ReadOnlySpan<byte> prefix, out AudioCppGgufInfo? info)
    {
        info = null;

        // GGUF v2/v3 header: 4-byte magic ("GGUF") + u32 version + u64 tensor_count + u64 kv_count.
        if (prefix.Length < 24 || !prefix[..4].SequenceEqual("GGUF"u8))
        {
            return AudioCppGgufHeaderStatus.Inconclusive;
        }

        var version = BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(4, 4));
        if (version is not (2 or 3))
        {
            return AudioCppGgufHeaderStatus.Inconclusive;
        }

        var kvCount = BinaryPrimitives.ReadUInt64LittleEndian(prefix.Slice(16, 8));
        var offset = 24;
        var limit = Math.Min(kvCount, MaxInspectedKvEntries);

        string? architecture = null;
        string? family = null;
        uint? specVersion = null;
        string? weightType = null;

        for (ulong i = 0; i < limit; i++)
        {
            if (!TryReadString(prefix, ref offset, MaxKeyBytes, out var key) || key is null)
            {
                break;
            }

            if (offset + 4 > prefix.Length)
            {
                break;
            }

            var valueType = BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(offset, 4));
            offset += 4;

            switch (valueType)
            {
                case 0 or 1 or 7: // UINT8, INT8, BOOL
                    if (offset + 1 > prefix.Length)
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    offset += 1;
                    break;

                case 2 or 3: // UINT16, INT16
                    if (offset + 2 > prefix.Length)
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    offset += 2;
                    break;

                case 4: // UINT32
                    if (offset + 4 > prefix.Length)
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    var u32 = BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(offset, 4));
                    offset += 4;
                    if (string.Equals(key, "audiocpp.model_spec.version", StringComparison.Ordinal))
                    {
                        specVersion = u32;
                    }

                    break;

                case 5 or 6: // INT32, FLOAT32
                    if (offset + 4 > prefix.Length)
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    offset += 4;
                    break;

                case 10 or 11 or 12: // UINT64, INT64, FLOAT64
                    if (offset + 8 > prefix.Length)
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    offset += 8;
                    break;

                case 8: // STRING
                    var capture = key is "general.architecture"
                        or "audiocpp.model_spec.family"
                        or "audiocpp.weight_type";
                    if (!TrySkipOrReadString(prefix, ref offset, capture, out var text))
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    if (string.Equals(key, "general.architecture", StringComparison.Ordinal))
                    {
                        architecture = text;
                        if (string.IsNullOrWhiteSpace(architecture))
                        {
                            return AudioCppGgufHeaderStatus.Inconclusive;
                        }

                        if (!string.Equals(architecture, "audiocpp", StringComparison.Ordinal))
                        {
                            return AudioCppGgufHeaderStatus.NotAudioCpp;
                        }
                    }
                    else if (string.Equals(key, "audiocpp.model_spec.family", StringComparison.Ordinal))
                    {
                        family = text;
                    }
                    else if (string.Equals(key, "audiocpp.weight_type", StringComparison.Ordinal))
                    {
                        weightType = text;
                    }

                    break;

                case 9: // ARRAY
                    if (!TrySkipArray(prefix, ref offset))
                    {
                        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
                    }

                    break;

                default:
                    return FinalizeStatus(architecture, family, specVersion, weightType, out info);
            }

            if (architecture is "audiocpp" && family is { Length: > 0 } && specVersion is not null && weightType is not null)
            {
                break;
            }
        }

        return FinalizeStatus(architecture, family, specVersion, weightType, out info);
    }

    /// <summary>Attempts to identify an audio.cpp GGUF package from its leading bytes.</summary>
    internal static bool TryRead(ReadOnlySpan<byte> prefix, out AudioCppGgufInfo? info) =>
        Inspect(prefix, out info) is AudioCppGgufHeaderStatus.AudioCpp;

    /// <summary>Reads the leading bytes of a local GGUF file and checks for audio.cpp metadata.</summary>
    internal static bool TryReadFile(string path, out AudioCppGgufInfo? info)
    {
        info = null;
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        var toRead = (int)Math.Min(stream.Length, DefaultPrefixBytes);
        if (toRead < 24)
        {
            return false;
        }

        var buffer = new byte[toRead];
        var total = 0;
        while (total < toRead)
        {
            var read = stream.Read(buffer, total, toRead - total);
            if (read == 0)
            {
                break;
            }

            total += read;
        }

        return TryRead(buffer.AsSpan(0, total), out info);
    }

    private static AudioCppGgufHeaderStatus FinalizeStatus(
        string? architecture,
        string? family,
        uint? specVersion,
        string? weightType,
        out AudioCppGgufInfo? info)
    {
        if (string.Equals(architecture, "audiocpp", StringComparison.Ordinal))
        {
            if (!string.IsNullOrWhiteSpace(family))
            {
                info = new AudioCppGgufInfo(family, specVersion, weightType);
                return AudioCppGgufHeaderStatus.AudioCpp;
            }

            info = null;
            return AudioCppGgufHeaderStatus.Inconclusive;
        }

        info = null;
        return !string.IsNullOrWhiteSpace(architecture)
            ? AudioCppGgufHeaderStatus.NotAudioCpp
            : AudioCppGgufHeaderStatus.Inconclusive;
    }

    private static bool TrySkipArray(ReadOnlySpan<byte> buffer, ref int offset)
    {
        if (offset + 12 > buffer.Length)
        {
            return false;
        }

        var elementType = BinaryPrimitives.ReadUInt32LittleEndian(buffer.Slice(offset, 4));
        var count = BinaryPrimitives.ReadUInt64LittleEndian(buffer.Slice(offset + 4, 8));
        offset += 12;

        if (elementType is 8) // STRING array
        {
            if (count > MaxSkippedArrayElements)
            {
                return false;
            }

            for (ulong i = 0; i < count; i++)
            {
                if (!TrySkipOrReadString(buffer, ref offset, capture: false, out _))
                {
                    return false;
                }
            }

            return true;
        }

        var elementSize = elementType switch
        {
            0 or 1 or 7 => 1UL,
            2 or 3 => 2UL,
            4 or 5 or 6 => 4UL,
            10 or 11 or 12 => 8UL,
            _ => 0UL,
        };

        if (elementSize == 0)
        {
            return false;
        }

        var remaining = (ulong)(buffer.Length - offset);
        if (count > remaining / elementSize)
        {
            return false;
        }

        offset += (int)(count * elementSize);
        return true;
    }

    private static bool TryReadString(
        ReadOnlySpan<byte> buffer,
        ref int offset,
        int maxLength,
        out string? value)
    {
        value = null;
        if (offset + 8 > buffer.Length)
        {
            return false;
        }

        var length = BinaryPrimitives.ReadUInt64LittleEndian(buffer.Slice(offset, 8));
        offset += 8;
        if (length > (ulong)maxLength || length > (ulong)(buffer.Length - offset))
        {
            return false;
        }

        value = Encoding.UTF8.GetString(buffer.Slice(offset, (int)length));
        offset += (int)length;
        return true;
    }

    private static bool TrySkipOrReadString(
        ReadOnlySpan<byte> buffer,
        ref int offset,
        bool capture,
        out string? value)
    {
        value = null;
        if (offset + 8 > buffer.Length)
        {
            return false;
        }

        var length = BinaryPrimitives.ReadUInt64LittleEndian(buffer.Slice(offset, 8));
        offset += 8;
        if (length > (ulong)(buffer.Length - offset))
        {
            return false;
        }

        if (capture && length <= MaxStringValueBytes)
        {
            value = Encoding.UTF8.GetString(buffer.Slice(offset, (int)length));
        }

        offset += (int)length;
        return true;
    }
}
