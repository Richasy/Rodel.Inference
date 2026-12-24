// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;

namespace Rodel.Inference.Runtime.AudioCpp;

/// <summary>
/// Validates RIFF/WAV binary structure for both input voice references and synthesized audio.
/// </summary>
internal static class AudioCppWaveValidator
{
    private const ushort FormatPcm = 1;
    private const ushort FormatIeeeFloat = 3;

    internal static bool TryValidate(ReadOnlySpan<byte> data, out string? error)
    {
        if (data.Length < 12)
        {
            error = "WAV header is shorter than 12 bytes.";
            return false;
        }

        if (!data[..4].SequenceEqual("RIFF"u8) || !data.Slice(8, 4).SequenceEqual("WAVE"u8))
        {
            error = "WAV header must start with 'RIFF' and declare 'WAVE'.";
            return false;
        }

        var riffSize = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(4, 4));
        if (riffSize < 4)
        {
            error = "WAV declared RIFF length is smaller than 4 bytes.";
            return false;
        }

        var riffEnd = 8L + riffSize;
        if (riffEnd > data.Length)
        {
            error = "WAV declared RIFF length exceeds the available data.";
            return false;
        }

        if (riffEnd < data.Length
            && !(riffEnd + 1 == data.Length && (riffSize & 1) == 1 && data[(int)riffEnd] == 0))
        {
            error = "WAV contains unexpected trailing bytes beyond its declared RIFF length.";
            return false;
        }

        var hasFmt = false;
        var hasData = false;
        long totalDataBytes = 0;
        ushort fmtBlockAlign = 0;
        long offset = 12;

        while (offset < riffEnd)
        {
            if (offset + 8 > riffEnd)
            {
                error = "WAV contains a truncated chunk header.";
                return false;
            }

            var chunkId = data.Slice((int)offset, 4);
            var chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice((int)offset + 4, 4));
            var chunkDataStart = offset + 8;
            var chunkEnd = chunkDataStart + chunkSize;

            if (chunkEnd > riffEnd)
            {
                error = "WAV chunk declared length exceeds the declared RIFF container length.";
                return false;
            }

            if (chunkId.SequenceEqual("fmt "u8))
            {
                if (!ValidateFmtChunk(data.Slice((int)chunkDataStart, (int)chunkSize), out fmtBlockAlign, out error))
                {
                    return false;
                }

                hasFmt = true;
            }
            else if (chunkId.SequenceEqual("data"u8))
            {
                hasData = true;
                totalDataBytes += chunkSize;
            }

            if (chunkEnd == riffEnd)
            {
                break;
            }

            offset = chunkEnd + (chunkSize & 1);
            if (offset > riffEnd)
            {
                error = "WAV odd-sized chunk padding exceeds the declared RIFF container length.";
                return false;
            }
        }

        if (!hasFmt)
        {
            error = "WAV is missing a required 'fmt ' chunk.";
            return false;
        }

        if (!hasData || totalDataBytes <= 0)
        {
            error = "WAV is missing a non-empty 'data' chunk.";
            return false;
        }

        if (fmtBlockAlign > 0 && totalDataBytes < fmtBlockAlign)
        {
            error = "WAV 'data' chunk is smaller than a single audio frame.";
            return false;
        }

        error = null;
        return true;
    }

    private static bool ValidateFmtChunk(
        ReadOnlySpan<byte> fmt,
        out ushort blockAlign,
        out string? error)
    {
        blockAlign = 0;
        if (fmt.Length < 16)
        {
            error = "WAV 'fmt ' chunk is shorter than 16 bytes.";
            return false;
        }

        var audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(0, 2));
        var channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(2, 2));
        var sampleRate = BinaryPrimitives.ReadUInt32LittleEndian(fmt.Slice(4, 4));
        var byteRate = BinaryPrimitives.ReadUInt32LittleEndian(fmt.Slice(8, 4));
        blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(12, 2));
        var bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(14, 2));

        if (audioFormat == 0 || channels == 0 || sampleRate == 0 || byteRate == 0 || blockAlign == 0)
        {
            error = "WAV 'fmt ' chunk declares zero format, channel count, sample rate, byte rate, or block alignment.";
            return false;
        }

        if (audioFormat is FormatPcm or FormatIeeeFloat)
        {
            if (bitsPerSample == 0 || bitsPerSample % 8 != 0)
            {
                error = "WAV 'fmt ' chunk declares invalid bits-per-sample for PCM/IEEE float audio.";
                return false;
            }

            var expectedBlockAlign = channels * (bitsPerSample / 8);
            if (blockAlign != expectedBlockAlign)
            {
                error = "WAV 'fmt ' chunk block alignment does not match channels and sample width.";
                return false;
            }
        }

        error = null;
        return true;
    }
}
