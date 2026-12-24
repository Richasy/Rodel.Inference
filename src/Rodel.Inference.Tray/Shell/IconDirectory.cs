// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;

namespace Rodel.Inference.Tray;

/// <summary>
/// Picks the image inside an <c>.ico</c> that best matches the size the Shell is asking for.
/// </summary>
/// <remarks>
/// <para>
/// The icons travel as managed resources and become <c>HICON</c>s through
/// <c>CreateIconFromResourceEx</c>, which takes <em>one</em> image rather than a whole icon file —
/// so the directory has to be read here. The alternative that upstream chose is writing the bytes
/// to a temporary file and calling <c>LoadImage</c> with <c>LR_LOADFROMFILE</c>
/// (<c>ollama/app/wintray/tray.go</c> <c>iconBytesToFilePath</c>), which leaves a file per icon in
/// the temp directory forever.
/// </para>
/// <para>
/// Choosing rather than taking the first entry is what makes the icon crisp on a high-DPI display:
/// the notification area asks for <c>SM_CXSMICON</c>, which is 16 at 100 % and 32 at 200 %, and an
/// icon scaled up from 16 is the blurry tray icon everybody recognises.
/// </para>
/// </remarks>
internal static class IconDirectory
{
    private const int HeaderLength = 6;
    private const int EntryLength = 16;

    /// <summary>
    /// Finds the image to hand to <c>CreateIconFromResourceEx</c>.
    /// </summary>
    /// <param name="file">The complete <c>.ico</c> file.</param>
    /// <param name="desiredSize">The width the Shell asked for, in pixels.</param>
    /// <param name="offset">Where the chosen image starts.</param>
    /// <param name="length">How long the chosen image is.</param>
    /// <returns>Whether a usable image was found.</returns>
    public static bool TrySelect(ReadOnlySpan<byte> file, int desiredSize, out int offset, out int length)
    {
        offset = 0;
        length = 0;

        if (file.Length < HeaderLength || BinaryPrimitives.ReadUInt16LittleEndian(file[2..]) != 1)
        {
            return false;
        }

        int count = BinaryPrimitives.ReadUInt16LittleEndian(file[4..]);
        if (count == 0 || file.Length < HeaderLength + (EntryLength * count))
        {
            return false;
        }

        var bestDistance = int.MaxValue;
        var bestSize = 0;

        for (var i = 0; i < count; i++)
        {
            var entry = file.Slice(HeaderLength + (EntryLength * i), EntryLength);

            // A zero in the byte-wide width means 256; the field cannot express it directly.
            var width = entry[0] == 0 ? 256 : entry[0];
            var entryLength = BinaryPrimitives.ReadInt32LittleEndian(entry[8..]);
            var entryOffset = BinaryPrimitives.ReadInt32LittleEndian(entry[12..]);

            if (entryLength <= 0 || entryOffset < 0 || (long)entryOffset + entryLength > file.Length)
            {
                continue;
            }

            // Nearest size, and on a tie the larger one: downscaling keeps detail that upscaling
            // has already thrown away.
            var distance = Math.Abs(width - desiredSize);
            if (distance > bestDistance || (distance == bestDistance && width <= bestSize))
            {
                continue;
            }

            bestDistance = distance;
            bestSize = width;
            offset = entryOffset;
            length = entryLength;
        }

        return length > 0;
    }
}
