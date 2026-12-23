// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Text;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Buffered, low-allocation binary reader for GGUF headers.
/// </summary>
/// <remarks>
/// Uses <c>stackalloc</c> for primitive reads and short strings plus a single pooled read buffer
/// for bulk-skipping discarded vocabulary and numeric arrays without per-element heap allocations.
/// Seekable streams are rewound by any unread buffered bytes on disposal so stream position remains
/// exact.
/// </remarks>
internal struct GgufReader : IDisposable
{
    private const int BufferSize = 16 * 1024;
    private const int StackStringThreshold = 256;

    private readonly Stream _stream;
    private readonly ulong _maxStringLength;
    private readonly bool _canSeek;
    private byte[]? _buffer;
    private int _pos;
    private int _count;

    public GgufReader(Stream stream, ulong maxStringLength)
    {
        _stream = stream;
        _maxStringLength = maxStringLength;
        _canSeek = stream.CanSeek;
        _buffer = ArrayPool<byte>.Shared.Rent(BufferSize);
        _pos = 0;
        _count = 0;
    }

    public byte ReadByte()
    {
        if (_pos >= _count)
        {
            FillBuffer();
        }

        return _buffer![_pos++];
    }

    public ushort ReadUInt16()
    {
        Span<byte> buf = stackalloc byte[2];
        ReadExactly(buf);
        return BinaryPrimitives.ReadUInt16LittleEndian(buf);
    }

    public short ReadInt16()
    {
        Span<byte> buf = stackalloc byte[2];
        ReadExactly(buf);
        return BinaryPrimitives.ReadInt16LittleEndian(buf);
    }

    public uint ReadUInt32()
    {
        Span<byte> buf = stackalloc byte[4];
        ReadExactly(buf);
        return BinaryPrimitives.ReadUInt32LittleEndian(buf);
    }

    public int ReadInt32()
    {
        Span<byte> buf = stackalloc byte[4];
        ReadExactly(buf);
        return BinaryPrimitives.ReadInt32LittleEndian(buf);
    }

    public ulong ReadUInt64()
    {
        Span<byte> buf = stackalloc byte[8];
        ReadExactly(buf);
        return BinaryPrimitives.ReadUInt64LittleEndian(buf);
    }

    public long ReadInt64()
    {
        Span<byte> buf = stackalloc byte[8];
        ReadExactly(buf);
        return BinaryPrimitives.ReadInt64LittleEndian(buf);
    }

    public float ReadSingle()
    {
        Span<byte> buf = stackalloc byte[4];
        ReadExactly(buf);
        return BinaryPrimitives.ReadSingleLittleEndian(buf);
    }

    public double ReadDouble()
    {
        Span<byte> buf = stackalloc byte[8];
        ReadExactly(buf);
        return BinaryPrimitives.ReadDoubleLittleEndian(buf);
    }

    public string ReadString(uint version)
    {
        var length = ReadUInt64();
        if (length > _maxStringLength)
        {
            throw new GgufFormatException(
                $"A GGUF string declares {length} bytes, beyond the {_maxStringLength}-byte limit.");
        }

        // Version 1 counted the NUL terminator in the length, so zero bytes is not an empty
        // string, it is a string missing its terminator - and therefore a misread header.
        if (version == 1 && length == 0)
        {
            throw new GgufFormatException("A GGUF v1 string declares zero bytes, but must include its terminator.");
        }

        if (length == 0)
        {
            return string.Empty;
        }

        var byteCount = (int)length;
        if (byteCount <= StackStringThreshold)
        {
            Span<byte> stack = stackalloc byte[byteCount];
            ReadExactly(stack);
            return DecodeString(stack, version);
        }

        var rented = ArrayPool<byte>.Shared.Rent(byteCount);
        try
        {
            var span = rented.AsSpan(0, byteCount);
            ReadExactly(span);
            return DecodeString(span, version);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    public void SkipString(uint version)
    {
        var length = ReadUInt64();
        if (length > _maxStringLength)
        {
            throw new GgufFormatException(
                $"A GGUF string declares {length} bytes, beyond the {_maxStringLength}-byte limit.");
        }

        if (version == 1)
        {
            if (length == 0)
            {
                throw new GgufFormatException("A GGUF v1 string declares zero bytes, but must include its terminator.");
            }

            if (length > 1)
            {
                SkipExact(length - 1);
            }

            if (ReadByte() != 0)
            {
                throw new GgufFormatException("A GGUF v1 string is missing its NUL terminator.");
            }

            return;
        }

        if (length > 0)
        {
            SkipExact(length);
        }
    }

    public void SkipExact(ulong count)
    {
        if (count == 0)
        {
            return;
        }

        var buffered = (ulong)(_count - _pos);
        if (count <= buffered)
        {
            _pos += (int)count;
            return;
        }

        count -= buffered;
        _pos = 0;
        _count = 0;

        if (_canSeek)
        {
            var remainingInStream = _stream.Length - _stream.Position;
            if (remainingInStream < 0 || count > (ulong)remainingInStream)
            {
                throw new EndOfStreamException();
            }

            _stream.Seek((long)count, SeekOrigin.Current);
            return;
        }

        while (count > 0)
        {
            var toRead = (int)Math.Min(count, (ulong)_buffer!.Length);
            var read = _stream.Read(_buffer, 0, toRead);
            if (read == 0)
            {
                throw new EndOfStreamException();
            }

            count -= (ulong)read;
        }
    }

    public void Dispose()
    {
        if (_canSeek && _pos < _count)
        {
            _stream.Seek(_pos - _count, SeekOrigin.Current);
        }

        if (_buffer is not null)
        {
            ArrayPool<byte>.Shared.Return(_buffer);
            _buffer = null;
        }

        _pos = 0;
        _count = 0;
    }

    private void ReadExactly(Span<byte> destination)
    {
        var available = _count - _pos;
        if (available >= destination.Length)
        {
            _buffer.AsSpan(_pos, destination.Length).CopyTo(destination);
            _pos += destination.Length;
            return;
        }

        if (available > 0)
        {
            _buffer.AsSpan(_pos, available).CopyTo(destination);
            destination = destination[available..];
            _pos = 0;
            _count = 0;
        }

        if (destination.Length >= _buffer!.Length)
        {
            _stream.ReadExactly(destination);
            return;
        }

        while (destination.Length > 0)
        {
            FillBuffer();
            var copy = Math.Min(_count, destination.Length);
            _buffer.AsSpan(0, copy).CopyTo(destination);
            _pos = copy;
            destination = destination[copy..];
        }
    }

    private void FillBuffer()
    {
        var read = _stream.Read(_buffer!, 0, _buffer!.Length);
        if (read == 0)
        {
            throw new EndOfStreamException();
        }

        _pos = 0;
        _count = read;
    }

    private static string DecodeString(ReadOnlySpan<byte> bytes, uint version)
    {
        if (version == 1)
        {
            if (bytes[^1] != 0)
            {
                throw new GgufFormatException("A GGUF v1 string is missing its NUL terminator.");
            }

            return Encoding.UTF8.GetString(bytes[..^1]);
        }

        return Encoding.UTF8.GetString(bytes);
    }
}
