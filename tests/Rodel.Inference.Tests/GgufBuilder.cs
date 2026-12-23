// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Builds GGUF byte streams in memory.
/// </summary>
/// <remarks>
/// Every GGUF test synthesizes its input rather than checking in a model file. A real artifact is
/// gigabytes, cannot be varied to exercise a malformed field, and would make the test suite depend
/// on a download. Upstream tests the same reader the same way.
/// </remarks>
internal sealed class GgufBuilder
{
    private readonly List<byte> _keyValues = [];
    private readonly List<byte> _tensors = [];
    private ulong _keyValueCount;
    private ulong _tensorCount;

    public uint Version { get; set; } = 3;

    public uint Magic { get; set; } = 0x46554747;

    public GgufBuilder String(string key, string value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 8);
        WriteString(_keyValues, value);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder UInt32Value(string key, uint value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 4);
        WriteUInt32(_keyValues, value);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder Int32Value(string key, int value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 5);
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        _keyValues.AddRange(buffer);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder Float32Value(string key, float value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 6);
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(buffer, value);
        _keyValues.AddRange(buffer);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder Float64Value(string key, double value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 12);
        Span<byte> buffer = stackalloc byte[8];
        BinaryPrimitives.WriteDoubleLittleEndian(buffer, value);
        _keyValues.AddRange(buffer);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder Int64Value(string key, long value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 11);
        Span<byte> buffer = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(buffer, value);
        _keyValues.AddRange(buffer);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder UInt64Value(string key, ulong value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 10);
        WriteUInt64(_keyValues, value);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder Float32Array(string key, int count, float value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 9);
        WriteUInt32(_keyValues, 6);
        WriteUInt64(_keyValues, (ulong)count);
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(buffer, value);
        for (var i = 0; i < count; i++)
        {
            _keyValues.AddRange(buffer);
        }

        _keyValueCount++;
        return this;
    }

    public GgufBuilder Int32Array(string key, int count, int value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 9);
        WriteUInt32(_keyValues, 5);
        WriteUInt64(_keyValues, (ulong)count);
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        for (var i = 0; i < count; i++)
        {
            _keyValues.AddRange(buffer);
        }

        _keyValueCount++;
        return this;
    }

    public GgufBuilder BoolValue(string key, bool value)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 7);
        _keyValues.Add(value ? (byte)1 : (byte)0);
        _keyValueCount++;
        return this;
    }

    public GgufBuilder UInt32Array(string key, params uint[] values)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 9);
        WriteUInt32(_keyValues, 4);
        WriteUInt64(_keyValues, (ulong)values.Length);
        foreach (var value in values)
        {
            WriteUInt32(_keyValues, value);
        }

        _keyValueCount++;
        return this;
    }

    public GgufBuilder BoolArray(string key, params bool[] values)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 9);
        WriteUInt32(_keyValues, 7);
        WriteUInt64(_keyValues, (ulong)values.Length);
        foreach (var value in values)
        {
            _keyValues.Add(value ? (byte)1 : (byte)0);
        }

        _keyValueCount++;
        return this;
    }

    public GgufBuilder StringArray(string key, params string[] values)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, 9);
        WriteUInt32(_keyValues, 8);
        WriteUInt64(_keyValues, (ulong)values.Length);
        foreach (var value in values)
        {
            WriteString(_keyValues, value);
        }

        _keyValueCount++;
        return this;
    }

    public GgufBuilder RawValue(string key, uint type, byte[] payload)
    {
        WriteKey(key);
        WriteUInt32(_keyValues, type);
        _keyValues.AddRange(payload);
        _keyValueCount++;
        return this;
    }

    /// <summary>Adds a tensor description. Only the shape and type matter to the reader.</summary>
    public GgufBuilder Tensor(string name, uint type, params ulong[] dimensions)
    {
        WriteString(_tensors, name);
        WriteUInt32(_tensors, (uint)dimensions.Length);
        foreach (var dimension in dimensions)
        {
            if (Version == 1)
            {
                WriteUInt32(_tensors, (uint)dimension);
            }
            else
            {
                WriteUInt64(_tensors, dimension);
            }
        }

        WriteUInt32(_tensors, type);
        WriteUInt64(_tensors, 0);
        _tensorCount++;
        return this;
    }

    public byte[] Build()
    {
        var bytes = new List<byte>();
        WriteUInt32(bytes, Magic);
        WriteUInt32(bytes, Version);

        if (Version == 1)
        {
            WriteUInt32(bytes, (uint)_tensorCount);
            WriteUInt32(bytes, (uint)_keyValueCount);
        }
        else
        {
            WriteUInt64(bytes, _tensorCount);
            WriteUInt64(bytes, _keyValueCount);
        }

        bytes.AddRange(_keyValues);
        bytes.AddRange(_tensors);
        return [.. bytes];
    }

    public MemoryStream Stream() => new(Build(), writable: false);

    /// <summary>A minimal but complete model header, which individual tests then vary.</summary>
    public static GgufBuilder Model(string architecture = "llama")
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", architecture);
        builder.UInt32Value("general.file_type", 15);
        builder.UInt32Value($"{architecture}.block_count", 32);
        builder.UInt32Value($"{architecture}.embedding_length", 4096);
        builder.UInt32Value($"{architecture}.context_length", 8192);
        builder.UInt32Value($"{architecture}.attention.head_count", 32);
        builder.UInt32Value($"{architecture}.attention.head_count_kv", 8);
        return builder;
    }

    private void WriteKey(string key) => WriteString(_keyValues, key);

    private void WriteString(List<byte> target, string value)
    {
        var utf8 = Encoding.UTF8.GetBytes(value);
        if (Version == 1)
        {
            WriteUInt64(target, (ulong)utf8.Length + 1);
            target.AddRange(utf8);
            target.Add(0);
            return;
        }

        WriteUInt64(target, (ulong)utf8.Length);
        target.AddRange(utf8);
    }

    private static void WriteUInt32(List<byte> target, uint value)
    {
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(buffer, value);
        target.AddRange(buffer);
    }

    private static void WriteUInt64(List<byte> target, ulong value)
    {
        Span<byte> buffer = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(buffer, value);
        target.AddRange(buffer);
    }
}
