// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>The value types a GGUF key/value pair can hold.</summary>
/// <remarks>The numbering is the on-disk encoding; see <c>llama.cpp/ggml/include/gguf.h</c>.</remarks>
internal enum GgufValueType
{
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

/// <summary>
/// An array value, kept as its length plus its numeric elements when there are few enough to matter.
/// </summary>
/// <remarks>
/// The vocabulary array holds hundreds of thousands of strings and only its length is ever needed,
/// so elements are retained only for short numeric arrays — the per-layer head counts some
/// architectures declare. Materializing a vocabulary would dominate the cost of inspecting a model.
/// </remarks>
/// <param name="Length">How many elements the array declares.</param>
/// <param name="Values">The elements, when they were retained.</param>
internal sealed record GgufArray(long Length, long[]? Values);

/// <summary>Raised when a file is not a GGUF artifact, or is one this reader cannot trust.</summary>
public sealed class GgufFormatException : Exception
{
    /// <summary>Creates the exception.</summary>
    /// <param name="message">What was wrong with the file.</param>
    public GgufFormatException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception.</summary>
    /// <param name="message">What was wrong with the file.</param>
    /// <param name="innerException">The underlying failure.</param>
    public GgufFormatException(string message, Exception innerException)
        : base(message, innerException)
    {
    }

    /// <summary>Creates the exception.</summary>
    public GgufFormatException()
    {
    }
}

/// <summary>
/// The metadata block at the head of a GGUF file.
/// </summary>
/// <remarks>
/// <para>
/// Only the header is read. A quantized model is routinely tens of gigabytes, and the tensor data
/// carries nothing this layer needs: sizes are computed from the declared shapes and types rather
/// than by touching the bytes.
/// </para>
/// <para>
/// Keys follow upstream's convention. Anything outside the <c>general.</c> and <c>tokenizer.</c>
/// namespaces is prefixed with the architecture, so a caller asks for <c>block_count</c> and this
/// type resolves <c>qwen3.block_count</c>.
/// </para>
/// </remarks>
public sealed class GgufMetadata
{
    private const uint MagicLittleEndian = 0x46554747; // "GGUF", little-endian.
    private const uint MagicBigEndian = 0x47475546;
    private const uint DefaultAlignment = 32;

    // Bounds the damage a corrupt or hostile length field can do. Without these, one bad 64-bit
    // length asks for an unbounded allocation before anything has a chance to reject the file.
    private const ulong MaxStringLength = 1 << 20;
    private const ulong MaxEntryCount = 1 << 24;
    private const int MaxRetainedArrayElements = 1024;
    private const uint MaxTensorDimensions = 4;

    // Matches upstream's llama_model_loader::lazy_read::add auto threshold (4 GiB) and the
    // architectures that actually mark per_layer_token_embd.weight with TENSOR_READ_LAZY (notably
    // excluding gemma3n, which keeps the same tensor name resident).
    private const ulong LazyAutoThresholdBytes = 4UL * 1024 * 1024 * 1024;
    private const string PerLayerTokenEmbedding = "per_layer_token_embd.weight";

    internal static bool SupportsLazyPerLayerEmbedding(string architecture) =>
        architecture is "gemma4" or "qwen4exp" or "deepseek41" or "hy-v4-flash";

    private readonly Dictionary<string, object> _values;

    private GgufMetadata(
        uint version,
        string architecture,
        Dictionary<string, object> values,
        ulong tensorElementCount,
        bool hasRerankHead,
        ulong lazyWeightsBytes)
    {
        Version = version;
        Architecture = architecture;
        _values = values;
        TensorElementCount = tensorElementCount;
        HasRerankHead = hasRerankHead;
        LazyWeightsBytes = lazyWeightsBytes;
    }

    /// <summary>The GGUF version the file declares.</summary>
    public uint Version { get; }

    /// <summary>The value of <c>general.architecture</c>.</summary>
    public string Architecture { get; }

    /// <summary>
    /// Bytes of tensors in this file that llama.cpp reads lazily from disk under its default
    /// <c>--lazy-mode auto</c> (such as <c>per_layer_token_embd.weight</c> above 4 GiB).
    /// </summary>
    public ulong LazyWeightsBytes { get; }

    /// <summary>
    /// Whether the file carries a classification output head, which is what makes it a reranker.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Read from the tensor names, because nothing in the metadata says it. Measured across three
    /// real models: <c>bge-reranker-v2-m3</c> carries <c>cls.output.weight</c> and has no
    /// <c>pooling_type</c> key at all, while <c>embeddinggemma-300M</c> has the key and no <c>cls</c>
    /// tensors, and a plain chat model has neither. The tensor is what discriminates.
    /// </para>
    /// <para>
    /// llama.cpp creates the same tensor and comments it <c>// output rerank head</c>
    /// (<c>models/qwen3.cpp</c>). It also notes that a few rerankers project straight from
    /// <c>cls</c> with no <c>cls.output</c> — jina-reranker-v1-tiny-en is its example
    /// (<c>llama-graph.cpp</c>). Those are not recognised here: a bare <c>cls</c> is also the
    /// pretraining pooler an ordinary BERT encoder carries, and mistaking an embedding model for a
    /// reranker would answer with confident nonsense rather than with a refusal.
    /// </para>
    /// </remarks>
    public bool HasRerankHead { get; }

    /// <summary>
    /// Total elements across all declared tensors.
    /// </summary>
    /// <remarks>
    /// This is the parameter count for models that omit <c>general.parameter_count</c>, which many
    /// third-party quantizations do.
    /// </remarks>
    public ulong TensorElementCount { get; }

    /// <summary>
    /// Reads the header of a GGUF file.
    /// </summary>
    /// <param name="stream">A readable stream positioned at the start of the file.</param>
    /// <returns>The parsed metadata.</returns>
    /// <exception cref="GgufFormatException">The stream is not a GGUF file this reader can parse.</exception>
    public static GgufMetadata Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        try
        {
            return ReadCore(stream, requireArchitecture: true);
        }
        catch (EndOfStreamException exception)
        {
            throw new GgufFormatException("The file ends inside its GGUF header.", exception);
        }
        catch (OverflowException exception)
        {
            throw new GgufFormatException("The GGUF header declares tensor shapes that overflow.", exception);
        }
    }

    /// <summary>
    /// Reads only the lazy-tensor byte total from a GGUF header, including trailing shards that omit
    /// <c>general.architecture</c>.
    /// </summary>
    internal static ulong ReadLazyWeightsBytes(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        try
        {
            return ReadCore(stream, requireArchitecture: false).LazyWeightsBytes;
        }
        catch (EndOfStreamException exception)
        {
            throw new GgufFormatException("The file ends inside its GGUF header.", exception);
        }
        catch (OverflowException exception)
        {
            throw new GgufFormatException("The GGUF header declares tensor shapes that overflow.", exception);
        }
    }

    /// <summary>Gets a string value, resolving the architecture prefix.</summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The value, or null when the key is absent or is not a string.</returns>
    public string? GetString(string key) => Resolve(key) as string;

    /// <summary>Whether a key is present, resolving the architecture prefix.</summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>True when the key exists.</returns>
    public bool Contains(string key) => Resolve(key) is not null;

    /// <summary>Gets a boolean value, resolving the architecture prefix.</summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The value, or null when the key is absent or is not a boolean.</returns>
    /// <remarks>
    /// Separate from <see cref="Contains"/> because a declared <c>false</c> is a real answer. A
    /// projector for a vision-only model carries <c>clip.has_audio_encoder</c> set to false, so
    /// presence alone would report it as able to hear.
    /// </remarks>
    public bool? GetBool(string key) => Resolve(key) as bool?;

    /// <summary>Gets the element count of an array value, resolving the architecture prefix.</summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The element count, or null when the key is absent or is not an array.</returns>
    public long? GetArrayLength(string key) => (Resolve(key) as GgufArray)?.Length;

    /// <summary>
    /// Lists the keys beginning with a prefix, exactly as the file spells them.
    /// </summary>
    /// <param name="prefix">The prefix to match.</param>
    /// <returns>The matching keys, ordered.</returns>
    /// <remarks>
    /// The architecture prefix is not applied: this answers "what does this file actually carry",
    /// which is a different question from "what is the value of this known key". It exists for the
    /// named chat templates — a model may publish <c>tokenizer.chat_template.tool_use</c> beside
    /// the plain one, and nothing can ask for a name it does not already know.
    /// </remarks>
    public IReadOnlyList<string> KeysStartingWith(string prefix)
    {
        ArgumentNullException.ThrowIfNull(prefix);

        return [.. _values.Keys.Where(key => key.StartsWith(prefix, StringComparison.Ordinal)).Order(StringComparer.Ordinal)];
    }

    /// <summary>
    /// Gets an integer value, resolving the architecture prefix.
    /// </summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The value, or null when the key is absent or is not an integer.</returns>
    /// <remarks>
    /// Every GGUF integer width widens to <see cref="long"/>. Upstream writes the same logical
    /// quantity at different widths across model families, so matching on the exact declared type
    /// would produce a reader that works for one model and fails on the next.
    /// </remarks>
    public long? GetInt64(string key) => AsInt64(Resolve(key));

    /// <summary>
    /// Gets every element of a value upstream writes as one entry per block.
    /// </summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The elements, or null when the key is absent or is not an array.</returns>
    /// <remarks>
    /// <see cref="GetInt64OrMax"/> answers "how wide is a layer" and deliberately cannot answer
    /// "how many layers are there of each kind": a hybrid model declares
    /// <c>attention.head_count_kv</c> as <c>[0, 0, 0, 4, ...]</c>, where the zeros mark blocks that
    /// hold a recurrent state instead of a KV cache, and the maximum of that array is the width of
    /// the blocks that are <em>not</em> zero. Both readings are needed and neither substitutes for
    /// the other.
    /// </remarks>
    public IReadOnlyList<long>? GetInt64Array(string key) =>
        Resolve(key) is GgufArray { Values: { } values } ? values : null;

    /// <summary>
    /// Gets an integer that upstream writes either as a scalar or as one value per block.
    /// </summary>
    /// <param name="key">Key, without the architecture prefix.</param>
    /// <returns>The largest declared value, or null when the key is absent.</returns>
    /// <remarks>
    /// Architectures with per-layer head counts declare an array. The maximum is taken because it is
    /// what bounds the allocation; taking the first element would under-size a model whose layers
    /// differ, which is the shape of the sliding-window under-estimate in ollama#9987. It is also
    /// why this is the wrong reader for counting blocks — see <see cref="GetInt64Array"/>.
    /// </remarks>
    public long? GetInt64OrMax(string key)
    {
        if (Resolve(key) is GgufArray { Values: { Length: > 0 } values })
        {
            var max = values[0];
            for (var i = 1; i < values.Length; i++)
            {
                max = Math.Max(max, values[i]);
            }

            return max;
        }

        return GetInt64(key);
    }

    private static long? AsInt64(object? value) => value switch
    {
        byte scalar => scalar,
        sbyte scalar => scalar,
        ushort scalar => scalar,
        short scalar => scalar,
        uint scalar => scalar,
        int scalar => scalar,
        ulong scalar when scalar <= long.MaxValue => (long)scalar,
        long scalar => scalar,
        bool scalar => scalar ? 1 : 0,
        _ => null,
    };

    private object? Resolve(string key)
    {
        if (_values.TryGetValue(key, out var direct))
        {
            return direct;
        }

        if (key.StartsWith("general.", StringComparison.Ordinal)
            || key.StartsWith("tokenizer.", StringComparison.Ordinal))
        {
            return null;
        }

        return _values.TryGetValue($"{Architecture}.{key}", out var prefixed) ? prefixed : null;
    }

    private static GgufMetadata ReadCore(Stream stream, bool requireArchitecture)
    {
        var magic = ReadUInt32(stream);
        if (magic == MagicBigEndian)
        {
            throw new GgufFormatException("Big-endian GGUF files are not supported.");
        }

        if (magic != MagicLittleEndian)
        {
            throw new GgufFormatException(
                $"Not a GGUF file: expected the magic 'GGUF', found 0x{magic:X8}.");
        }

        var version = ReadUInt32(stream);
        if (version is 0 or > 3)
        {
            throw new GgufFormatException(
                $"GGUF version {version} is not supported; this reader understands versions 1 to 3.");
        }

        // Version 1 wrote both counts as 32-bit. Reading them as 64-bit would swallow the first
        // key's length as part of the count and yield a plausible-looking but wrong header.
        var tensorCount = version == 1 ? ReadUInt32(stream) : ReadUInt64(stream);
        var keyValueCount = version == 1 ? ReadUInt32(stream) : ReadUInt64(stream);

        if (tensorCount > MaxEntryCount || keyValueCount > MaxEntryCount)
        {
            throw new GgufFormatException(
                $"The GGUF header declares {tensorCount} tensors and {keyValueCount} metadata entries, "
                + "which is beyond what any real model contains.");
        }

        var values = new Dictionary<string, object>(StringComparer.Ordinal);
        for (var i = 0UL; i < keyValueCount; i++)
        {
            var key = ReadString(stream, version);
            var type = (GgufValueType)ReadUInt32(stream);
            values[key] = ReadValue(stream, type, version);
        }

        string architecture;
        if (values.GetValueOrDefault("general.architecture") is string declaredArchitecture)
        {
            architecture = declaredArchitecture;
        }
        else if (requireArchitecture)
        {
            throw new GgufFormatException("The GGUF file declares no 'general.architecture'.");
        }
        else
        {
            architecture = string.Empty;
        }

        var alignment = AsInt64(values.GetValueOrDefault("general.alignment")) is { } declared
            ? (uint)declared
            : DefaultAlignment;

        if (alignment == 0 || (alignment & (alignment - 1)) != 0)
        {
            throw new GgufFormatException($"The GGUF alignment {alignment} is not a power of two.");
        }

        var allowLazyPerLayerEmbedding = !requireArchitecture || SupportsLazyPerLayerEmbedding(architecture);
        var (elementCount, hasRerankHead, lazyWeightsBytes) = ReadTensorInfos(
            stream,
            tensorCount,
            version,
            allowLazyPerLayerEmbedding);
        return new GgufMetadata(version, architecture, values, elementCount, hasRerankHead, lazyWeightsBytes);
    }

    /// <summary>
    /// Walks the tensor descriptors, summing their elements and validating their geometry.
    /// </summary>
    /// <remarks>
    /// Nothing is read from the tensor data itself. The walk exists to count parameters, track
    /// tensors above the lazy-read threshold, and reject files whose quantized rows are not a whole
    /// number of blocks, which is the shape a truncated or mis-transferred artifact takes.
    /// </remarks>
    private static (ulong ElementTotal, bool HasRerankHead, ulong LazyWeightsBytes) ReadTensorInfos(
        Stream stream,
        ulong tensorCount,
        uint version,
        bool allowLazyPerLayerEmbedding)
    {
        const string RerankHead = "cls.output.weight";

        var elementTotal = 0UL;
        var hasRerankHead = false;
        var lazyWeightsBytes = 0UL;

        for (var i = 0UL; i < tensorCount; i++)
        {
            // The name is the only place a reranker or a lazy per-layer embedding announces itself.
            var name = ReadString(stream, version);
            if (string.Equals(name, RerankHead, StringComparison.Ordinal))
            {
                hasRerankHead = true;
            }

            var dimensionCount = ReadUInt32(stream);
            if (dimensionCount > MaxTensorDimensions)
            {
                throw new GgufFormatException(
                    $"A tensor declares {dimensionCount} dimensions; GGUF permits at most {MaxTensorDimensions}.");
            }

            var elements = 1UL;
            var firstDimension = 0UL;
            for (var d = 0U; d < dimensionCount; d++)
            {
                var extent = version == 1 ? ReadUInt32(stream) : ReadUInt64(stream);
                if (d == 0)
                {
                    firstDimension = extent;
                }

                elements = checked(elements * Math.Max(extent, 1));
            }

            var type = (GgmlType)ReadUInt32(stream);
            _ = ReadUInt64(stream);

            var blockSize = GgmlTypeInfo.BlockSize(type);
            if (firstDimension % blockSize != 0)
            {
                throw new GgufFormatException(
                    $"A tensor's first dimension {firstDimension} is not a multiple of the "
                    + $"{blockSize}-element block {type} quantizes in.");
            }

            if (allowLazyPerLayerEmbedding && string.Equals(name, PerLayerTokenEmbedding, StringComparison.Ordinal))
            {
                var bytes = GgmlTypeInfo.TensorBytes(type, elements);
                if (bytes > LazyAutoThresholdBytes)
                {
                    lazyWeightsBytes = checked(lazyWeightsBytes + bytes);
                }
            }

            elementTotal = checked(elementTotal + elements);
        }

        return (elementTotal, hasRerankHead, lazyWeightsBytes);
    }

    private static object ReadValue(Stream stream, GgufValueType type, uint version) => type switch
    {
        GgufValueType.UInt8 => ReadExactly(stream, 1)[0],
        GgufValueType.Int8 => (sbyte)ReadExactly(stream, 1)[0],
        GgufValueType.UInt16 => BinaryPrimitives.ReadUInt16LittleEndian(ReadExactly(stream, 2)),
        GgufValueType.Int16 => BinaryPrimitives.ReadInt16LittleEndian(ReadExactly(stream, 2)),
        GgufValueType.UInt32 => ReadUInt32(stream),
        GgufValueType.Int32 => BinaryPrimitives.ReadInt32LittleEndian(ReadExactly(stream, 4)),
        GgufValueType.Float32 => BinaryPrimitives.ReadSingleLittleEndian(ReadExactly(stream, 4)),
        GgufValueType.Bool => ReadExactly(stream, 1)[0] != 0,
        GgufValueType.String => ReadString(stream, version),
        GgufValueType.UInt64 => ReadUInt64(stream),
        GgufValueType.Int64 => BinaryPrimitives.ReadInt64LittleEndian(ReadExactly(stream, 8)),
        GgufValueType.Float64 => BinaryPrimitives.ReadDoubleLittleEndian(ReadExactly(stream, 8)),
        GgufValueType.Array => ReadArray(stream, version),
        _ => throw new GgufFormatException($"Unknown GGUF value type {(int)type}."),
    };

    private static GgufArray ReadArray(Stream stream, uint version)
    {
        var elementType = (GgufValueType)ReadUInt32(stream);
        var length = ReadUInt64(stream);

        if (elementType == GgufValueType.Array)
        {
            throw new GgufFormatException("Nested GGUF arrays are not supported.");
        }

        if (length > MaxEntryCount)
        {
            throw new GgufFormatException($"A GGUF array declares {length} elements.");
        }

        // Every element still has to be walked past, because the next key follows the array's bytes
        // and there is no length prefix to seek by for a string array.
        var retain = elementType is not GgufValueType.String && length <= MaxRetainedArrayElements;
        var values = retain ? new long[length] : null;

        for (var i = 0UL; i < length; i++)
        {
            var element = ReadValue(stream, elementType, version);
            values?[i] = AsInt64(element) ?? 0;
        }

        return new GgufArray((long)length, values);
    }

    private static string ReadString(Stream stream, uint version)
    {
        var length = ReadUInt64(stream);
        if (length > MaxStringLength)
        {
            throw new GgufFormatException(
                $"A GGUF string declares {length} bytes, beyond the {MaxStringLength}-byte limit.");
        }

        // Version 1 counted the NUL terminator in the length, so zero bytes is not an empty string,
        // it is a string missing its terminator - and therefore a misread header.
        if (version == 1 && length == 0)
        {
            throw new GgufFormatException("A GGUF v1 string declares zero bytes, but must include its terminator.");
        }

        var bytes = ReadExactly(stream, (int)length);

        if (version == 1 && bytes.Length > 0 && bytes[^1] == 0)
        {
            return Encoding.UTF8.GetString(bytes.AsSpan(0, bytes.Length - 1));
        }

        return Encoding.UTF8.GetString(bytes);
    }

    private static uint ReadUInt32(Stream stream) =>
        BinaryPrimitives.ReadUInt32LittleEndian(ReadExactly(stream, 4));

    private static ulong ReadUInt64(Stream stream) =>
        BinaryPrimitives.ReadUInt64LittleEndian(ReadExactly(stream, 8));

    private static byte[] ReadExactly(Stream stream, int count)
    {
        if (count == 0)
        {
            return [];
        }

        var buffer = new byte[count];
        stream.ReadExactly(buffer);
        return buffer;
    }
}
