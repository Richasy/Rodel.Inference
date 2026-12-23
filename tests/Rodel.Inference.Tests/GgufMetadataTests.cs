// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class GgufMetadataTests
{
    [TestMethod]
    public void Read_ParsesHeaderAndArchitecture()
    {
        using var stream = GgufBuilder.Model("qwen3").Stream();

        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(3u, metadata.Version);
        Assert.AreEqual("qwen3", metadata.Architecture);
    }

    [TestMethod]
    public void Read_ResolvesTheArchitecturePrefix()
    {
        // A caller asks for "block_count" and gets "qwen3.block_count", which is what keeps the
        // reader from needing a per-architecture key table.
        using var stream = GgufBuilder.Model("qwen3").Stream();

        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(32, metadata.GetInt64("block_count"));
        Assert.AreEqual(4096, metadata.GetInt64("embedding_length"));
    }

    [TestMethod]
    public void Read_DoesNotPrefixGeneralOrTokenizerKeys()
    {
        var builder = GgufBuilder.Model("qwen3");
        builder.String("tokenizer.chat_template", "{{ x }}");

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual("qwen3", metadata.GetString("general.architecture"));
        Assert.AreEqual("{{ x }}", metadata.GetString("tokenizer.chat_template"));
    }

    [TestMethod]
    public void Read_WidensEveryIntegerWidth()
    {
        // Upstream writes the same logical quantity at different widths across model families, so a
        // reader that matched on the declared type would work for one model and fail on the next.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.UInt64Value("llama.block_count", 48);

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(48, metadata.GetInt64("block_count"));
    }

    [TestMethod]
    public void Read_TakesTheMaximumOfAPerLayerArray()
    {
        // Architectures with per-layer head counts declare an array; the maximum is what bounds the
        // allocation. Taking the first element under-sizes a model whose layers differ.
        var builder = new GgufBuilder();
        builder.String("general.architecture", "gemma3");
        builder.UInt32Array("gemma3.attention.head_count_kv", 4, 4, 16, 4);

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(16, metadata.GetInt64OrMax("attention.head_count_kv"));
    }

    [TestMethod]
    public void Read_CountsAVocabularyWithoutMaterializingIt()
    {
        var builder = GgufBuilder.Model();
        builder.StringArray("tokenizer.ggml.tokens", "a", "b", "c", "d");

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(4, metadata.GetArrayLength("tokenizer.ggml.tokens"));
    }

    [TestMethod]
    public void Read_CountsElementsFromShapeWithoutReadingData()
    {
        // The stream holds no tensor data at all. Counting from the declared shapes is what lets a
        // 40 GB model be inspected by reading a few kilobytes.
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.attn_q.weight", 0, 4096, 4096);

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(4096UL * 4096, metadata.TensorElementCount);
    }

    [TestMethod]
    public void Read_AcceptsAQuantizedTensorWhoseRowsAreWholeBlocks()
    {
        // Q4_K quantizes in blocks of 256, so a 256-wide row is valid and must not be rejected.
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.ffn_up.weight", 12, 256, 10);

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(2560UL, metadata.TensorElementCount);
    }

    [TestMethod]
    public void Read_HonoursVersion1NarrowCountsAndTerminatedStrings()
    {
        // Version 1 wrote both counts as 32-bit and NUL-terminated its strings. Reading them the
        // version 3 way swallows the first key's length and yields a plausible but wrong header.
        var builder = new GgufBuilder { Version = 1 };
        builder.String("general.architecture", "llama");
        builder.UInt32Value("llama.block_count", 12);

        using var stream = builder.Stream();
        var metadata = GgufMetadata.Read(stream);

        Assert.AreEqual(1u, metadata.Version);
        Assert.AreEqual("llama", metadata.Architecture);
        Assert.AreEqual(12, metadata.GetInt64("block_count"));
    }

    [TestMethod]
    public void Read_RejectsAFileThatIsNotGguf()
    {
        var builder = GgufBuilder.Model();
        builder.Magic = 0x12345678;

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "Not a GGUF file");
    }

    [TestMethod]
    public void Read_RejectsBigEndianWithADistinctMessage()
    {
        // The byte-swapped magic is a real file, just one this reader cannot decode. Saying so
        // beats reporting it as corruption.
        var builder = GgufBuilder.Model();
        builder.Magic = 0x47475546;

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "Big-endian");
    }

    [TestMethod]
    public void Read_RejectsAnUnsupportedVersion()
    {
        var builder = GgufBuilder.Model();
        builder.Version = 4;

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "version 4");
    }

    [TestMethod]
    public void Read_RejectsAnOversizedStringLengthWithoutAllocatingIt()
    {
        // One corrupt 64-bit length would otherwise ask for an unbounded allocation before anything
        // had a chance to reject the file.
        var builder = new GgufBuilder();
        builder.RawValue("general.architecture", 8, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "beyond the");
    }

    [TestMethod]
    public void Read_RejectsATruncatedHeader()
    {
        var bytes = GgufBuilder.Model().Build();
        using var stream = new MemoryStream(bytes[..(bytes.Length / 2)], writable: false);

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "ends inside");
    }

    [TestMethod]
    public void Read_RejectsAMisalignedQuantizedTensor()
    {
        // A Q4_K row that is not a multiple of 256 cannot be decoded, and silently rounding it would
        // misreport the model's size.
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.ffn_up.weight", 12, 100, 10);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "not a multiple");
    }

    [TestMethod]
    public void Read_RejectsAMissingArchitecture()
    {
        var builder = new GgufBuilder();
        builder.UInt32Value("llama.block_count", 32);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "general.architecture");
    }

    [TestMethod]
    public void Read_RejectsANonPowerOfTwoAlignment()
    {
        var builder = GgufBuilder.Model();
        builder.UInt32Value("general.alignment", 33);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "power of two");
    }

    [TestMethod]
    public void Read_RejectsNestedArrays()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.RawValue("llama.nested", 9, [9, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "Nested");
    }

    // The cases below mirror upstream's own malformed-GGUF suite
    // (ollama/fs/ggml/gguf_test.go: TestDecodeRejectsMalformedGGUFMetadata), so a file upstream
    // refuses is a file this reader refuses.

    [TestMethod]
    public void Read_RejectsAZeroLengthStringInVersion1()
    {
        // v1 counted the NUL terminator, so zero bytes is a string missing its terminator rather
        // than an empty one - which means the header is being read at the wrong offset.
        var builder = new GgufBuilder { Version = 1 };
        builder.RawValue("general.architecture", 8, [0, 0, 0, 0, 0, 0, 0, 0]);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "terminator");
    }

    [TestMethod]
    public void Read_RejectsAZeroAlignment()
    {
        // Zero would make the tensor-data padding calculation divide by zero.
        var builder = GgufBuilder.Model();
        builder.UInt32Value("general.alignment", 0);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "power of two");
    }

    [TestMethod]
    public void Read_RejectsTooManyTensorDimensions()
    {
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.attn_q.weight", 0, 2, 2, 2, 2, 2);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "dimensions");
    }

    [TestMethod]
    public void Read_RejectsATensorWhoseElementCountOverflows()
    {
        // Multiplying the declared extents must not wrap into a small, plausible size.
        var builder = GgufBuilder.Model();
        builder.Tensor("blk.0.attn_q.weight", 0, ulong.MaxValue, ulong.MaxValue);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "overflow");
    }

    [TestMethod]
    public void Read_RejectsAnOversizedArray()
    {
        var builder = new GgufBuilder();
        builder.String("general.architecture", "llama");
        builder.RawValue("llama.huge", 9, [4, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);

        using var stream = builder.Stream();

        var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
        StringAssert.Contains(error.Message, "elements");
    }

    [TestMethod]
    public void Read_RejectsZeroTensorExtents()
    {
        foreach (var dims in new[] { new ulong[] { 0, 4096 }, new ulong[] { 4096, 0 } })
        {
            var builder = GgufBuilder.Model();
            builder.Tensor("blk.0.attn_q.weight", 0, dims);

            using var stream = builder.Stream();

            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "zero extent");
        }
    }

    [TestMethod]
    public void Read_ValidatesAlignmentBeforeNarrowing()
    {
        // High bits set above uint32 with low 32 bits equal to 32 (would falsely look like 32 if narrowed first).
        var highBits = GgufBuilder.Model().UInt64Value("general.alignment", (1UL << 32) + 32UL);
        using (var stream = highBits.Stream())
        {
            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "power of two");
        }

        // int.MinValue casts to 0x80000000 (a power of two in uint32!) if narrowed without sign check.
        var negativePower = GgufBuilder.Model().Int32Value("general.alignment", int.MinValue);
        using (var stream = negativePower.Stream())
        {
            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "power of two");
        }

        // Non-integer alignment must not silently fall back to default 32.
        var wrongType = GgufBuilder.Model().String("general.alignment", "32");
        using (var stream = wrongType.Stream())
        {
            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "power of two");
        }
    }

    [TestMethod]
    public void Read_EnforcesVersion1NulTerminatorOnScalarAndArrayStrings()
    {
        // Scalar v1 string of length 5 without trailing NUL ("llama").
        var scalarBuilder = new GgufBuilder { Version = 1 };
        scalarBuilder.RawValue("general.architecture", 8, [5, 0, 0, 0, 0, 0, 0, 0, (byte)'l', (byte)'l', (byte)'a', (byte)'m', (byte)'a']);
        using (var stream = scalarBuilder.Stream())
        {
            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "NUL terminator");
        }

        // Array of v1 strings where element 0 lacks trailing NUL ("abc").
        var arrayBuilder = new GgufBuilder { Version = 1 };
        arrayBuilder.String("general.architecture", "llama");
        arrayBuilder.RawValue(
            "tokenizer.ggml.tokens",
            9,
            [
                8, 0, 0, 0,                         // element type = String (8)
                1, 0, 0, 0, 0, 0, 0, 0,             // array length = 1
                3, 0, 0, 0, 0, 0, 0, 0,             // string length = 3
                (byte)'a', (byte)'b', (byte)'c',    // missing trailing 0
            ]);
        using (var stream = arrayBuilder.Stream())
        {
            var error = Assert.ThrowsExactly<GgufFormatException>(() => GgufMetadata.Read(stream));
            StringAssert.Contains(error.Message, "NUL terminator");
        }
    }

    [TestMethod]
    public void Read_Skips131kVocabularyAndNumericArraysUnderOneMegabyteAllocation()
    {
        const int VocabSize = 131_072;
        var tokens = new string[VocabSize];
        for (var i = 0; i < VocabSize; i++)
        {
            tokens[i] = "tok_" + (i % 100);
        }

        var builder = GgufBuilder.Model("qwen3");
        builder.StringArray("tokenizer.ggml.tokens", tokens);
        builder.Float32Array("tokenizer.ggml.scores", VocabSize, 0.0f);
        builder.Int32Array("tokenizer.ggml.token_type", VocabSize, 1);
        builder.UInt32Value("tokenizer.ggml.eos_token_id", 151645);
        var bytes = builder.Build();

        // Warm up JIT and ArrayPool.
        using (var warm = new MemoryStream(bytes, writable: false))
        {
            var warmed = GgufMetadata.Read(warm);
            Assert.AreEqual(VocabSize, warmed.GetArrayLength("tokenizer.ggml.tokens"));
            Assert.AreEqual(151645, warmed.GetInt64("tokenizer.ggml.eos_token_id"));
        }

        var beforeSeekable = GC.GetAllocatedBytesForCurrentThread();
        using (var seekable = new MemoryStream(bytes, writable: false))
        {
            var meta = GgufMetadata.Read(seekable);
            Assert.AreEqual(VocabSize, meta.GetArrayLength("tokenizer.ggml.tokens"));
            Assert.AreEqual(VocabSize, meta.GetArrayLength("tokenizer.ggml.scores"));
            Assert.AreEqual(VocabSize, meta.GetArrayLength("tokenizer.ggml.token_type"));
            Assert.AreEqual(151645, meta.GetInt64("tokenizer.ggml.eos_token_id"));
        }

        var seekableAllocated = GC.GetAllocatedBytesForCurrentThread() - beforeSeekable;
        Assert.IsLessThan(
            1024L * 1024L,
            seekableAllocated,
            $"Seekable 131k-vocab header read allocated {seekableAllocated:N0} bytes (budget < 1 MB).");

        // Also verify non-seekable bulk skipping stays under the 1 MB budget.
        var beforeNonSeekable = GC.GetAllocatedBytesForCurrentThread();
        using (var nonSeekable = new NonSeekableReadStream(new MemoryStream(bytes, writable: false)))
        {
            var meta = GgufMetadata.Read(nonSeekable);
            Assert.AreEqual(VocabSize, meta.GetArrayLength("tokenizer.ggml.tokens"));
            Assert.AreEqual(151645, meta.GetInt64("tokenizer.ggml.eos_token_id"));
        }

        var nonSeekableAllocated = GC.GetAllocatedBytesForCurrentThread() - beforeNonSeekable;
        Assert.IsLessThan(
            1024L * 1024L,
            nonSeekableAllocated,
            $"Non-seekable 131k-vocab header read allocated {nonSeekableAllocated:N0} bytes (budget < 1 MB).");
    }

    private sealed class NonSeekableReadStream(Stream inner) : Stream
    {
        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);

        public override int Read(Span<byte> buffer) => inner.Read(buffer);

        public override void Flush() => inner.Flush();

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                inner.Dispose();
            }

            base.Dispose(disposing);
        }
    }
}
