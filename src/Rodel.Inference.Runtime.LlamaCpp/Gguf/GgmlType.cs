// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// The tensor element types ggml defines.
/// </summary>
/// <remarks>
/// The numbering is the on-disk encoding and must match <c>ggml.h</c> exactly. Entries upstream has
/// retired are kept as placeholders so every later value keeps its number; removing one would
/// silently reinterpret every tensor in every file written after it.
/// </remarks>
internal enum GgmlType
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q4_2Removed = 4,
    Q4_3Removed = 5,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    Q4_0_4_4Unused = 31,
    Q4_0_4_8Unused = 32,
    Q4_0_8_8Unused = 33,
    TQ1_0 = 34,
    TQ2_0 = 35,
    IQ4_NL_4_4Unused = 36,
    IQ4_NL_4_8Unused = 37,
    IQ4_NL_8_8Unused = 38,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
    PTQ1_0 = 143,
}

/// <summary>
/// The block geometry of each ggml tensor type.
/// </summary>
/// <remarks>
/// A quantized tensor stores whole blocks of <c>BlockSize</c> weights. Block sizes reject files
/// whose rows are not a whole number of blocks, and block byte sizes compute exact on-disk footprints
/// for tensors that upstream reads lazily from disk rather than loading into device memory.
/// </remarks>
internal static class GgmlTypeInfo
{
    /// <summary>How many weights share one quantization block.</summary>
    /// <param name="type">The tensor type.</param>
    /// <returns>The block size in elements.</returns>
    public static ulong BlockSize(GgmlType type) => type switch
    {
        GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.F8_E4M3
            or GgmlType.I8 or GgmlType.I16 or GgmlType.I32 or GgmlType.I64 or GgmlType.F64 => 1,
        GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1
            or GgmlType.Q8_0 or GgmlType.Q8_1 or GgmlType.IQ4_NL or GgmlType.MXFP4 => 32,
        GgmlType.NVFP4 or GgmlType.Q2_0 => 64,
        GgmlType.Q1_0 or GgmlType.PTQ1_0 => 128,
        _ => 256,
    };

    /// <summary>Size in bytes of one quantization block, verbatim from <c>ggml-common.h</c>.</summary>
    /// <param name="type">The tensor type.</param>
    /// <returns>Block size in bytes, or zero when the type is unknown.</returns>
    public static ulong TypeSize(GgmlType type) => type switch
    {
        GgmlType.I8 or GgmlType.F8_E4M3 => 1,
        GgmlType.F16 or GgmlType.BF16 or GgmlType.I16 => 2,
        GgmlType.F32 or GgmlType.I32 => 4,
        GgmlType.I64 or GgmlType.F64 => 8,
        GgmlType.MXFP4 => 17,
        GgmlType.Q4_0 or GgmlType.IQ4_NL or GgmlType.Q1_0 or GgmlType.Q2_0 => 18,
        GgmlType.Q4_1 => 20,
        GgmlType.Q5_0 => 22,
        GgmlType.Q5_1 => 24,
        GgmlType.PTQ1_0 => 28,
        GgmlType.Q8_0 => 34,
        GgmlType.Q8_1 or GgmlType.NVFP4 => 36,
        GgmlType.IQ1_S => 50,
        GgmlType.TQ1_0 => 54,
        GgmlType.IQ1_M => 56,
        GgmlType.IQ2_XXS or GgmlType.TQ2_0 => 66,
        GgmlType.IQ2_XS => 74,
        GgmlType.IQ2_S => 82,
        GgmlType.Q2_K => 84,
        GgmlType.IQ3_XXS => 98,
        GgmlType.Q3_K or GgmlType.IQ3_S => 110,
        GgmlType.IQ4_XS => 136,
        GgmlType.Q4_K => 144,
        GgmlType.Q5_K => 176,
        GgmlType.Q6_K => 210,
        GgmlType.Q8_K => 292,
        _ => 0,
    };

    /// <summary>Computes the encoded byte size of a tensor with the given element count.</summary>
    /// <param name="type">The tensor type.</param>
    /// <param name="elements">Total element count.</param>
    /// <returns>Encoded size in bytes, or zero when the type size is unknown.</returns>
    public static ulong TensorBytes(GgmlType type, ulong elements)
    {
        var typeSize = TypeSize(type);
        if (typeSize == 0 || elements == 0)
        {
            return 0;
        }

        var blockSize = BlockSize(type);
        return checked((elements / blockSize) * typeSize);
    }

    /// <summary>Names the quantization a <c>general.file_type</c> value denotes.</summary>
    /// <param name="fileType">The declared file type.</param>
    /// <returns>The conventional name, or null when the value is not a known quantization.</returns>
    /// <remarks>
    /// This is <c>llama_ftype</c>, which is a different enum from the per-tensor type above: it
    /// names the recipe a model was quantized with, and a recipe mixes tensor types. Values upstream
    /// removed are left unnamed rather than reused.
    /// </remarks>
    public static string? FileTypeName(long fileType) => fileType switch
    {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        143 => "PTQ1_0",
        _ => null,
    };
}
