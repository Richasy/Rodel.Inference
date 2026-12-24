// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Builds the smallest valid ONNX model, at a chosen IR version.
/// </summary>
/// <remarks>
/// <para>
/// <b>This exists because ONNX Runtime will not say what it accepts.</b> The ceiling is
/// <c>ONNX_NAMESPACE::Version::IR_VERSION</c>, a constant compiled into the runtime
/// (<c>onnxruntime/core/graph/model.cc</c>), and no C API exposes it — <c>Graph_GetOnnxIRVersion</c>
/// reports what a <em>model</em> declares, not what the runtime tolerates. The only way to learn the
/// ceiling is to offer the runtime a model and see whether it refuses.
/// </para>
/// <para>
/// The model is emitted as protobuf by hand rather than by taking a dependency on the ONNX schema
/// libraries. It is about eighty bytes, it is never executed, and a generated-code dependency for a
/// graph this size would be far more than it saves. The shape is a single <c>Identity</c> node over
/// one scalar float, which every runtime supports at every opset.
/// </para>
/// </remarks>
internal static class MinimalOnnxModel
{
    /// <summary>The opset the probe model declares.</summary>
    /// <remarks>
    /// Deliberately old. The question is the IR version, and a recent opset would confound a refusal
    /// about one with a refusal about the other.
    /// </remarks>
    private const int Opset = 13;

    /// <summary>
    /// Emits a minimal model declaring a given IR version.
    /// </summary>
    /// <param name="irVersion">The IR version to declare.</param>
    /// <returns>The serialized <c>ModelProto</c>.</returns>
    public static byte[] Build(int irVersion)
    {
        List<byte> model = [];
        model.AddRange(Varint(1, (ulong)irVersion));
        model.AddRange(Nested(7, Graph()));
        model.AddRange(Nested(8, Opsets()));
        return [.. model];
    }

    private static byte[] Graph()
    {
        List<byte> graph = [];
        graph.AddRange(Nested(1, Node()));
        graph.AddRange(Nested(2, Text("g")));
        graph.AddRange(Nested(11, ValueInfo("x")));
        graph.AddRange(Nested(12, ValueInfo("y")));
        return [.. graph];
    }

    private static byte[] Node()
    {
        List<byte> node = [];
        node.AddRange(Nested(1, Text("x")));
        node.AddRange(Nested(2, Text("y")));
        node.AddRange(Nested(3, Text("n")));
        node.AddRange(Nested(4, Text("Identity")));
        return [.. node];
    }

    private static byte[] ValueInfo(string name)
    {
        List<byte> tensor = [];
        tensor.AddRange(Varint(1, 1));
        tensor.AddRange(Nested(2, Nested(1, Varint(1, 1))));

        List<byte> info = [];
        info.AddRange(Nested(1, Text(name)));
        info.AddRange(Nested(2, Nested(1, [.. tensor])));
        return [.. info];
    }

    private static byte[] Opsets()
    {
        List<byte> opset = [];
        opset.AddRange(Nested(1, Text(string.Empty)));
        opset.AddRange(Varint(2, Opset));
        return [.. opset];
    }

    private static byte[] Nested(int field, byte[] payload)
    {
        List<byte> written = [(byte)((field << 3) | 2)];
        written.AddRange(Base128((ulong)payload.Length));
        written.AddRange(payload);
        return [.. written];
    }

    private static byte[] Varint(int field, ulong value)
    {
        List<byte> written = [(byte)(field << 3)];
        written.AddRange(Base128(value));
        return [.. written];
    }

    private static byte[] Text(string value) => System.Text.Encoding.UTF8.GetBytes(value);

    private static byte[] Base128(ulong value)
    {
        List<byte> written = [];

        do
        {
            var chunk = (byte)(value & 0x7f);
            value >>= 7;
            written.Add(value > 0 ? (byte)(chunk | 0x80) : chunk);
        }
        while (value > 0);

        return [.. written];
    }
}

/// <summary>
/// Finds the highest ONNX IR version a loaded runtime will accept.
/// </summary>
/// <remarks>
/// <para>
/// <b>Measured, because the alternative is a table that goes stale.</b> Mapping a runtime version to
/// an IR ceiling means maintaining a list upstream changes without telling anyone, and being wrong
/// about it produces the least useful failure there is: a model that loads everywhere except here.
/// Offering the runtime a model it can answer about costs a few milliseconds and cannot go stale.
/// </para>
/// <para>
/// It is worth reporting because it is a real ceiling with a real victim. Measured on this
/// repository's own hardware: <c>amd/Qwen2.5-Coder-7B-Instruct_rai_1.8.0_npu_16K</c> declares IR 13,
/// the runtime Windows ML delivers accepts at most IR 11, and upstream 1.28.0 accepts 13. The model
/// therefore refuses to load on the runtime that carries the execution provider it needs — and
/// nothing but the eventual error says so.
/// </para>
/// </remarks>
public static class OnnxIrCeiling
{
    /// <summary>The lowest IR version worth probing.</summary>
    /// <remarks>
    /// IR 8 is ONNX 1.10, older than any runtime this project can load. A refusal at the floor would
    /// mean the probe itself is broken rather than that the runtime is old, which is why the search
    /// reports it rather than returning a number.
    /// </remarks>
    private const int Floor = 8;

    /// <summary>The highest IR version worth probing.</summary>
    /// <remarks>
    /// Above anything published. Reaching it means the ceiling is higher than this constant, which
    /// the result says explicitly rather than silently reporting the constant as the answer.
    /// </remarks>
    private const int Limit = 20;

    /// <summary>
    /// Measures what the loaded runtime accepts.
    /// </summary>
    /// <param name="tryLoad">Loads a model, returning whether the runtime accepted it.</param>
    /// <returns>The highest accepted IR version, or null when even the floor was refused.</returns>
    /// <remarks>
    /// Takes the loader as a delegate so the search itself is a pure function that can be tested
    /// without ONNX Runtime present — the same division this backend applies everywhere else.
    /// </remarks>
    public static int? Measure(Func<byte[], bool> tryLoad)
    {
        ArgumentNullException.ThrowIfNull(tryLoad);

        var accepted = (int?)null;

        for (var version = Floor; version <= Limit; version++)
        {
            if (!tryLoad(MinimalOnnxModel.Build(version)))
            {
                break;
            }

            accepted = version;
        }

        return accepted;
    }

    /// <summary>
    /// Reads the IR version a model file declares, without loading it.
    /// </summary>
    /// <param name="modelPath">Path to the <c>.onnx</c> file.</param>
    /// <returns>The declared IR version, or null when the file does not declare one first.</returns>
    /// <remarks>
    /// <c>ir_version</c> is field 1 of <c>ModelProto</c> and is written first by every producer, so
    /// the answer is in the first few bytes and needs neither a protobuf library nor a read of a
    /// multi-gigabyte file. Comparing this against <see cref="Measure"/> turns "the model failed to
    /// load" into "this runtime accepts IR 11 and the model declares IR 13" before a worker is ever
    /// started.
    /// </remarks>
    public static int? ReadModelVersion(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        try
        {
            using var file = File.OpenRead(modelPath);

            Span<byte> head = stackalloc byte[16];
            var read = file.ReadAtLeast(head, 2, throwOnEndOfStream: false);

            // Field 1, wire type 0. Anything else means the producer wrote another field first, and
            // guessing past it would be reading arbitrary bytes as a version number.
            if (read < 2 || head[0] != 0x08)
            {
                return null;
            }

            var value = 0L;
            var shift = 0;

            for (var index = 1; index < read; index++)
            {
                value |= (long)(head[index] & 0x7f) << shift;

                if ((head[index] & 0x80) == 0)
                {
                    return value is > 0 and <= int.MaxValue ? (int)value : null;
                }

                shift += 7;

                if (shift > 28)
                {
                    return null;
                }
            }

            return null;
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
