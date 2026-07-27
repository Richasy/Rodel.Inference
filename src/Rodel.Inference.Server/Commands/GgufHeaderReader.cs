using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Server;

/// <summary>
/// Reads a GGUF header out of a prefix of a weights file.
/// </summary>
/// <remarks>
/// <para>
/// The measurement that sets the prefix size: parsing the first 0.25, 1 and 4 MB of five real models
/// failed for every one of them, and 16 MB succeeded for every one — including a 0.6B model. The
/// header is dominated by the tokenizer vocabulary and its merges, which barely vary with the number
/// of parameters, so the threshold is a property of the format rather than of the model.
/// </para>
/// <para>
/// Nothing here is guessed. A prefix too short to contain the whole header throws inside the parser
/// and is reported as unknown, so the caller can fetch more or record that it does not know.
/// </para>
/// </remarks>
public sealed class GgufHeaderReader : IModelHeaderReader
{
    /// <summary>
    /// How much of a file to read on the first attempt.
    /// </summary>
    /// <remarks>
    /// Measured: 4 MB is never enough and 16 MB was enough for every model tried.
    /// </remarks>
    public const int DefaultPrefixBytes = 16 * 1024 * 1024;

    /// <summary>
    /// How much to read on a second attempt, for a model with an unusually large vocabulary.
    /// </summary>
    public const int LargePrefixBytes = 64 * 1024 * 1024;

    /// <inheritdoc />
    public IndexedFit? Read(ReadOnlySpan<byte> prefix)
    {
        if (prefix.IsEmpty)
        {
            return null;
        }

        try
        {
            using var stream = new MemoryStream(prefix.ToArray(), writable: false);
            var metadata = GgufMetadata.Read(stream);

            // The size is irrelevant here: this reads the model's shape, and what each quantization
            // weighs is already recorded per file by the registry.
            var info = GgufModelInspector.Describe(metadata, fileSizeBytes: 1);

            return new IndexedFit(
                info.Architecture,
                info.BlockCount,
                info.EmbeddingLength,
                info.HeadCountKv,
                info.KeyLength,
                info.ValueLength,
                info.TrainedContextLength);
        }
        catch (Exception failure) when (failure is GgufFormatException or IOException or EndOfStreamException)
        {
            return null;
        }
    }
}
