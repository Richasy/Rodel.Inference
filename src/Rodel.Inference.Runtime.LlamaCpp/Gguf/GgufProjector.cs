namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// What a multimodal projector adds to a model.
/// </summary>
/// <param name="Vision">Whether the projector carries a vision encoder.</param>
/// <param name="Audio">Whether the projector carries an audio encoder.</param>
public readonly record struct ProjectorCapabilities(bool Vision, bool Audio)
{
    /// <summary>A model with no projector, which is text-only whatever its weights are called.</summary>
    public static ProjectorCapabilities None => default;

    /// <summary>Whether the projector adds any modality at all.</summary>
    public bool Any => Vision || Audio;
}

/// <summary>
/// Reads what a projector GGUF says it can do.
/// </summary>
/// <remarks>
/// <para>
/// <b>The projector is the only evidence, and this is not a shortcut.</b> Measured on
/// <c>ggml-org/SmolVLM-256M-Instruct-GGUF</c> by dumping both headers: the weights file carries no
/// vision key of any kind, while the projector carries <c>clip.has_vision_encoder</c>,
/// <c>clip.vision.block_count</c>, <c>clip.projector_type</c> and the rest. A capability derived
/// from the weights is therefore false for every model that actually has one — which is exactly
/// what this repository shipped: <c>rin fit</c> reported a vision model as
/// <c>chat, completion, structuredoutput</c>.
/// </para>
/// <para>
/// This is llama.cpp's own rule rather than an invention. <c>server_model_meta::update_caps</c>
/// (<c>tools/server/server-models.cpp</c>) reports <c>{false, false}</c> when no projector was
/// given and otherwise calls <c>mtmd_get_cap_from_file</c>, which opens the projector and reads
/// these two keys (<c>tools/mtmd/mtmd.cpp</c>, <c>clip.cpp</c>'s
/// <c>KEY_HAS_VISION_ENC</c> / <c>KEY_HAS_AUDIO_ENC</c>).
/// </para>
/// </remarks>
public static class GgufProjector
{
    /// <summary>The key a projector sets when it carries a vision encoder.</summary>
    private const string VisionKey = "clip.has_vision_encoder";

    /// <summary>The key a projector sets when it carries an audio encoder.</summary>
    private const string AudioKey = "clip.has_audio_encoder";

    /// <summary>
    /// Reads a projector's modalities.
    /// </summary>
    /// <param name="projectorPath">Path to the projector GGUF, or null when the model has none.</param>
    /// <returns>What the projector adds, or <see cref="ProjectorCapabilities.None"/> for no projector.</returns>
    /// <exception cref="GgufFormatException">The file is not a readable GGUF artifact.</exception>
    public static ProjectorCapabilities Read(string? projectorPath)
    {
        if (projectorPath is not { Length: > 0 })
        {
            return ProjectorCapabilities.None;
        }

        using var stream = new FileStream(
            projectorPath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 64 * 1024,
            FileOptions.SequentialScan);

        return Describe(GgufMetadata.Read(stream));
    }

    /// <summary>
    /// Builds the projector description from already-read metadata.
    /// </summary>
    /// <param name="metadata">The parsed projector header.</param>
    /// <returns>What the projector adds.</returns>
    public static ProjectorCapabilities Describe(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        // Read as booleans rather than tested for presence: a vision-only projector declares
        // clip.has_audio_encoder as false rather than omitting it, so presence would report it as
        // able to hear.
        return new ProjectorCapabilities(
            metadata.GetBool(VisionKey) ?? false,
            metadata.GetBool(AudioKey) ?? false);
    }
}
