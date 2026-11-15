// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// The on-disk shape a backend expects a model's artifacts in.
/// </summary>
/// <remarks>
/// A discriminator rather than a guess, because the two shapes are not distinguishable by
/// inspection and a wrong guess is a load failure with nothing pointing at the cause. A GGUF model
/// is one file (or a few shards); an ONNX Runtime GenAI model is a <em>directory</em> holding a
/// <c>genai_config.json</c>, one or more <c>.onnx</c> decoder files and their weights. The backend
/// that receives an artifact set is chosen by this, so it must be carried rather than inferred from
/// a path's extension.
/// </remarks>
public enum ModelArtifactFormat
{
    /// <summary>A single GGUF weights file, optionally with a projector, for the llama.cpp backend.</summary>
    Gguf,

    /// <summary>A directory laid out as an ONNX Runtime GenAI model, for the ONNX backend.</summary>
    OnnxGenAiDirectory,

    /// <summary>A model directory loaded by the audio.cpp backend.</summary>
    AudioCppDirectory,
}

/// <summary>
/// The files a model consists of, as a loader has to be given them.
/// </summary>
/// <remarks>
/// <para>
/// A path was enough while every model was one artifact. A multimodal model is two: llama.cpp keeps
/// the vision or audio encoder in a separate projector GGUF and takes it as <c>--mmproj</c>, and the
/// main model file declares nothing at all about it — measured on
/// <c>ggml-org/SmolVLM-256M-Instruct-GGUF</c>, whose weights carry no vision key while its projector
/// carries <c>clip.has_vision_encoder</c>, <c>clip.vision.block_count</c> and
/// <c>clip.projector_type</c>. So both the inspection that decides what a model can do and the
/// launch that makes it able to do it need the projector, and passing it as a second argument to
/// each would let the two disagree.
/// </para>
/// <para>
/// <b>Not part of <see cref="ModelLoadOptions"/>.</b> That type holds knobs a caller may turn, and
/// turning one means relaunching the worker. This is not a choice — it is which files the model is
/// made of, decided by what was pulled.
/// </para>
/// </remarks>
/// <param name="ModelPath">Path to the primary model artifact.</param>
/// <param name="ProjectorPath">
/// Path to the multimodal projector, or null when the model has none. A model with no projector is
/// text-only, and that is the whole test: llama.cpp reports no modality when it was given no
/// projector, whatever the weights are called.
/// </param>
public sealed record ModelArtifacts(string ModelPath, string? ProjectorPath = null)
{
    /// <summary>Explicitly bound draft artifacts. A draft is a model relation, not a target layer.</summary>
    public ModelArtifacts? Draft { get; init; }

    /// <summary>Whether a projector was pulled alongside the weights.</summary>
    public bool HasProjector => ProjectorPath is { Length: > 0 };

    /// <summary>
    /// Which on-disk shape these artifacts take, and therefore which backend loads them.
    /// </summary>
    /// <remarks>
    /// Defaults to <see cref="ModelArtifactFormat.Gguf"/> so every existing call site — all of
    /// which build GGUF artifacts positionally — keeps its meaning unchanged. Directory backends
    /// are built through <see cref="OnnxGenAiDirectory"/> or <see cref="AudioCppDirectory(string, string)"/>
    /// instead, so callers never infer a backend from a path extension.
    /// </remarks>
    public ModelArtifactFormat Format { get; init; } = ModelArtifactFormat.Gguf;

    /// <summary>Backend-specific model family, when the runtime requires one explicitly.</summary>
    /// <remarks>
    /// audio.cpp selects an execution graph from a family such as <c>qwen3_tts</c>. It cannot be
    /// inferred from a directory extension, so acquisition records it with the artifacts instead
    /// of making the runtime guess.
    /// </remarks>
    public string? RuntimeFamily { get; init; }

    /// <summary>
    /// Whether <see cref="ModelPath"/> names a directory rather than a single file.
    /// </summary>
    /// <remarks>
    /// True for ONNX Runtime GenAI and audio.cpp packages, whose backends receive a presented
    /// directory. Kept as a derived flag so it cannot disagree with <see cref="Format"/>.
    /// </remarks>
    public bool IsDirectory => Format is
        ModelArtifactFormat.OnnxGenAiDirectory or ModelArtifactFormat.AudioCppDirectory;

    /// <summary>
    /// Builds artifacts for an ONNX Runtime GenAI model directory.
    /// </summary>
    /// <param name="directory">The model directory holding <c>genai_config.json</c> and the decoder.</param>
    /// <returns>Artifacts whose <see cref="Format"/> is <see cref="ModelArtifactFormat.OnnxGenAiDirectory"/>.</returns>
    /// <remarks>
    /// A factory rather than a second positional constructor so that the GGUF positional form — the
    /// overwhelmingly common one — stays the default and no existing call site changes. This does
    /// not overload the projector or the split-shard semantics of a GGUF model: an ONNX model has
    /// neither, and its second and later files are named inside the directory it points at.
    /// </remarks>
    public static ModelArtifacts OnnxGenAiDirectory(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        return new ModelArtifacts(directory) { Format = ModelArtifactFormat.OnnxGenAiDirectory };
    }

    /// <summary>Builds artifacts for an audio.cpp model directory.</summary>
    /// <param name="directory">Directory containing the model package.</param>
    /// <param name="family">audio.cpp model family, for example <c>qwen3_tts</c>.</param>
    /// <returns>Artifacts routed to the audio.cpp backend.</returns>
    public static ModelArtifacts AudioCppDirectory(string directory, string family)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(family);
        return new ModelArtifacts(directory)
        {
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = family,
        };
    }
}
