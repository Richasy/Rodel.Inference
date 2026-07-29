namespace Rodel.Inference;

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
    /// <summary>Whether a projector was pulled alongside the weights.</summary>
    public bool HasProjector => ProjectorPath is { Length: > 0 };
}
