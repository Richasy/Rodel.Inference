// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Reads a model's static facts out of the first bytes of its weights file.
/// </summary>
/// <remarks>
/// <para>
/// A seam rather than a direct call, for the reason <see cref="ModelFitPlanner"/> takes an
/// <see cref="Rodel.Inference.IInferenceRuntime"/>: the format belongs to a backend, and Core would
/// otherwise depend on one. It also makes a crawl testable without a network or a real GGUF.
/// </para>
/// <para>
/// Deliberately pure and synchronous. Fetching the bytes is the crawler's job, so retrying with a
/// larger prefix is a decision made in one place rather than inside a parser.
/// </para>
/// </remarks>
public interface IModelHeaderReader
{
    /// <summary>
    /// Reads what a model costs to load from a prefix of its file.
    /// </summary>
    /// <param name="prefix">The first bytes of the weights file.</param>
    /// <returns>The model's static facts, or null when the prefix is too short or unreadable.</returns>
    IndexedFit? Read(ReadOnlySpan<byte> prefix);
}
