// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference;

/// <summary>
/// Capabilities a runtime declares for a specific model. The scheduler and the protocol adapters
/// consult these before admitting a request, so an unsupported feature fails fast with a precise
/// error instead of being silently dropped by the worker.
/// </summary>
[Flags]
public enum ModelCapabilities
{
    /// <summary>No optional model capabilities have been established.</summary>
    None = 0,

    /// <summary>Multi-turn chat with a template applied by the worker.</summary>
    Chat = 1 << 0,

    /// <summary>Raw prompt completion without template application.</summary>
    Completion = 1 << 1,

    /// <summary>Embedding vector generation.</summary>
    Embedding = 1 << 2,

    /// <summary>Cross-encoder reranking of documents against a query.</summary>
    Reranking = 1 << 3,

    /// <summary>Image input, which additionally requires a projector artifact.</summary>
    Vision = 1 << 4,

    /// <summary>Audio input.</summary>
    Audio = 1 << 5,

    /// <summary>Tool/function calling, including parallel calls.</summary>
    Tools = 1 << 6,

    /// <summary>Constrained decoding from a JSON schema or a raw grammar.</summary>
    StructuredOutput = 1 << 7,

    /// <summary>A separate reasoning channel distinct from user-visible output.</summary>
    Reasoning = 1 << 8,

    /// <summary>Text-to-speech audio generation.</summary>
    SpeechSynthesis = 1 << 9,
}
