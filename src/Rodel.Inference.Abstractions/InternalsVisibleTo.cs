// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// ProcessJob is an internal supervision helper shared by every backend that launches a worker
// process. It lives here so neither runtime depends on the other - the ONNX backend must never
// reference the llama.cpp backend - while both, and the tests, still reach the one implementation.
[assembly: InternalsVisibleTo("Rodel.Inference.Core")]
[assembly: InternalsVisibleTo("Rodel.Inference.Runtime.LlamaCpp")]
[assembly: InternalsVisibleTo("Rodel.Inference.Runtime.AudioCpp")]
[assembly: InternalsVisibleTo("Rodel.Inference.Runtime.OnnxRuntimeGenAI")]
[assembly: InternalsVisibleTo("rin")]
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
