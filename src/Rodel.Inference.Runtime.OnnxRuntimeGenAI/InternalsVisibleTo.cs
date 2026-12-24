// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// The worker protocol frames, the model inspector, the memory estimator and the NVML reader are
// internal implementation of this backend, not API a consumer compiles against. They are asserted
// directly because each decides something observable: the exact bytes on the worker's stdio wire,
// the geometry a memory prediction is built from, and whether a device budget exists at all.
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
