// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// The OpenAI adapters are internal to the executable on purpose: they implement a wire format
// rather than offering an API to compile against, and making them public would freeze DTO shapes
// that exist only to be serialized. Conformance still has to be asserted on the exact bytes a
// client receives, so the test assembly is granted access instead.
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
