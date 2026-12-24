// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// The engine, the sessions and the Microsoft.Extensions.AI adapters are internal because a consumer
// binds to InferenceEngine and to the interfaces it hands back, never to the classes behind them.
// Their behaviour still has to be asserted directly — the mode decision, the wire reader and the
// update translator are exactly the parts worth pinning — so the test assembly is granted access.
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
