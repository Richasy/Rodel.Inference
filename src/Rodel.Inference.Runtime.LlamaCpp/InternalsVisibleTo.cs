// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// Payload verification is internal because it is a rule about one backend's release feed, not an
// API anybody compiles against. It still has to be asserted directly: it decides whether a native
// executable downloaded from the internet is run, and the difference between its outcomes decides
// which remedy a user is given.
[assembly: InternalsVisibleTo("rin")]
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
